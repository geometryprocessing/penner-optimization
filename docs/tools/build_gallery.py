"""Build the gallery's assets: run each example of docs/gallery/examples.yaml through the Python
module `penner`, and write what it shows for the viewer (docs/viewer).

    python docs/tools/build_gallery.py                 # every example
    python docs/tools/build_gallery.py knot1_seamless  # some
    python docs/tools/build_gallery.py --posters       # and a poster image of each
    python docs/tools/build_gallery.py --check         # the pages name only examples that exist
    python docs/tools/build_gallery.py --cache-key     # the key CI caches the assets by

Needs the penner module built with PENNER_WITH_GPL=ON (the field generators use CoMISo):
`pip install -Ccmake.define.PENNER_WITH_GPL=ON .`, and numpy and pyyaml. Writes
docs/gallery/assets/<id>/: input.pnv.gz and output.pnv.gz (the views), viewer.json (what
<penner-viewer example="<id>"> shows), report.json (sizes, cones, how seamless the result is,
the run time) and, with --posters, poster.png, a screenshot of the example in the viewer itself
taken with Playwright in headless Chromium (`pip install playwright && playwright install
chromium`, or set PENNER_GALLERY_BROWSER=chrome to use an installed Chrome). The directory is
not committed: CI generates it.

An example runs a pipeline of docs/gallery/pipelines.py on a mesh of the repository; the
pipelines call the functions of the tutorials' examples (docs/examples/python), so the gallery
shows what the pages do. Each run happens in a scratch directory (--work keeps them).

The .pnv format: "PNV1", a little-endian uint32 header length, a JSON header, zero padding to a
multiple of 4 bytes, then the arrays the header lists (offset from the end of the padding, type,
count), all gzipped. Vertex indices are uint16 when there are fewer than 65,536 vertices, uint32
otherwise.

    positions       uint16, 3 per vertex, quantized over the header's bbox
    triangles       3 vertex indices per triangle
    uv              uint16, 2 per uv vertex, quantized over the header's uv_bbox
    uv_triangles    3 uv indices per triangle (the OBJ's texture indices)
    cones           vertex indices of the cones
    cone_angles     float32, per cone: its angle, in radians
    seams           2 vertex indices per edge across which the uv coordinates jump
    features        2 vertex indices per feature edge
    field_faces     indices of the faces that show the cross field
    field_dirs      int8, 3 per field face: the field's direction, times 127
    uv_seams, uv_features   2 uv indices per edge: the seams and features in the layout
    uv_cones, uv_cone_angles   the uv vertices at a cone, and its angle

The header also has checker_period (the checkerboard's square, in uv units) and field_glyph (the
half length of a field's cross).
"""

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
EXAMPLES = DOCS / "gallery" / "examples.yaml"
PIPELINES = DOCS / "gallery" / "pipelines.py"
ASSETS = DOCS / "gallery" / "assets"

# A vertex is a cone when its angle is this far from a full turn.
CONE_TOLERANCE = 1e-3


# ---------------------------------------------------------------------------------------------
# Reading the tools' files


def read_obj(path):
    """Vertices, triangles, uv coordinates and the triangles' uv indices (None without), and the
    OBJ's line elements (feature edges), all 0-based."""
    V, UV, F, FT, L = [], [], [], [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("vt "):
                UV.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("f "):
                corners = [c.split("/") for c in line.split()[1:]]
                if len(corners) != 3:
                    raise ValueError(f"{path}: not a triangle mesh")
                F.append([int(c[0]) - 1 for c in corners])
                if len(corners[0]) > 1 and corners[0][1]:
                    FT.append([int(c[1]) - 1 for c in corners])
            elif line.startswith("l "):
                ids = [int(x) - 1 for x in line.split()[1:]]
                L += [[a, b] for a, b in zip(ids, ids[1:])]
    V, F = np.array(V, dtype=np.float64), np.array(F, dtype=np.int64)
    if FT and len(FT) != len(F):
        raise ValueError(f"{path}: uv indices on some faces only")
    UV = np.array(UV, dtype=np.float64) if FT else None
    FT = np.array(FT, dtype=np.int64) if FT else None
    return V, F, UV, FT, np.array(L, dtype=np.int64).reshape(-1, 2)


def read_vector(path):
    return np.array([float(x) for x in Path(path).read_text().split()], dtype=np.float64)


def read_edges(path):
    return np.array([int(x) for x in Path(path).read_text().split()], dtype=np.int64).reshape(-1, 2)


def read_ffield(path):
    """A .ffield file: per face, the reference direction, the angle theta of the field's first
    direction from it, kappa (3) and the period jumps (3)."""
    lines = Path(path).read_text().split("\n")
    n = int(lines[0])
    rows = np.array([[float(x) for x in line.split()] for line in lines[1:n + 1]], dtype=np.float64)
    return {"reference": rows[:, 0:3], "theta": rows[:, 3], "kappa": rows[:, 4:7],
            "period_jump": rows[:, 7:10].astype(np.int64)}


# ---------------------------------------------------------------------------------------------
# What the viewer shows


def face_normals(V, F):
    N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = 0.5 * np.linalg.norm(N, axis=1)
    return N / np.maximum(2 * area, 1e-300)[:, None], area


def corner_angles(P, F):
    """The angle at each corner of each triangle (2D or 3D points)."""
    angles = np.zeros(F.shape)
    for k in range(3):
        a = P[F[:, (k + 1) % 3]] - P[F[:, k]]
        b = P[F[:, (k + 2) % 3]] - P[F[:, k]]
        if P.shape[1] == 2:
            cross = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        else:
            cross = np.linalg.norm(np.cross(a, b), axis=1)
        angles[:, k] = np.arctan2(cross, (a * b).sum(axis=1))
    return angles


def signed_uv_areas(UV, FT):
    a, b = UV[FT[:, 1]] - UV[FT[:, 0]], UV[FT[:, 2]] - UV[FT[:, 0]]
    return 0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])


def halfedges(F, FT):
    """Every face's three halfedges: tail and tip vertices, their uv indices, face, and the index
    of the opposite halfedge (-1 on the boundary)."""
    m = len(F)
    tail = F.ravel()
    tip = F[:, [1, 2, 0]].ravel()
    key = np.minimum(tail, tip) * (F.max() + 1) + np.maximum(tail, tip)
    order = np.argsort(key, kind="stable")
    k = key[order]
    opposite = np.full(3 * m, -1, dtype=np.int64)
    same = np.flatnonzero(k[1:] == k[:-1])
    opposite[order[same]] = order[same + 1]
    opposite[order[same + 1]] = order[same]
    out = {"tail": tail, "tip": tip, "opposite": opposite, "face": np.repeat(np.arange(m), 3)}
    if FT is not None:
        out["uv_tail"] = FT.ravel()
        out["uv_tip"] = FT[:, [1, 2, 0]].ravel()
    return out


def seams(F, FT):
    """The halfedges across which the uv coordinates jump: each seam edge once, and both sides."""
    H = halfedges(F, FT)
    h = np.arange(len(H["tail"]))
    o = H["opposite"]
    inner = o >= 0
    jump = np.zeros(len(h), dtype=bool)
    jump[inner] = (H["uv_tail"][inner] != H["uv_tip"][o[inner]]) | (H["uv_tip"][inner] != H["uv_tail"][o[inner]])
    jump |= ~inner  # the mesh boundary, if any
    once = jump & ((o < 0) | (h < o))
    return H, np.flatnonzero(once), np.flatnonzero(jump)


def seamless_errors(UV, H, seam_halfedges):
    """How far the uv coordinates are from seamless across the seams: the largest difference of
    an edge's two copies in length (log ratio) and in direction from a multiple of a quarter
    turn (radians)."""
    if len(seam_halfedges) == 0:
        return 0.0, 0.0
    h = seam_halfedges[H["opposite"][seam_halfedges] >= 0]
    o = H["opposite"][h]
    a = UV[H["uv_tip"][h]] - UV[H["uv_tail"][h]]
    b = UV[H["uv_tail"][o]] - UV[H["uv_tip"][o]]  # the same edge, same direction
    la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    rotation = np.arctan2(a[:, 1], a[:, 0]) - np.arctan2(b[:, 1], b[:, 0])
    quarter = np.pi / 2
    off = np.abs(rotation / quarter - np.round(rotation / quarter)) * quarter
    return float(np.max(np.abs(np.log(np.maximum(la, 1e-300) / np.maximum(lb, 1e-300))))), float(off.max())


def sample_faces(V, F, area, count):
    """About `count` faces spread over the surface: on a grid of cells of about the same area,
    the face whose centroid is nearest each occupied cell's center. Deterministic."""
    h = math.sqrt(area.sum() / count)
    C = V[F].mean(axis=1)
    cell = np.floor((C - C.min(axis=0)) / h).astype(np.int64)
    distance = np.linalg.norm((C - C.min(axis=0)) / h - (cell + 0.5), axis=1)
    order = np.lexsort((np.arange(len(F)), distance, cell[:, 2], cell[:, 1], cell[:, 0]))
    first = np.ones(len(order), dtype=bool)
    first[1:] = (np.diff(cell[order], axis=0) != 0).any(axis=1)
    return np.sort(order[first]), h


def index_type(n):
    return np.uint16 if n < 65536 else np.uint32


def quantize(P):
    lo, hi = P.min(axis=0), P.max(axis=0)
    extent = np.where(hi > lo, hi - lo, 1.0)
    return np.round((P - lo) / extent * 65535).astype(np.uint16).ravel(), [lo.tolist(), hi.tolist()]


def view(spec, checker_squares, field_samples):
    """The arrays and header of one view, from the files a pipeline wrote, and some numbers."""
    import penner

    V, F, UV, FT, L = read_obj(spec["mesh"])
    normals, area = face_normals(V, F)
    vi = index_type(len(V))
    arrays = {}
    arrays["positions"], bbox = quantize(V)
    arrays["triangles"] = F.astype(vi).ravel()
    header = {"bbox": bbox, "vertices": len(V)}
    stats = {"vertices": len(V), "triangles": len(F)}
    diagonal = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))

    if UV is not None:
        ti = index_type(len(UV))
        arrays["uv"], header["uv_bbox"] = quantize(UV)
        arrays["uv_triangles"] = FT.astype(ti).ravel()
        uv_area = signed_uv_areas(UV, FT)
        # The checkerboard: squares of 1/checker_squares of the diagonal, on average, on the
        # surface.
        scale = math.sqrt(np.abs(uv_area).sum() / area.sum())
        header["checker_period"] = diagonal / checker_squares * scale
        H, seam_once, seam_all = seams(F, FT)
        arrays["seams"] = np.stack([H["tail"][seam_once], H["tip"][seam_once]], axis=1).astype(vi).ravel()
        arrays["uv_seams"] = np.stack([H["uv_tail"][seam_all], H["uv_tip"][seam_all]], axis=1).astype(ti).ravel()
        length_error, rotation_error = seamless_errors(UV, H, seam_once)
        stats.update({"uv_vertices": len(UV), "seam_edges": len(seam_once),
                      "flipped_triangles": int((uv_area <= 0).sum()),
                      "seam_length_log_ratio_max": length_error,
                      "seam_rotation_error_max": rotation_error})

    features = None
    if spec.get("features") == "obj":
        features = L
    elif spec.get("features"):
        features = read_edges(spec["features"])

    cone_angles = None
    if spec.get("cones") == "uv" and UV is not None:
        cone_angles = np.zeros(len(V))
        np.add.at(cone_angles, F.ravel(), corner_angles(UV, FT).ravel())
    elif spec.get("cones") == "field" and spec.get("field"):
        field = read_ffield(spec["field"])
        cone_angles = np.array(penner.compute_frame_field_cones(V, F.astype(np.int32), field["kappa"],
                                                                field["period_jump"].astype(np.int32)))
    elif spec.get("cones"):
        cone_angles = read_vector(spec["cones"])
    if cone_angles is not None:
        if len(cone_angles) != len(V):
            raise ValueError(f"{spec['mesh']}: {len(cone_angles)} cone angles for {len(V)} vertices")
        is_cone = np.abs(cone_angles - 2 * np.pi) > CONE_TOLERANCE
        if spec.get("cones") == "field" and features is not None and len(features):
            # The aligned field treats the features as a boundary: around their vertices it
            # turns by any angle. Its singularities are the cones away from them.
            is_cone[features.ravel()] = False
        cones = np.flatnonzero(is_cone)
        arrays["cones"] = cones.astype(vi)
        arrays["cone_angles"] = cone_angles[cones].astype(np.float32)
        quarter = cone_angles[cones] / (np.pi / 2)
        stats["cones"] = len(cones)
        stats["cone_quarter_turns"] = {str(int(k)): int(n) for k, n in
                                       zip(*np.unique(np.round(quarter).astype(int), return_counts=True))}
        stats["cone_angle_error_max"] = float(np.abs(quarter - np.round(quarter)).max() * np.pi / 2) if len(cones) else 0.0
        if UV is not None:
            corner = np.isin(F, cones)
            pairs = np.unique(np.stack([F[corner], FT[corner]], axis=1), axis=0)
            arrays["uv_cones"] = pairs[:, 1].astype(index_type(len(UV)))
            arrays["uv_cone_angles"] = cone_angles[pairs[:, 0]].astype(np.float32)

    if features is not None and len(features):
        arrays["features"] = features.astype(vi).ravel()
        stats["feature_edges"] = len(features)
        if UV is not None:
            H = halfedges(F, FT)
            key = lambda a, b: np.minimum(a, b) * len(V) + np.maximum(a, b)
            on = np.isin(key(H["tail"], H["tip"]), key(features[:, 0], features[:, 1]))
            arrays["uv_features"] = np.stack([H["uv_tail"][on], H["uv_tip"][on]], axis=1).astype(index_type(len(UV))).ravel()

    if spec.get("field") and Path(spec["field"]).is_file():
        field = read_ffield(spec["field"])
        if len(field["theta"]) == len(F):
            faces, h = sample_faces(V, F, area, field_samples)
            n, r = normals[faces], field["reference"][faces]
            r = r - (r * n).sum(axis=1)[:, None] * n
            r /= np.linalg.norm(r, axis=1)[:, None]
            t = field["theta"][faces][:, None]
            d = np.cos(t) * r + np.sin(t) * np.cross(n, r)
            arrays["field_faces"] = faces.astype(index_type(len(F)))
            arrays["field_dirs"] = np.round(d * 127).astype(np.int8).ravel()
            header["field_glyph"] = 0.3 * h
        else:
            print(f"  {spec['field']}: a field of {len(field['theta'])} faces for {len(F)}: not shown")
    return arrays, header, stats


def write_pnv(path, arrays, header):
    blobs, offset, header["arrays"] = [], 0, {}
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        header["arrays"][name] = {"type": a.dtype.name, "offset": offset, "count": int(a.size)}
        blob = a.astype(a.dtype.newbyteorder("<")).tobytes()
        blob += b"\0" * (-len(blob) % 4)
        blobs.append(blob)
        offset += len(blob)
    head = json.dumps(header, separators=(",", ":")).encode()
    data = b"PNV1" + len(head).to_bytes(4, "little") + head
    data += b"\0" * (-len(data) % 4) + b"".join(blobs)
    path.parent.mkdir(parents=True, exist_ok=True)
    # mtime 0: the same mesh gives the same file.
    with open(path, "wb") as f:
        f.write(gzip.compress(data, compresslevel=9, mtime=0))
    return path.stat().st_size


# ---------------------------------------------------------------------------------------------
# The examples

_pipelines = None


def pipelines():
    """docs/gallery/pipelines.py, loaded once."""
    global _pipelines
    if _pipelines is None:
        spec = importlib.util.spec_from_file_location("pipelines", PIPELINES)
        _pipelines = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_pipelines)
    return _pipelines


def build(example, work_root):
    out_dir = ASSETS / example["id"]
    work = Path(work_root) / example["id"]
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    mesh = ROOT / example["mesh"]
    start = time.perf_counter()
    views = getattr(pipelines(), example["pipeline"])(mesh, work, example.get("options", {}))
    seconds = time.perf_counter() - start

    manifest = {"title": example["title"], "views": {}, "labels": example.get("labels", "Input|Output"),
                "layout": example.get("layout", "3d")}
    for key in ("camera", "zoom", "hide", "show"):
        if key in example:
            manifest[key] = example[key]
    report = {"pipeline": example["pipeline"], "mesh": example["mesh"], "seconds": round(seconds, 1),
              "views": {}}
    for name, spec in views.items():
        if name not in ("input", "output"):
            raise SystemExit(f"{example['id']}: a view is `input` or `output`, not `{name}`")
        arrays, header, stats = view(spec, example.get("checker_squares", 40), example.get("field_samples", 900))
        header["title"] = f"{example['title']}: {name}"
        if stats["triangles"] > example.get("max_triangles", 150000):
            raise SystemExit(f"{example['id']}/{name}: {stats['triangles']} triangles, over the budget")
        size = write_pnv(out_dir / f"{name}.pnv.gz", arrays, header)
        manifest["views"][name] = f"{name}.pnv.gz"
        report["views"][name] = dict(stats, bytes=size)
        summary = ", ".join(f"{k} {v}" for k, v in stats.items() if not isinstance(v, dict))
        print(f"{example['id']}/{name}: {summary}, {size / 1024:.0f} KiB")
    (out_dir / "viewer.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{example['id']}: {seconds:.1f} s")


def posters(examples):
    """A screenshot of each example in the viewer, as the gallery shows it."""
    import functools
    import http.server
    import threading

    from playwright.sync_api import sync_playwright

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=str(DOCS))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/gallery/"
    try:
        with sync_playwright() as p:
            channel = os.environ.get("PENNER_GALLERY_BROWSER") or None
            browser = p.chromium.launch(channel=channel, args=["--use-angle=swiftshader",
                                                               "--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": 1000, "height": 800})
            page.on("console", lambda m: m.type == "error" and print(f"  console: {m.text}"))
            for example in examples:
                html = ('<script type="module" src="../assets/viewer/penner-viewer.min.js"></script>'
                        f'<penner-viewer style="display: block; width: 960px; height: 600px" '
                        f'example="{example["id"]}"></penner-viewer>')
                page.goto(base)
                page.set_content(html)
                page.wait_for_selector("penner-viewer[data-rendered]", timeout=120000)
                page.wait_for_timeout(500)
                out = ASSETS / example["id"] / "poster.png"
                page.locator("penner-viewer").screenshot(path=str(out))
                print(f"{example['id']}: {out.relative_to(ROOT)}")
            browser.close()
    finally:
        server.shutdown()


def check(examples):
    """Every example a page shows is in examples.yaml, and its mesh, pipeline and page exist."""
    ids = [e["id"] for e in examples]
    errors = [f"examples.yaml: {i} is there twice" for i in set(ids) if ids.count(i) > 1]
    names = set(re.findall(r"^def (\w+)\(", PIPELINES.read_text(), re.M))
    for e in examples:
        if not (ROOT / e["mesh"]).is_file():
            errors.append(f"examples.yaml: {e['id']}: {e['mesh']} does not exist")
        if e["pipeline"] not in names:
            errors.append(f"examples.yaml: {e['id']}: no pipeline {e['pipeline']} in pipelines.py")
        if "tutorial" in e and not (DOCS / e["tutorial"].split("#")[0]).is_file():
            errors.append(f"examples.yaml: {e['id']}: {e['tutorial']} does not exist")
    for page in sorted(DOCS.rglob("*.md")):
        for used in re.findall(r'<penner-viewer[^>]*\bexample="([^"]+)"', page.read_text()):
            if used not in ids:
                errors.append(f"{page.relative_to(ROOT)}: example {used} is not in examples.yaml")
    return errors


def cache_key():
    """What the assets depend on: the examples, the pipelines, this script, the examples of the
    tutorials (the pipelines run them), the viewer (the posters), the meshes and the code (git
    tree hashes)."""
    h = hashlib.sha256(EXAMPLES.read_bytes() + PIPELINES.read_bytes() + Path(__file__).read_bytes())
    for path in ["src", "include", "apps", "cmake", "CMakeLists.txt", "pyproject.toml", "data",
                 "tests/data", "docs/examples/python", "docs/viewer"]:
        tree = subprocess.run(["git", "rev-parse", f"HEAD:{path}"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout
        h.update(tree.encode())
    return h.hexdigest()[:20]


def load_examples():
    return yaml.safe_load(EXAMPLES.read_text())["examples"]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("ids", nargs="*", help="examples to build (default: all)")
    p.add_argument("--cache-key", action="store_true", help="print the cache key and exit")
    p.add_argument("--check", action="store_true", help="check the pages against examples.yaml")
    p.add_argument("--posters", action="store_true", help="also take a poster of each example")
    p.add_argument("--posters-only", action="store_true", help="only take the posters")
    p.add_argument("--work", help="keep the runs' files in this directory (default: a temporary one)")
    args = p.parse_args()
    if args.cache_key:
        print(cache_key())
        return 0
    examples = load_examples()
    if args.check:
        errors = check(examples)
        for e in errors:
            print(e, file=sys.stderr)
        print(f"{len(examples)} examples, {len(errors)} problems")
        return 1 if errors else 0
    unknown = set(args.ids) - {e["id"] for e in examples}
    if unknown:
        raise SystemExit(f"not in examples.yaml: {', '.join(sorted(unknown))}")
    examples = [e for e in examples if not args.ids or e["id"] in args.ids]
    if not args.posters_only:
        if args.work:
            for example in examples:
                build(example, Path(args.work).resolve())
        else:
            with tempfile.TemporaryDirectory(prefix="penner-gallery-") as work:
                for example in examples:
                    build(example, work)
    if args.posters or args.posters_only:
        posters(examples)
    return 0


if __name__ == "__main__":
    sys.exit(main())
