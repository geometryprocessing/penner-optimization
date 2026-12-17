"""Generate the gallery page (gallery/index.md) from docs/gallery/examples.yaml.

Run by mkdocs-gen-files on every build (mkdocs.yml). Every example gets its viewer
(<penner-viewer example="<id>">), a link to the page that explains it, and the call it runs. The
viewer's assets come from docs/tools/build_gallery.py.
"""

from pathlib import Path

import mkdocs_gen_files
import yaml

ROOT = Path(__file__).resolve().parents[2]
GITHUB = "https://github.com/geometryprocessing/penner-optimization/blob/main"
examples = yaml.safe_load((ROOT / "docs" / "gallery" / "examples.yaml").read_text())["examples"]

GROUPS = {
    "tutorials": ("The tutorials", "The run each tutorial walks through."),
    "organic": ("More models",
                "The tutorials' functions, unchanged, on more of the organic models "
                "([the sources](../about/data.md))."),
}

# what each pipeline of docs/gallery/pipelines.py calls
CALLS = {
    "seamless": ("seamless", "docs/examples/python/seamless.py"),
    "aligned": ("aligned", "docs/examples/python/aligned.py"),
}

lines = [
    "# Gallery",
    "",
    "Each example runs a tutorial's function on one of the repository's meshes, with the "
    "current code: CI builds the module and runs them again whenever the code they depend on "
    f"changes ([`docs/gallery/examples.yaml`]({GITHUB}/docs/gallery/examples.yaml)).",
    "",
    "The input is on the left, the output on the right. Drag to rotate; click a viewer, then "
    "scroll to zoom (or pinch, or Ctrl/Cmd + scroll); "
    "right-drag to pan; the menu switches to the output's uv layout. The checkerboard is drawn "
    "from the output's uv coordinates: on a seamless parametrization its squares continue "
    "across the seams (orange), up to a rotation by a multiple of 90 degrees. Spheres are cones, "
    "colored by their angle; green lines are features.",
    "",
]
for group, (heading, blurb) in GROUPS.items():
    members = [e for e in examples if e.get("group") == group]
    if not members:
        continue
    lines += [f"## {heading}", "", blurb, ""]
    for e in members:
        lines += [f"### {e['title']}", "", "<div>",
                  f'<penner-viewer example="{e["id"]}"></penner-viewer>', "</div>", ""]
        function, source = CALLS[e["pipeline"]]
        options = [f"{k}={v!r}" for k, v in (e.get("options") or {}).items()]
        call = f"`{function}({', '.join([repr(e['mesh']), 'work'] + options)})`"
        lines += [f"{call}, from [`{source}`]({GITHUB}/{source}). "
                  + (f"Explained in the [tutorial](../{e['tutorial']})." if e.get("tutorial") else ""), ""]

with mkdocs_gen_files.open("gallery/index.md", "w") as f:
    f.write("\n".join(lines))
