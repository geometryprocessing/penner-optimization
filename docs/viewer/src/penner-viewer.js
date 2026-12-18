// <penner-viewer>: the documentation's interactive viewer for parametrized surfaces.
//
//   <penner-viewer example="knot1_seamless"></penner-viewer>
//
//   <penner-viewer input="assets/x/input.pnv.gz" output="assets/x/output.pnv.gz"
//                  labels="Cross field|Parametrization" layout="3d"></penner-viewer>
//
// example names a gallery example (docs/gallery/examples.yaml): its views, labels, layout and
// poster come from the gallery's assets, found next to this script. Otherwise input, output (or
// src, for a single view) are .pnv files, gzipped, written by docs/tools/build_gallery.py.
//
// What it shows of a triangle mesh, when the asset has it:
//   - the surface, with a checkerboard from its uv coordinates;
//   - the cones, as spheres colored by their angle;
//   - the seams (where the uv coordinates jump) and the feature edges, as lines;
//   - a cross field, as a cross on a sample of the faces;
//   - the uv layout itself, in the plane.
// Attributes, which override the example's: labels ("Input|Output"), layout, hide (layers off
// at first: "checker cones seams features field"), show ("edges"), camera (the direction the
// camera looks from, "[x, y, z]") and zoom (a factor, in 3D and in the plane).
// Layouts: "3d" (input and output side by side, one camera), "3d-uv" (the output and its uv
// layout) and "uv" (the layout alone). Drag to rotate (to pan, in the plane), scroll to zoom
// once the viewer was clicked (or Ctrl/Cmd + scroll, or pinch), right-drag to pan. The viewer starts when it scrolls into view and stops (releasing its WebGL
// context) when it leaves.
//
// Built into docs/assets/viewer/penner-viewer.min.js by `npm run build` in docs/viewer.

import {
    AmbientLight,
    BufferAttribute,
    BufferGeometry,
    Color,
    DirectionalLight,
    InstancedMesh,
    LineBasicMaterial,
    LineSegments,
    Matrix4,
    Mesh,
    MeshLambertMaterial,
    OrthographicCamera,
    PerspectiveCamera,
    Scene,
    ShaderMaterial,
    SphereGeometry,
    Vector3,
    WebGLRenderer,
} from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";

// ---------------------------------------------------------------------------------------------
// The asset: "PNV1", a little-endian uint32 header length, a JSON header, padding to 4 bytes,
// then the arrays the header lists by offset (relative to the end of the padding), type and
// count. docs/tools/build_gallery.py documents the arrays.

const TYPES = {
    int8: Int8Array,
    uint8: Uint8Array,
    uint16: Uint16Array,
    uint32: Uint32Array,
    int32: Int32Array,
    float32: Float32Array,
};

async function fetchAsset(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: ${response.status} ${response.statusText}`);
    let bytes = new Uint8Array(await response.arrayBuffer());
    // GitHub Pages serves .gz files as they are; a server that sets Content-Encoding has already
    // decompressed them.
    if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
        const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
        bytes = new Uint8Array(await new Response(stream).arrayBuffer());
    }
    return parseAsset(bytes.buffer);
}

// Values quantized to uint16 over a box, back to floats.
function dequantize(q, [lo, hi], dim) {
    const out = new Float32Array(q.length);
    for (let i = 0; i < q.length; ++i) {
        const k = i % dim;
        out[i] = lo[k] + (q[i] / 65535) * (hi[k] - lo[k]);
    }
    return out;
}

function parseAsset(buffer) {
    const magic = new TextDecoder().decode(new Uint8Array(buffer, 0, 4));
    if (magic !== "PNV1") throw new Error("not a .pnv file");
    const headerLength = new DataView(buffer).getUint32(4, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, headerLength)));
    const base = Math.ceil((8 + headerLength) / 4) * 4;
    const arrays = {};
    for (const [name, a] of Object.entries(header.arrays)) {
        arrays[name] = new TYPES[a.type](buffer, base + a.offset, a.count);
    }
    const positions = dequantize(arrays.positions, header.bbox, 3);
    const uv = arrays.uv ? dequantize(arrays.uv, header.uv_bbox, 2) : null;
    return { header, arrays, positions, uv };
}

// ---------------------------------------------------------------------------------------------
// Colors

const SURFACE = new Color("#c9d3de");
const CHECKER = [new Color("#fbfbfb"), new Color("#9fb3c8")];
const WIRE = new Color("#30363d");
const SEAM = new Color("#f08c00");
const FEATURE = new Color("#2b8a3e");
const FIELD = new Color("#3b4148");

// Cones by angle, in quarter turns: red for positive curvature (less than a full turn), blue for
// negative; a cone whose angle is not a multiple of pi/2 is purple.
const CONE_COLORS = {
    1: "#67000d",
    2: "#cb181d",
    3: "#fb6a4a",
    5: "#6baed6",
    6: "#2171b5",
    7: "#08306b",
    8: "#041a3d",
};
const OTHER_CONE = "#9c36b5";
const CONE_NAMES = { 1: "π/2", 2: "π", 3: "3π/2", 5: "5π/2", 6: "3π", 7: "7π/2", 8: "4π" };

function quarterTurns(angle) {
    const k = Math.round(angle / (Math.PI / 2));
    return Math.abs(angle - (k * Math.PI) / 2) < 1e-3 && CONE_COLORS[k] ? k : 0;
}

function coneColor(angle) {
    const k = quarterTurns(angle);
    return new Color(k ? CONE_COLORS[k] : OTHER_CONE);
}

// ---------------------------------------------------------------------------------------------
// The surface material: flat shading from screen-space derivatives (no normals needed), a
// headlight lit from both sides, a filtered checkerboard of the uv coordinates, and the
// triangles' edges from barycentric coordinates.

function makeSurfaceMaterial(period, flat) {
    return new ShaderMaterial({
        uniforms: {
            wire: { value: 0.0 },
            checker: { value: 1.0 },
            period: { value: period },
            flatShade: { value: flat ? 1.0 : 0.0 },
            base: { value: SURFACE },
            c0: { value: CHECKER[0] },
            c1: { value: CHECKER[1] },
            wireColor: { value: WIRE },
        },
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
        vertexShader: /* glsl */ `
            attribute vec3 bary;
            attribute vec2 tex;
            varying vec3 vBary;
            varying vec2 vTex;
            varying vec3 vView;
            void main() {
                vBary = bary;
                vTex = tex;
                vec4 mv = modelViewMatrix * vec4(position, 1.0);
                vView = mv.xyz;
                gl_Position = projectionMatrix * mv;
            }`,
        fragmentShader: /* glsl */ `
            uniform float wire;
            uniform float checker;
            uniform float period;
            uniform float flatShade;
            uniform vec3 base;
            uniform vec3 c0;
            uniform vec3 c1;
            uniform vec3 wireColor;
            varying vec3 vBary;
            varying vec2 vTex;
            varying vec3 vView;
            void main() {
                vec3 n = normalize(cross(dFdx(vView), dFdy(vView)));
                float light = flatShade > 0.5 ? 1.0 : abs(dot(n, normalize(-vView)));
                vec3 albedo = base;
                if (checker > 0.5) {
                    // A checkerboard box-filtered over the pixel, so that it fades to gray
                    // instead of aliasing where its squares get smaller than a pixel.
                    vec2 p = vTex / period;
                    vec2 w = max(fwidth(p), vec2(1e-5));
                    vec2 i = 2.0 * (abs(fract((p - 0.5 * w) * 0.5) - 0.5)
                                    - abs(fract((p + 0.5 * w) * 0.5) - 0.5)) / w;
                    albedo = mix(c0, c1, 0.5 - 0.5 * i.x * i.y);
                }
                vec3 c = albedo * (0.35 + 0.65 * light);
                vec3 d = fwidth(vBary);
                vec3 a = smoothstep(vec3(0.0), d * 1.2, vBary);
                float edge = 1.0 - min(min(a.x, a.y), a.z);
                // Fade the edges of triangles a few pixels wide, which would otherwise fill
                // dense regions with the edge color.
                float fade = 1.0 - smoothstep(0.08, 0.35, max(max(d.x, d.y), d.z));
                gl_FragColor = vec4(mix(c, wireColor, edge * wire * 0.8 * fade), 1.0);
                #include <colorspace_fragment>
            }`,
    });
}

// Non-indexed triangles: per corner, its position, its barycentric unit vector and its
// texture coordinates.
function triangleGeometry(points, dim, tris, tex, texTris) {
    const n = tris.length / 3;
    const pos = new Float32Array(9 * n);
    const bary = new Float32Array(9 * n);
    const uv = new Float32Array(6 * n);
    for (let f = 0; f < n; ++f) {
        for (let k = 0; k < 3; ++k) {
            const v = tris[3 * f + k];
            for (let d = 0; d < dim; ++d) pos[9 * f + 3 * k + d] = points[dim * v + d];
            bary[9 * f + 3 * k + k] = 1;
            if (tex) {
                const t = texTris[3 * f + k];
                uv[6 * f + 2 * k] = tex[2 * t];
                uv[6 * f + 2 * k + 1] = tex[2 * t + 1];
            }
        }
    }
    const g = new BufferGeometry();
    g.setAttribute("position", new BufferAttribute(pos, 3));
    g.setAttribute("bary", new BufferAttribute(bary, 3));
    g.setAttribute("tex", new BufferAttribute(uv, 2));
    g.computeBoundingSphere();
    return g;
}

// Thick lines (in pixels) between pairs of points.
function thickLines(points, dim, pairs, color, width, lift = 0) {
    const pos = new Float32Array(pairs.length * 3);
    for (let i = 0; i < pairs.length; ++i) {
        for (let d = 0; d < dim; ++d) pos[3 * i + d] = points[dim * pairs[i] + d];
        if (dim === 2) pos[3 * i + 2] = lift;
    }
    const g = new LineSegmentsGeometry();
    g.setPositions(pos);
    const m = new LineMaterial({ color, linewidth: width, worldUnits: false });
    const lines = new LineSegments2(g, m);
    lines.renderOrder = 2;
    return lines;
}

function spheres(points, dim, ids, angles, radius, lift = 0) {
    const geometry = new SphereGeometry(1, 18, 12);
    const material = new MeshLambertMaterial({ color: 0xffffff });
    const mesh = new InstancedMesh(geometry, material, ids.length);
    const m = new Matrix4();
    for (let i = 0; i < ids.length; ++i) {
        const v = ids[i];
        const p = [0, 0, lift];
        for (let d = 0; d < dim; ++d) p[d] = points[dim * v + d];
        m.makeScale(radius, radius, radius).setPosition(p[0], p[1], p[2]);
        mesh.setMatrixAt(i, m);
        mesh.setColorAt(i, coneColor(angles[i]));
    }
    mesh.renderOrder = 3;
    return mesh;
}

function boxDiagonal([lo, hi]) {
    return Math.hypot(...hi.map((h, k) => h - lo[k]));
}

// ---------------------------------------------------------------------------------------------
// One panel: an asset, embedded in space ("3d") or laid out in the plane ("uv").

class Panel {
    constructor(asset, kind, label) {
        this.asset = asset;
        this.kind = kind;
        this.label = label;
        this.scene = new Scene();
        this.lines = [];
        this.layers = {};
        const { header, arrays: a, positions: P, uv } = asset;
        const diagonal = kind === "uv" ? boxDiagonal(header.uv_bbox) : boxDiagonal(header.bbox);
        this.hasUv = !!uv;
        this.material = makeSurfaceMaterial(header.checker_period || 1, kind === "uv");
        if (kind === "uv") {
            this.mesh = new Mesh(triangleGeometry(uv, 2, a.uv_triangles, uv, a.uv_triangles), this.material);
        } else {
            this.mesh = new Mesh(triangleGeometry(P, 3, a.triangles, uv, a.uv_triangles), this.material);
        }
        this.scene.add(this.mesh);
        this.scene.add(new AmbientLight(0xffffff, 1.2));
        this.light = new DirectionalLight(0xffffff, 2.0);
        this.scene.add(this.light, this.light.target);

        const lift = 1e-4 * diagonal;
        const add = (name, object) => {
            this.layers[name] = object;
            this.scene.add(object);
            if (object.material instanceof LineMaterial) this.lines.push(object.material);
        };
        if (kind === "uv") {
            if (a.uv_seams?.length) add("seams", thickLines(uv, 2, a.uv_seams, SEAM, 2.0, lift));
            if (a.uv_features?.length) add("features", thickLines(uv, 2, a.uv_features, FEATURE, 2.5, 2 * lift));
            if (a.uv_cones?.length) {
                add("cones", spheres(uv, 2, a.uv_cones, a.uv_cone_angles, 0.006 * diagonal, 3 * lift));
            }
        } else {
            if (a.seams?.length) add("seams", thickLines(P, 3, a.seams, SEAM, 2.0));
            if (a.features?.length) add("features", thickLines(P, 3, a.features, FEATURE, 3.0));
            if (a.cones?.length) add("cones", spheres(P, 3, a.cones, a.cone_angles, 0.009 * diagonal));
            if (a.field_faces?.length) add("field", this.crosses());
        }
    }

    // A cross on each sampled face: the field direction and its quarter turn, through the face's
    // centroid, slightly above the surface.
    crosses() {
        const { header, arrays: a, positions: P } = this.asset;
        const T = a.triangles, faces = a.field_faces, dirs = a.field_dirs;
        const s = header.field_glyph || 0.01 * boxDiagonal(header.bbox);
        const pos = new Float32Array(faces.length * 12);
        const p = [0, 1, 2].map(() => new Vector3());
        const c = new Vector3(), n = new Vector3(), d = new Vector3(), e = new Vector3();
        for (let i = 0; i < faces.length; ++i) {
            const f = faces[i];
            for (let k = 0; k < 3; ++k) p[k].fromArray(P, 3 * T[3 * f + k]);
            c.copy(p[0]).add(p[1]).add(p[2]).multiplyScalar(1 / 3);
            n.subVectors(p[1], p[0]).cross(e.subVectors(p[2], p[0])).normalize();
            d.set(dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2]).normalize();
            e.crossVectors(n, d);
            c.addScaledVector(n, 0.05 * s);
            const ends = [
                c.clone().addScaledVector(d, -s), c.clone().addScaledVector(d, s),
                c.clone().addScaledVector(e, -s), c.clone().addScaledVector(e, s),
            ];
            ends.forEach((q, k) => q.toArray(pos, 12 * i + 3 * k));
        }
        const g = new BufferGeometry();
        g.setAttribute("position", new BufferAttribute(pos, 3));
        const lines = new LineSegments(g, new LineBasicMaterial({ color: FIELD }));
        lines.renderOrder = 1;
        return lines;
    }

    // "2,033 triangles": what the panel shows.
    count() {
        const n = this.asset.arrays.triangles.length / 3;
        return `${n.toLocaleString("en-US")} triangles`;
    }

    update(state) {
        this.material.uniforms.wire.value = state.edges ? 1 : 0;
        this.material.uniforms.checker.value = state.checker && this.hasUv ? 1 : 0;
        for (const [name, object] of Object.entries(this.layers)) object.visible = !!state[name];
        // On a parametrized surface the checkerboard already shows the field's directions: the
        // crosses show there when it is off.
        if (this.layers.field && this.hasUv && state.checker) this.layers.field.visible = false;
    }

    dispose() {
        this.scene.traverse((o) => {
            o.geometry?.dispose();
            o.material?.dispose();
        });
    }
}

// ---------------------------------------------------------------------------------------------
// The element

const STYLE = `
:host { display: block; position: relative; font: 13px/1.4 var(--md-text-font, sans-serif); }
.frame { position: absolute; inset: 0; border-radius: 4px; overflow: hidden;
         background: linear-gradient(#fafbfc, #e6eaef); }
:host-context([data-md-color-scheme="slate"]) .frame { background: linear-gradient(#2b2f36, #1d2026); }
canvas { display: block; width: 100%; height: 100%; touch-action: none; }
.message { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
           color: #666; text-align: center; padding: 1em; }
.labels { position: absolute; top: 6px; left: 0; right: 0; display: flex; pointer-events: none; }
.labels span { flex: 1; text-align: center; color: #555; font-weight: 600; }
:host-context([data-md-color-scheme="slate"]) .labels span { color: #ccc; }
.divider { position: absolute; top: 0; bottom: 0; width: 1px; background: rgba(128, 128, 128, 0.35);
           pointer-events: none; }
.controls { position: absolute; left: 6px; right: 6px; bottom: 6px; display: flex; flex-wrap: wrap;
            gap: 4px 12px; align-items: center; padding: 4px 8px; border-radius: 4px;
            background: rgba(255, 255, 255, 0.88); color: #222; }
.controls label { display: inline-flex; gap: 4px; align-items: center; white-space: nowrap; }
.controls button { font: inherit; padding: 0 6px; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-left: 4px; }
.bar { display: inline-block; width: 14px; height: 3px; margin-left: 2px; }
.legend { display: inline-flex; gap: 2px; align-items: center; flex-wrap: wrap; }
.poster { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }
`;

const LAYOUT_NAMES = { "3d": "Surfaces", "3d-uv": "Surface + UV", uv: "UV layout" };

class PennerViewer extends HTMLElement {
    connectedCallback() {
        if (this.shadowRoot) return;
        const root = this.attachShadow({ mode: "open" });
        const id = this.getAttribute("example");
        const poster = this.getAttribute("poster")
            || (id ? new URL(`../../gallery/assets/${id}/poster.png`, import.meta.url).href : "");
        root.innerHTML = `<style>${STYLE}</style><div class="frame">
            ${poster ? `<img class="poster" alt="${this.getAttribute("alt") || ""}" src="${poster}" onerror="this.remove()">` : ""}
            <div class="message">Loading…</div></div>`;
        this.frame = root.querySelector(".frame");
        this.message = root.querySelector(".message");
        this.observer = new IntersectionObserver((entries) => {
            for (const e of entries) e.isIntersecting ? this.start() : this.stop();
        }, { rootMargin: "200px" });
        this.observer.observe(this);
    }

    disconnectedCallback() {
        this.observer?.disconnect();
        this.stop();
    }

    // The gallery example this viewer shows (example="<id>"): its manifest, and where its assets are.
    async example() {
        const id = this.getAttribute("example");
        if (!id) return null;
        if (!this.manifest) {
            const base = new URL(`../../gallery/assets/${id}/`, import.meta.url);
            const response = await fetch(new URL("viewer.json", base));
            if (!response.ok) throw new Error(`gallery example ${id}: ${response.status}`);
            this.manifest = { ...(await response.json()), base: base.href };
        }
        return this.manifest;
    }

    async start() {
        if (this.renderer || this.starting) return;
        this.starting = true;
        try {
            if (!this.assets) {
                const example = await this.example();
                const attr = (name) => this.getAttribute(name) ?? example?.[name];
                const views = example ? ["input", "output"].filter((v) => example.views[v])
                    .map((v) => [new URL(example.views[v], example.base).href, v])
                    : (this.hasAttribute("src") ? ["src"] : ["input", "output"].filter((a) => this.hasAttribute(a)))
                        .map((a) => [new URL(this.getAttribute(a), document.baseURI).href, a]);
                if (!views.length) throw new Error("no example, input, output or src attribute");
                const loaded = await Promise.all(views.map(([url]) => fetchAsset(url)));
                const labels = (attr("labels") || "").split("|");
                const fallback = { input: "Input", output: "Output", src: "" };
                this.assets = loaded.map((asset, i) => ({ asset, label: labels[i] || fallback[views[i][1]] }));
                // hide="field edges": layers off at first; edges are off unless shown.
                const hidden = new Set(String(attr("hide") || "").split(/[ ,]+/).filter(Boolean));
                const shown = new Set(String(attr("show") || "").split(/[ ,]+/).filter(Boolean));
                this.state = { layout: attr("layout") || "3d", edges: shown.has("edges") };
                for (const name of ["checker", "cones", "seams", "features", "field"]) {
                    this.state[name] = !hidden.has(name);
                }
                const camera = attr("camera");
                this.view = (camera ? new Vector3().fromArray(typeof camera === "string" ? JSON.parse(camera) : camera)
                    : new Vector3(0.3, 0.35, 1)).normalize();
                this.zoom = parseFloat(attr("zoom") ?? "1");
            }
            this.createRenderer();
        } catch (error) {
            this.message.textContent = `Could not load the mesh: ${error.message}. ` +
                "Generate the gallery's assets with docs/tools/build_gallery.py.";
            console.error(error);
        } finally {
            this.starting = false;
        }
    }

    stop() {
        if (!this.renderer) return;
        this.controls.dispose();
        this.panels?.forEach((p) => p.dispose());
        this.panels = null;
        this.renderer.dispose();
        this.renderer.forceContextLoss();
        this.renderer.domElement.remove();
        this.renderer = null;
        this.resizeObserver.disconnect();
        this.frame.querySelector(".controls")?.remove();
        this.frame.querySelector(".labels")?.remove();
        this.frame.querySelectorAll(".divider").forEach((d) => d.remove());
    }

    // The layouts this viewer can show, and the panels of each: [kind, {asset, label}].
    layouts() {
        const output = this.assets[this.assets.length - 1];
        const all = { "3d": this.assets.map((a) => ["3d", a]) };
        if (output.asset.uv) {
            const plane = { ...output, label: "UV layout" };
            all["3d-uv"] = [["3d", output], ["uv", plane]];
            all.uv = [["uv", plane]];
        }
        return all;
    }

    buildPanels() {
        const layouts = this.layouts();
        if (!layouts[this.state.layout]) this.state.layout = "3d";
        this.panels?.forEach((p) => p.dispose());
        this.panels = layouts[this.state.layout].map(([kind, { asset, label }]) => new Panel(asset, kind, label));
        for (const p of this.panels) p.update(this.state);
    }

    createRenderer() {
        this.buildPanels();
        this.renderer = new WebGLRenderer({ antialias: true, alpha: true });
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        this.renderer.setScissorTest(true);
        this.frame.prepend(this.renderer.domElement);
        this.message.remove();
        this.frame.querySelector(".poster")?.remove();

        // One camera for the surfaces, framing all of them; one for the plane.
        const boxes = this.assets.map((a) => a.asset.header.bbox);
        const lo = [0, 1, 2].map((k) => Math.min(...boxes.map((b) => b[0][k])));
        const hi = [0, 1, 2].map((k) => Math.max(...boxes.map((b) => b[1][k])));
        this.center = new Vector3().fromArray(lo).add(new Vector3().fromArray(hi)).multiplyScalar(0.5);
        this.diagonal = new Vector3().fromArray(hi).sub(new Vector3().fromArray(lo)).length();
        // A sample of the vertices, which the camera frames (fit).
        this.fitPoints = [];
        for (const { asset } of this.assets) {
            const P = asset.positions;
            const step = Math.max(1, Math.floor(P.length / 3 / 4000));
            for (let i = 0; i < P.length; i += 3 * step) this.fitPoints.push(new Vector3(P[i], P[i + 1], P[i + 2]));
        }
        if (!this.camera) {
            this.camera = new PerspectiveCamera(30, 1, this.diagonal * 0.01, this.diagonal * 20);
            this.target = this.center.clone();
        }
        const output = this.assets[this.assets.length - 1].asset;
        if (output.uv && !this.uvCamera) {
            const [ulo, uhi] = output.header.uv_bbox;
            this.uvCenter = [(ulo[0] + uhi[0]) / 2, (ulo[1] + uhi[1]) / 2];
            this.uvExtent = [uhi[0] - ulo[0], uhi[1] - ulo[1]];
            this.uvCamera = new OrthographicCamera(-1, 1, 1, -1, -10, 10);
            this.uvCamera.zoom = this.zoom; // zoom="<factor>" applies to the plane too
            this.uvCamera.position.set(this.uvCenter[0], this.uvCenter[1], 5);
        }
        this.controls = new OrbitControls(this.camera, this.renderer.domElement);
        this.controls.target.copy(this.target);
        this.controls.addEventListener("change", () => this.render());
        // Until the reader moves the camera, it keeps framing the meshes as the viewer resizes.
        this.controls.addEventListener("start", () => { this.moved = true; });
        this.controls.update();
        this.routeEvents();

        this.buildUi();
        this.resizeObserver = new ResizeObserver(() => this.resize());
        this.resizeObserver.observe(this);
        this.resize();
    }

    // Which panel a pointer is over: the surface camera's controls only act on a surface, the
    // plane's own pan and zoom on the uv layout.
    panelAt(event) {
        const rect = this.renderer.domElement.getBoundingClientRect();
        const i = Math.floor(((event.clientX - rect.left) / rect.width) * this.panels.length);
        const index = Math.max(0, Math.min(this.panels.length - 1, i));
        return { panel: this.panels[index], index, rect };
    }

    routeEvents() {
        if (this.routed) return;
        this.routed = true;
        const down = (event) => {
            if (!this.renderer || event.target !== this.renderer.domElement) return;
            const { panel, rect } = this.panelAt(event);
            this.controls.enabled = panel.kind === "3d";
            if (panel.kind !== "uv") return;
            const width = rect.width / this.panels.length;
            let [x, y] = [event.clientX, event.clientY];
            const move = (e) => {
                const c = this.uvCamera;
                const scale = (c.right - c.left) / c.zoom / width;
                c.position.x -= (e.clientX - x) * scale;
                c.position.y += (e.clientY - y) * scale;
                [x, y] = [e.clientX, e.clientY];
                this.render();
            };
            const up = () => {
                window.removeEventListener("pointermove", move);
                window.removeEventListener("pointerup", up);
            };
            window.addEventListener("pointermove", move);
            window.addEventListener("pointerup", up);
        };
        const wheel = (event) => {
            if (!this.renderer || event.target !== this.renderer.domElement) return;
            // The wheel scrolls the page until the viewer is clicked (or with Ctrl/Cmd held,
            // which is also how a trackpad pinch arrives): a page of viewers stays scrollable.
            if (!this.active && !event.ctrlKey && !event.metaKey) {
                event.stopPropagation(); // keep it from the 3D controls, without preventDefault
                return;
            }
            const { panel, index, rect } = this.panelAt(event);
            this.controls.enabled = panel.kind === "3d";
            if (panel.kind !== "uv") return;
            event.preventDefault();
            // Zoom about the point under the cursor.
            const width = rect.width / this.panels.length;
            const sx = ((event.clientX - rect.left - index * width) / width) * 2 - 1;
            const sy = 1 - ((event.clientY - rect.top) / rect.height) * 2;
            const c = this.uvCamera;
            // the point under the cursor, relative to the camera, at zoom 1
            const dx = c.left + ((sx + 1) / 2) * (c.right - c.left);
            const dy = c.bottom + ((sy + 1) / 2) * (c.top - c.bottom);
            const before = [c.position.x + dx / c.zoom, c.position.y + dy / c.zoom];
            c.zoom = Math.min(500, Math.max(0.2, c.zoom * Math.exp(-event.deltaY * 0.0015)));
            c.updateProjectionMatrix();
            c.position.x = before[0] - dx / c.zoom;
            c.position.y = before[1] - dy / c.zoom;
            this.render();
        };
        this.active = false;
        this.frame.addEventListener("pointerdown", () => { this.active = true; }, { capture: true });
        this.frame.addEventListener("pointerleave", () => { this.active = false; });
        this.frame.addEventListener("pointerdown", down, { capture: true });
        this.frame.addEventListener("wheel", wheel, { capture: true, passive: false });
    }

    buildUi() {
        const have = (name) => this.assets.some(({ asset }) =>
            asset.arrays[name]?.length || asset.arrays[`uv_${name}`]?.length);
        const layouts = Object.keys(this.layouts());
        const ui = document.createElement("div");
        ui.className = "controls";
        const box = (name, label, extra = "") => `<label><input type="checkbox" name="${name}"
            ${this.state[name] ? "checked" : ""}> ${label}${extra}</label>`;
        const kinds = new Set();
        for (const { asset } of this.assets) {
            for (const a of [asset.arrays.cone_angles, asset.arrays.uv_cone_angles]) {
                if (a) for (const x of a) kinds.add(quarterTurns(x));
            }
        }
        const coneLegend = [...kinds].sort((a, b) => (a || 99) - (b || 99)).map((k) =>
            `<span class="swatch" style="background:${k ? CONE_COLORS[k] : OTHER_CONE}"></span>${k ? CONE_NAMES[k] : "other"}`)
            .join(" ");
        const bar = (c) => `<span class="bar" style="background:#${c.getHexString()}"></span>`;
        ui.innerHTML = `
            ${layouts.length > 1 ? `<label><select name="layout">${layouts.map((l) =>
                `<option value="${l}" ${this.state.layout === l ? "selected" : ""}>${LAYOUT_NAMES[l]}</option>`).join("")}
                </select></label>` : ""}
            ${this.assets.some(({ asset }) => asset.uv) ? box("checker", "Checkerboard") : ""}
            ${box("edges", "Edges")}
            ${have("seams") ? box("seams", "Seams", bar(SEAM)) : ""}
            ${have("features") ? box("features", "Features", bar(FEATURE)) : ""}
            ${have("field_faces") ? box("field", "Cross field") : ""}
            ${have("cones") ? box("cones", "Cones") + `<span class="legend" title="Cone angles">${coneLegend}</span>` : ""}
            <button name="reset" title="Reset the view">Reset</button>`;
        ui.addEventListener("input", (e) => {
            const { name, checked, value } = e.target;
            if (name === "layout") {
                this.state.layout = value;
                this.buildPanels();
                this.updateLabels();
                this.resize();
                return;
            }
            this.state[name] = checked;
            for (const p of this.panels) p.update(this.state);
            this.render();
        });
        ui.querySelector("button[name=reset]").addEventListener("click", () => this.reset());
        this.frame.append(ui);
        this.updateLabels();
    }

    updateLabels() {
        this.frame.querySelector(".labels")?.remove();
        this.frame.querySelectorAll(".divider").forEach((d) => d.remove());
        const labels = document.createElement("div");
        labels.className = "labels";
        labels.innerHTML = this.panels.map((p) =>
            `<span>${p.label}${p.kind === "3d" ? `${p.label ? " · " : ""}${p.count()}` : ""}</span>`).join("");
        this.frame.append(labels);
        for (let i = 1; i < this.panels.length; ++i) {
            const d = document.createElement("div");
            d.className = "divider";
            d.style.left = `${(100 * i) / this.panels.length}%`;
            this.frame.append(d);
        }
    }

    reset() {
        this.moved = false;
        this.target.copy(this.center);
        this.controls.target.copy(this.center);
        if (this.uvCamera) {
            this.uvCamera.zoom = this.zoom;
            this.uvCamera.position.set(this.uvCenter[0], this.uvCenter[1], 5);
        }
        this.resize();
    }

    resize() {
        if (!this.renderer) return;
        const { width, height } = this.getBoundingClientRect();
        if (!width || !height) return;
        this.renderer.setSize(width, height, false);
        const aspect = width / this.panels.length / height;
        this.camera.aspect = aspect;
        if (!this.moved) this.fit(aspect);
        this.camera.updateProjectionMatrix();
        if (this.uvCamera) {
            // The layout fits the panel both ways, with a margin.
            const half = 0.56 * Math.max(this.uvExtent[1], this.uvExtent[0] / aspect);
            const c = this.uvCamera;
            // a little higher than the middle: the controls cover the bottom
            c.top = 0.94 * half;
            c.bottom = -1.06 * half;
            c.left = -half * aspect;
            c.right = half * aspect;
            c.updateProjectionMatrix();
        }
        this.render();
    }

    // Back the camera off along its view direction until the meshes fit the panel both ways:
    // every sampled vertex inside the view frustum, with a margin.
    fit(aspect) {
        const tanV = Math.tan((Math.PI / 180) * 15) * 0.9; // half the vertical field of view
        const tanH = tanV * aspect;
        const back = this.view.clone().normalize();
        const right = new Vector3(0, 1, 0).cross(back).normalize();
        const up = back.clone().cross(right);
        let distance = 0;
        const p = new Vector3();
        for (const q of this.fitPoints) {
            p.copy(q).sub(this.target);
            const need = p.dot(back) + Math.max(Math.abs(p.dot(right)) / tanH, Math.abs(p.dot(up)) / tanV);
            distance = Math.max(distance, need);
        }
        if (!(distance > 0)) distance = (0.45 * this.diagonal) / Math.min(tanV, tanH);
        distance /= this.zoom;
        this.camera.position.copy(this.target).add(back.multiplyScalar(distance));
        this.controls?.update();
    }

    render() {
        if (!this.renderer || !this.panels) return;
        const { width, height } = this.renderer.domElement.getBoundingClientRect();
        const w = width / this.panels.length;
        this.panels.forEach((p, i) => {
            const camera = p.kind === "uv" ? this.uvCamera : this.camera;
            // A headlight: the light comes from the camera.
            p.light.position.copy(camera.position);
            if (p.kind === "uv") p.light.target.position.set(camera.position.x, camera.position.y, 0);
            else p.light.target.position.copy(this.controls.target);
            for (const m of p.lines) m.resolution.set(w, height);
            this.renderer.setViewport(i * w, 0, w, height);
            this.renderer.setScissor(i * w, 0, w, height);
            this.renderer.render(p.scene, camera);
        });
        this.setAttribute("data-rendered", "");
        this.dispatchEvent(new Event("rendered"));
    }
}

customElements.define("penner-viewer", PennerViewer);
