# Example meshes

The tutorials, the tests and the gallery use these meshes. `data/README.md` has the same table.

!!! warning "To check before the repository goes public"
    The origin and the license of these meshes are **not known**. The organic models were
    copied from a local collection, `organic30` ("Organic_loop2 smallest 30"), whose README says
    only that its 30 files were "copied unchanged" from "a previously screened dataset"; it does
    not say where that dataset comes from or under which license. The files' only header is
    `# 0 Loop subdivisions, uniformly normalized into [0,1]^3` (knot1: `Two Loop subdivisions`).
    Every row below must be checked, and its license recorded, before the repository or this
    site is made public.

| File | Model | Size | Source | License |
|---|---|---|---|---|
| `tests/data/organic/knot1.obj` | knot1: a knotted tube, genus 1 | 7,680 triangles, 356 KB | organic30 `01_knot1/knot1_dense.obj`, byte for byte | unknown, to check |
| `tests/data/organic/genus3.obj` | genus3: a genus 3 surface | 13,312 triangles, 604 KB | organic30 `03_genus3/genus3_dense.obj`, byte for byte | unknown, to check |
| `data/organic/teapot.obj` | teapot | 13,088 triangles, 612 KB | organic30 `02_teapot/teapot_dense.obj`, byte for byte | unknown, to check |
| `data/organic/bigguy.obj` | Big Guy | 13,568 triangles, 632 KB | organic30 `04_bigguy/bigguy_dense.obj`, byte for byte | unknown, to check |
| `data/organic/knob.obj` | knob | 13,816 triangles, 620 KB | organic30 `05_knob/knob_dense.obj`, byte for byte | unknown, to check |
| `tests/data/organic/dino1.obj` | dino1 | 866 triangles, 36 KB | a coarser surface of organic30's `09_dino1` model; how it was derived is not recorded | unknown, to check |
| `tests/data/organic/shark.obj` | shark | 2,076 triangles, 88 KB | a coarser surface of organic30's `14_shark` model; how it was derived is not recorded | unknown, to check |

The byte-for-byte organic30 copies match the SHA-256 checksums of its `batch.json`. Each is closed, manifold,
connected and free of self-intersections (organic30's screening). The files of `data/` are used
by the documentation only; `tests/data/` by the tests too.
