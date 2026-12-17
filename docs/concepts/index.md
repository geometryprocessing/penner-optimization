# Concepts

A parametrization maps a surface to the plane: it assigns uv coordinates to the corners of a
triangle mesh. Penner's methods compute it in two stages. First a **metric**: new edge lengths
for the mesh, chosen so that the surface, with these lengths, is flat away from a few vertices
(the cones) and has the turning behaviour the constraints ask for. Then the **layout**: the
triangles, with these lengths, are laid out in the plane, one after the other.

![From a mesh to a seamless parametrization](../assets/img/pipeline.svg)

The pages of this section, in the order of the pipeline:

| Page | What it explains |
|---|---|
| [Penner coordinates](penner-coordinates.md) | Intrinsic metrics, their coordinates, and why constraints can be solved for in them. |
| [Cones and holonomy](cones-and-holonomy.md) | The angles at vertices and around loops: the constraints. |
| [Cross fields](cross-fields.md) | Where the constraints' values come from. |
| [Seamless parametrization](seamless.md) | What the constraints guarantee, and how Newton's method meets them. |
| [Feature alignment](feature-alignment.md) | Making sharp edges isolines. |
| [Overlay and refinement](overlay-and-refinement.md) | Why the output mesh differs from the input. |
| [Modules](modules.md) | How the library is organized, and which parts are GPL. |

The papers have the full story ([citing](../about/citing.md)).
