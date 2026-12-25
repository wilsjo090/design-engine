# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

A personal, single-user implicit-modeling tool for giving CAD parts decorative surfaces (wave and
noise textures). Pipeline: STEP → triangle mesh → signed distance field → node graph of field math
→ marching cubes → STL. Python engine + React node editor, Windows only in practice.
Detailed measurements, geometry facts and lessons learned: [docs/FINDINGS.md](docs/FINDINGS.md).
Read it before changing performance, memory, meshing or the lamp recipes.

## Commands

Python 3.12 in a conda env, not on PATH (below: `python`): the one `start.bat` finds
(`DESIGN_ENGINE_PYTHON`, also from an untracked `local.bat`, else an env named `design-engine`).
This machine's exact path is in `CLAUDE.local.md` (untracked).

| Task | Command |
|---|---|
| Start the editor | `start.bat` or `python app.py` (opens http://127.0.0.1:8765). Flags: `--port`, `--no-browser`, `--no-build`, `--clear-cache` |
| All tests | `python -m pytest tests -q -p no:warnings` (~18 min on the CPU, peak ~2 GB) |
| One test | `python -m pytest tests/test_sdf.py::test_signed_distance_matches_reference -q` |
| GPU vs CPU equivalence | `python -m pytest tests/test_gpu.py -q --gpu` (skipped without `--gpu`; the rest of the suite is pinned to the CPU by `tests/conftest.py`) |
| Run a recipe headless | `python run_graph.py recipes/lamp_noise.json --set amplitude.value=0.5` (`--nodes` lists node types, `--save` writes the graph) |
| Trace a run | `python tools/trace_run.py recipes/x.json --quality medium final` (headless through the editor's own Session; `--optimize NODE`, `--mode export`, `--set`: redirect export paths); in the editor `start.bat --trace`; then `python tools/trace_report.py [run folder \| --match final \| --list]` (summary printed, `report.html` written) |
| Build the UI | `cd frontend && npm run build` (`tsc -b` is the only type/lint check) |
| UI dev server | `cd frontend && npm run dev` (:5173, proxies `/api` and `/ws` to a running `app.py`) |
| Desktop shortcut | `python tools/create_shortcut.py` |
| Pictures of the relief designs in the editor | `python tools/make_design_pictures.py` (after adding or changing one in `engine/designs.py`; `tests/test_relief.py` checks that each has one) |
| PicoGK runtime (Joints PicoGK) | `python tools/get_picogk.py` (downloads PicoGK 2.4.0 from nuget.org, checks its SHA-256; `--from FILE` for a package already here) |

`app.py` rebuilds the UI when `frontend/src` is newer than `frontend/dist`, and only opens the
browser if a server already answers on the port (and then exits). Python changes need a server restart;
the browser pane's `.claude/launch.json` entry "design-engine" only attaches to the user's running editor
(started by start.bat; the pane must never own or restart it), "design-engine-test" starts the test editor.

## Architecture

**Fields** (`engine/fields.py`): a `Field` is a lazy expression node with `fn(ctx)`, a content
fingerprint `key`, `children`, optional `bounds`, and a `cache` flag. Fields are closures and
are shipped to worker processes with cloudpickle. `Context(grid, cache)` evaluates a tree on one
`Grid`: it counts how often each sub-expression is requested and frees each array after its last
use; only `cache=True` fields (CAD distance fields, noise, 3D waves) are stored in the shared
`ArrayCache`. A field's `children` must list exactly what its `fn` evaluates (a mismatch is still
correct but keeps arrays alive longer).

**Distance fields** (`engine/sdf.py`): `MeshQuery` builds a libigl AABB tree and normals once
per mesh (cached per process by mesh fingerprint, at most 24 and `MAX_QUERY_BYTES`; the GPU's
`sdf_gpu._MESHES` 48 and `MAX_MESH_BYTES`: every new shape is a new key) and signs distances with the pseudonormal
test; points whose closest feature lies on an open edge (OpenCascade leaves T-junction cracks at
fillet corners) fall back to a winding-number tree. `mesh_to_sdf` computes exact distances only
in a narrow band, interpolating the rest from a coarse pass. Fields hold big arrays (CAD meshes,
the Voronoi foam) as `shared.Shared`: pickled into a task as a fingerprint (the array goes to
`cache\shared` once), memory-mapped by each worker (`cache.read_npy`: one copy in RAM for all processes,
the file's own pages, no commit); `sdf.arrays()` unwraps them, and search structures only read them when
they have to be built. A mesh from `sdf.PREPARE_TRIANGLES` (100k) with a key gets everything but its search
tree worked out once for all processes (`shared.prepared`: `sdf.query_arrays`, the normals and cracks of
`MeshQuery`; `sdf_gpu.gpu_arrays`, the 2 mm split, crack flags and float32 normals the GPU uploads), built
by the first process that needs it (a lock file; the others wait for its files, a dead holder's lock is
taken over) and mapped by every one; bump `shared.PREPARED_VERSION` when those builds change. Measured
(1.31M triangles): per CPU worker 0.48 -> 0.32 GB, a worker's later start 4.4 -> 1.8 s; 4 GPU workers'
start-up peak 3.45 -> 1.33 GB, 3.5 -> 0.8 s once prepared.

**STEP import** (`engine/cad_import.py`): `tessellate` reads all triangulations of a body in one
go through OpenCascade's binary writer (`BinTools_ShapeSet.WriteTriangulation`, each one added via
a bare face so the order is the faces' order); bit-identical to the old per-node loop, which
`tests/test_sdf.py` keeps as the reference (also for located bodies). `input.import_step` keeps
the meshes on the SSD (`cache.load_step_meshes`, `cache\step`, keyed by path, size, mtime,
tolerance and angle): bump `cache.STEP_VERSION` whenever `tessellate`'s output changes. Besides
`cad_face` it keeps, for face patterns, the surface parameters at every triangle corner
(`face_attributes["cad_uv"]`, float32 (n, 3, 2): per corner because `process=True` merges the
nodes where faces meet, which carry a different (u, v) on each face; flipped with the corners when
the mesh is inverted) and per CAD face its surface type and u/v periods
(`metadata["cad_surfaces"]`). Both are kept by `scale_about` and stripped by `meshing.export`
for non-STL files. Each body's name in the file (SolidWorks writes its Solid Bodies name: "Fillet9",
"CirPattern1[3]"; `load_step(names=True)`, the STEP item each solid came from) is `metadata["cad_name"]`, and
`metadata["cad_solid"]` its solid's number in the file (doubles skipped count); names are kept beside the meshes
in a `.names.json` of their own (`cache.load_step_names`), so imports kept before names were stay valid: they
have no `cad_name` until the editor asks `/api/bodies` with names=true, which reads the file once
(`nodes.step_names`, up to half a minute for a big one) and names the cached bodies, copies too, by `cad_solid`.

**GPU** (`engine/backend.py`, `engine/sdf_gpu.py`): field code is written against numpy and
runs unchanged on CuPy arrays (numpy ufuncs and array functions dispatch to CuPy); `Context.xp`
is the array module, caches always hold numpy arrays. Distance fields on the GPU use NVIDIA Warp
BVH queries with our own pseudonormal sign test (Warp's built-in normal sign is wrong on ties) and
winding numbers only for triangles touching cracks; meshes are split to ≤ 2 mm edges first
because Warp's float32 closest-point maths drifts on long thin triangles. Only grids ≥
`GPU_MIN_VOXELS` (1M) use the GPU, and only as many workers as the card's free memory allows
(read via NVML; CUDA's memGetInfo is wrong under Windows WDDM). Out-of-memory falls back to the
CPU per body. Marching cubes of a CuPy grid runs on the GPU too (`meshing._marching_cubes_gpu`,
Warp's `IsoSurfaceMarchingCubes`: same vertices and triangles as skimage; both turn their triangles out of a body that is negative inside, so no mesher checks the volume to orient a mesh: the tests do); block meshing and
decimation stay on the CPU.

**Big bodies in blocks** (`engine/tiles.py`): grids above `TILE_MIN_VOXELS` (32M) are meshed
block by block: a coarse probe picks blocks near the surface, `core.parallel_map` sends them to
the worker pool (GPU), each block is marching-cubed and simplified with pyfqmr (borders locked),
and the pieces are welded by the grid edge each border vertex lies on. Blocks whose surface runs
into an uncomputed neighbour pull it into the next round. Seams are exact only because shared
samples are bit-identical in both blocks: `Grid.block` computes positions from a global index
(also in the Warp kernel), block starts are multiples of `ALIGN` so `Grid.coarser` lattices
(noise, distance-field coarse passes) coincide, and smoothing gets a halo (`fields.halo`).

**Two-stage maps** (`engine/stages.py`, `workers.StickyPool`, `core.Evaluator._splits` / `_cpu_slots`): in a map on
the GPU, an item whose work ends on the CPU returns `stages.cpu_stage(fn, **kwargs)`: per body `meshing.finish_body`
(decimation, Tolerance's reduction, dual contouring's extraction; marching cubes alone stays in the GPU worker);
blocks when reducing or dual contouring, `blockmesh.mesh_values` / `dual_contour_values` from the samples. The GPU
worker puts it on the pool's shared CPU queue, arrays out of band in a shared memory block (`stages.HandOver`;
Windows keeps a block while a process has it open, so the GPU worker closes it when the CPU worker says on
`released` that it copied it), tells the main process `HANDED` and takes its next item; any CPU worker
(`stages.cpu_worker_main`) runs it, and its result is the item's (report lines of both stages, order, `on_item`,
errors, progress as before). While as many stages wait in the CPU queue as there are CPU workers (the task's `split`
is that number), a GPU worker runs the stage itself (`workers._cpu_queue_full`, `cpu stage here` in traces): in the
editor 2 CPU workers were 96% busy while 8 GPU workers idled 80%. The main process gives a GPU worker its next item
only while fewer than `backlog` stages are queued. CPU workers: started when a map hands over its first stage, kept
like the others (watchdog, `stop_idle_workers`, idle release stop them), `DESIGN_ENGINE_GPU=0`, one BLAS and libigl
thread, and lean: they import only stages, meshing, dualcontour, blockmesh (0.1-0.3 GB each; `engine/__init__.py`
imports its names on first use for this). How many: cores left, memory room beside the GPU workers, new ones only in
the RAM free now (less `FREE_TIGHT` and the GPU workers' `need`: the limits allow paging, where they cost more than
they gain), at most `CPU_WORKERS_MAX` (10; `DESIGN_ENGINE_CPU_WORKERS`). `DESIGN_ENGINE_SPLIT=0` never splits, `=1`
always (also on the CPU, and always hands over: tests). The same functions on the same arrays, so meshes are bit for
bit those of one stage. Measured 2026-11-09: headless with 4 GPU workers the lamp's petals 15.4 -> 10.4 s; in the
editor with 8 GPU workers (8 GB of the card free) the lamp's Final after an edit 12.7 -> 12.1 s, peak 9.8 -> 10.6 GB
(the 16 cores are full at ~14 working processes; the gain grows when free GPU memory limits the GPU workers).

**Transforms** (`engine/transform.py`, category Transform in `nodes.py`): Scale, Move, Rotate, Mirror and
Pattern Bodies act on CAD bodies, before Implicit Body from CAD Body (a field cannot be turned on the
axis-aligned voxel grid). `transformed` applies a 4 x 4 matrix and keeps face numbers, `cad_uv` and
metadata, so faces picked on a body stay picked on its copies; a mirror reverses every triangle's corners
and the per-corner `cad_uv` with them (the body stays outward). Move / Rotate / Mirror / Pattern take the
whole list (`many=True`: a list turns about the middle of all of it, as one); a single body gives a single
body back. Pattern lists the originals first, then each copy in turn; copies keep `cad_body` ("2:15" picks
that face on every copy of body 2). Mirror's plane can be a flat face (`face_plane`, its `cad` / `faces`
ports so the card's Pick works). The 3D view: *Transform ▸* on a CAD body, *Mirror about this face* on a
flat face (`viewActions.transformEdit`: after the CAD output, its users relinked, the result shown).
Pattern on Faces (`cad.pattern_faces` in `nodes_pattern.py`, `engine/copies.py`): copies of a CAD part (Part,
`many`: a list goes as one) standing on picked faces of another body (port `cad`, so Pick works), placed by the
face patterns' own `holes._frames` / `_face_holes` (layouts, Join Faces, Align, Randomness) and turned into 4 x 4
matrices for `transformed` (the copies keep the part's face numbers). The part stands as drawn: Up (auto = the
axis whose plane through the origin its box starts on, `copies.frame`) along the normal, its x along the rows, Base
bottom centre or origin; its footprint (convex hull seen along Up) is every copy's outline for the border and
crowding checks (`Holes.cells`, shape kind voronoi). Girth (`holes.GIRTH`, `_face_holes(girth=)` → `holes._around`,
only on faces that close around one way; holes pass girth None and keep the plain frame): rows run around, spread
evenly between the face's ends (the end rows Edge margin in with the footprint, `_reach_along`, plus the bend of a
flat footprint over a narrowing end's circle and the copies' lean over an end where the face widens away from it,
`height`, so nothing pokes past an end's plane); same size = each row's count by `_counts` (the widest row the
nearest, then a row keeps the count before it while 0.9-1.25 Spacings apart: `MIN_STEP` / `MAX_STEP`), staggered
rows of another count started where they nest best (`_nest`); same count = one count, arc-length rows; scale = the
along-parameter remapped conformally, everything grown by girth / mean girth (`grow`, the 8th result of
`_face_holes`, also `Holes.grow` so the Gap grows with it). Row directions there are chords along the row's line
(round the seam), not triangle Jacobians, and the girth and the distance along are measured on the face's own
triangles along lines of constant parameter (`_param_slices`): a cone's triangles run its whole height, and their
Jacobians smeared the girth by 6% and turned copies 0.7°. Crowded (`copies._crowd`): pairs closer than Gap (exact
footprint outlines, `_outline_gap`) shrink by bisection (`_largest`), or one is left out; At edges
(`_shrink_to_edges`): copies over the border shrink to fit, or (leave out) only those needing under 5% (`EDGE_TRIM`). Fit to cells voronoi: each copy's Voronoi cell among the
others in its own tangent plane (`copies._cells`, opposite normals no neighbours, capped at `REACH` x Spacing, cut
Edge margin in from the border where it faces the copy, `_border_lines`: along a neighbouring face's plane where it
meets the chosen ones at a fold, farther in by the copy's height x its lean over that plane, worked out again from the
same start with the first pass's heights, `_leaning`), the copy moved to the middle of a closed cell and back onto the
face (`_Surface`, igl), then by Fit (`FITS`): scale = the largest scale whose footprint fits (`_fits`: rays through the
hull's corners), Turn to fit tries `TURNS` angles; stretch = turned and stretched (area kept, up to `STRETCH`, along
the cell's long axis ± `STRETCH_TILT`), the `KEEP` best at the middle then moved by a pattern search (`_fit_shapes`,
`_homothets`), kept as `Holes.stretch` (turned frame, det 1) in the matrices; fill = the copy moved to its cell's
inscribed circle, the cells drawn again, the outline the cell itself with corners rounded as wide as the part's edge
(`_edge_depth`, `_fill_outlines`), and `Placed.bodies` bends each copy (`_Fill`, `_Warp`: distances from the outline
kept in a band, radial inside; `_refine`: red-green splits where a bent edge leaves its triangles' planes by
`FILL_TOL`; `_carried`: face numbers and interpolated `cad_uv`), wrapped onto curved faces. `place` returns a `Placed`
(unpacks as matrices, sizes, lines; for fill the matrices are only the copies' frames). Output a `Many`
whose own `note` is shown (`core._output_extras` reads a list's note first).

**Face masks** (`engine/facemask.py`): `tessellate` stores the B-rep face number of every
triangle in `mesh.face_attributes["cad_face"]` (kept by `scale_about`). `field.face_mask` is 1 on
chosen faces: per voxel near the surface it finds the closest triangle (igl AABB, or the Warp
kernel `_nearest_grid`, which maps split triangles back via `_GpuMesh.parent`), takes the sign
from that triangle's face and the magnitude from the distance between the closest point and the
selection's border edges (KD-tree). A wide fade is sampled on a coarser grid and interpolated
(`facemask.sample_factor`: factors 6/3/2, chosen to keep block meshing exact). *Apply to: all
other faces* (`invert`) uses the complement of the picked faces, so the picked ones stay plain. Input type `faces` is a text list: `15` = face 15 on every
body (copies like the petals), `2:15` = face 15 of body 2 only (`mesh.metadata["cad_body"]`, set
by Import STEP, kept by `scale_about`), `10-15` = that range (anything else is refused, `facemask.face_entries`, and so is a body that is not there, `faces_on`), or names of saved selections (recipe `selections`,
resolved in `Graph.from_dict`). The editor picks them on a CAD view (`/api/faces/{node}`: face and
body per displayed triangle, whether the bodies are copies of one part (same faces, triangles and
area share per face), tangent groups). Masks have no bounds but an `extent` (`fields.display_extent`),
so slices and surface colours of a list of per-body masks show each on its own body.

**Face patterns** (`engine/holes.py`, shapes and layouts in `engine/pattern2d.py`, nodes Hole
Pattern (`cutter`: holes, pockets, raised shapes for the Booleans) and Surface Pattern (`relief`:
0..1 for a Texture node, smooth step inside each outline, Invert via a surface Face Mask) in
`engine/graph/nodes_pattern.py`; plan and status in docs/PATTERN_PLAN.md): per chosen
face a 2D frame in mm from `cad_uv` (area-weighted Jacobian scales, turned by Align/Angle; faces
covering ≥ ~half a periodic surface get a whole number of cells around and only 90° turns), cell
centres located in the face's (u, v) triangles (centres in cut-outs find none), axes from the
face's own angle-weighted vertex normals. Join Faces `tangent` (the default): chosen faces joined
smoothly share one frame instead, an unfolded sheet (`engine/unfold.py`: cut open at folds over
`FOLD`, LSCM start then as-rigid-as-possible steps, cached per process) laid onto the CAD frame of
its largest face (`holes._unfolded`), so that face's pattern stays put; sheets that close around
(border loops that turn ~0 on the surface: a split cylinder) or stretch over `MAX_STRETCH` keep a
frame per face. The lattice is centred on the face (`holes._start`: of the lattice through the middle and the ones half a cell off, the one with most shapes whole: `_Trial` lays the
shapes themselves flat, with their length, turn, scale, tilt and Voronoi cell, and drops them by `_near_border` as the holes are later; Pattern on Faces
its footprints; random cells, triangles and copies fitted to cells by a circle on a raster of the face; Relief Pattern's start must not change, its design is laid by it; a joined sheet anchors on its largest face; Offset U / V move from there; faces that close around keep their whole number of cells). Holes are dropped whole: outline closer than Edge margin
to the selection's border (edges to unchosen faces and sharp folds, outline tested against border
points, not a circle), found twice (seams), or too close to another face's holes (shapes back to back on a wall's two faces only when their prisms meet, `holes._crowded`; over `CROWD_PAIRS` overlapping pairs the node refuses: Spacing far under Size took 2.8 GB). Depth from Warp
ray casts (`checks.ray_thickness` / `ray_first_hit`, centre plus 8 points around); Depth > 0 makes
pockets, Height > 0 raised shapes (for a union: they sink into the wall by the face's drop under
their outline + `JOIN`, at most 90% of the wall; a pocket as deep as the wall goes through, no
further). Size scale, Depth, Height and Rotation take numbers or fields; fields are read exactly at
each centre (`holes.read_at`, a one-sample grid per hole: a coarse grid misread surface Face Masks,
whose band is thinner than its cells), and 0 there means no shape; Min Size (Hole Pattern 1 mm,
Surface Pattern 0) leaves out shapes that a Size scale would shrink to pinholes. The cutter is
one straight prism per hole along its axis, evaluated hole by hole on the grid samples around it
(`FAR` elsewhere; in float32, positions taken from each shape's centre in float64 first, the turn and the scale folded into the two directions across, `_Shapes.around`: 35% faster than float64 with a turn per sample): a pure function of position, cheap (0.5 s for 211 holes on 46M voxels), the
same in blocks bit for bit. 2D shapes are exact distances (`Shape.sdf`; the cross is a union of two
boxes, exact outside only); Size is always the inner width (the largest pin that fits). Voronoi
cells give every shape its own convex outline (`Holes.cells`, `pattern2d.polygon_sdf`; every check
goes through `Holes.unit_sdf` / `radius` / `unit_outlines`, never `shape.sdf` directly).
Randomness is hashed per lattice cell with wrap-around on closed faces (`pattern2d.jitter`; a
field Randomness is read where each centre would be). Morph To blends a second shape per hole,
`unit_sdf = (1 - t) d_A + t d_B` (`Holes.shape_b`, `Holes.morph`; `_Shapes._unit` in the cutter). Surface Pattern's relief
stops at half the wall under each shape (`Holes.wall`), so offsets never reach a thin wall's far
side. Stars and chevrons are simple polygons (`simple_polygon_sdf`); `delaunay` cells are the
layout's Delaunay triangles (holes on the triangles' centroids); Alternate turns every other cell
(the triangle tiling needs odd polygons centred half way up, `Shape._lift`); Tilt leans hole axes
(depths from where each sample's axis meets the face). Boolean Subtract/Union take Edge round /
chamfer (`fields.subtract_edged`, `union_edged`: the union's size is scaled per sample by how the two surfaces meet, `fields._meeting`, the product of their gradients and their curl by central differences, so it declares one sample of halo, `neighbours`; faces the two bodies share stay flat but for a ridge under a voxel at the hidden edges, where the plain Mercury union swelled them 0.29 x the radius; the subtract is not weighted); a cutter must be exact as far out as the radius,
so the Booleans call its `regrow` (`nodes._exact_to`; Smooth Union, Offset and Shell by a number do too). Picture and Text (`engine/picture.py`) project an image onto a
face (flat, or around a cylinder's axis) as a 0..1 field. Standard patterns ship as presets in
`presets/` (60). Surface Pattern's Profile (`holes.PROFILES`): flat (soft sides, Softness), dome (an ellipsoid) or pyramid;
the last two may meet at their feet (`place(tapering=)`: no warning for a narrow gap).

**Relief designs** (`engine/designs.py`, `engine/relief.py`, node Relief Pattern `pattern.relief`; pictures in
docs/patterns, measurements in docs/PATTERN_PLAN.md): 30 woven, scaled, tiled and grown designs (`DESIGNS`: `height(x, y, params, xp)`
0..1 with x and y in Spacings, periodic over `cell`; `gaps(strand, step)` the through openings as 2D shapes at places in
their own cell). It is not a Texture: a relief run through Texture left ragged sides where the design met a frame, so
`relief.moved` moves the faces themselves by it through `offset_faces(inset=frame)`, whose sides are straight. A `Chart`
gives the design's coordinates at the corners of every chosen triangle, from the face patterns' own frames
(`holes._frames`, `_face_holes(chart=True)`: Align, Angle, Offset, Join Faces, a whole number of cells round a closed
face), and a sample reads them at its closest point on the faces: so designs follow curved faces and close round
tubes. Level sunk = its highest points level with the face (the wall gets thinner by Height). Gaps "cut at the edge":
`gaps_cut`, read by the same chart and carried through the wall along the faces' normals, so they line up with the
strands; "whole only": a Hole Pattern cutter (`holes.place(cell=, basis=)`: several shapes per cell); narrower than
`MIN_GAP` 0.5 mm they stay closed. Fade (a number or field, e.g. a Face Mask) multiplies the height per sample and each
gap's size by its value at the gap's middle, as Size scale does holes (`GapSizes`: a table per sheet, looked up by a sample's
coordinates; one reading for a gap on a tube's seam; it holds every gap nearest to a point on the faces, else distances
beside the seam came out too large). Bump `relief.VERSION` when values change. A new design needs a picture and a preset.
Grown and random ones (`engine/generated.py`, 14, what the two files share in `engine/design_tools.py`) never repeat: what is
random is hashed per whole-numbered cell after `Params.wrap`, so blocks agree and a closed face closes the pattern; every
sheet of faces draws its own (`relief._drawn_with`: seed + 7919 x sheet). Randomness (`vary`) only for the designs that use it
(in the key only then). Four are worked out beforehand (`Design.prepare` -> a small array over the face, a `Shared` in the
task, `relief._GROWN` keeps the last ones): brain coral, fingerprint and sand ripples by the Swift-Hohenberg equation on a
tile that repeats after 16-64 Spacings or the face's girth, Penrose tiles by de Bruijn's pentagrid, which cannot close round
a tube (`closes=False`: a seam, said on the card) and stop at `MOST_TILES` Spacings. On the CPU designs are drawn `relief.PIECE` samples at a time.

**Two-sided Grille** (`engine/grille.py`, node `pattern.grille`, for a Boolean Subtract): the Mac Pro front: hollows (bowl, tapered with a
flat floor, straight) from the picked faces and from the wall's other side, those behind in the middle of three (grid:
four) in front, open where they meet. Depth auto keeps a skin at each side's floor; a hollow with none behind it is left
out; `openings` finds the widest pin that passes, the open share, and on a raster of one cell whether what is left
hangs together (cones let it fall to pieces, hence tapered; a warning when a typed Depth does). Size scale (number or field) scales
each hollow's size and depth, read on the picked faces, also for the hollows behind.

**Offset Faces** (`engine/offset_faces.py`, node `implicit.offset_faces` in `nodes.py`; plan in docs/ROADMAP.md):
picked CAD faces moved out or in as one piece, as a field. `Patch` is the chosen faces as a mesh of their own
(corner normals angle-weighted per CAD face) and its border (edges of one chosen triangle); `geometry` (cached,
(3, *grid.shape), 12 B per voxel) gives every sample within `band` of the faces `lat` (0 on walls standing on the
border along the faces' normals; over the faces minus the distance from the closest point c to the border, beyond
it the sideways rest of |p - c| signed by the border edge's outward direction, at a border corner by both edges meeting there, `Patch.mates`: on the plane continuing one edge its dot product is ±1e-16 and left slivers 2.5 mm long), `hgt` (± |p - c| over the faces, so
outward folds between chosen faces join round as Offset Body; (p - c)·n on the border) and `s`; closest points
from igl on the patch (`_near`, in chunks) or facemask's Warp kernel on the GPU. Sides straight: part ∪ slab
{lat ≤ 0, -e ≤ hgt ≤ d} minus recess {lat ≤ 0, d ≤ hgt ≤ e}, one formula for a Distance field of either sign;
e = |d| but at most half the wall under (free space over) the faces (`walls`: Warp rays, thinnest 2% by area).
Round: the faces' own offset, not deeper than e under them. Blend: body - d × Face Mask (Fade = Width). Edge =
the step's outside edge, Foot = its inside edge; chamfer and round as the Booleans (Mercury, exact at the step's
90°), smooth the G2 `bulge` at `SMOOTH_SIZE` = 3(2 - √2) ≈ 1.76 × size (as deep along the bisector as round; the
frames' `CONTINUITY_SIZE` was 15% shallower); sizes cut to the step's height (a rounded union of the moved face and
the parallel old one lifted it). Per border edge s = sin of the fold from the chosen face to its neighbour, Foot ×
clip(1 - s), Edge × clip(1 + s): a box's top raised or sunk has no foot (Mercury's union of two continuing surfaces
bulges 0.41 r; the recess's corner left a knife-thin lip), a pocket floor moved has no edge; within `RUNOUT` of a
border vertex s moves to the vertex's. Walls lying on a neighbouring face with the part (or the air) on both sides
stand `GAP` × s² beyond the border (else a sheet of zeros the mesher took for a surface). Within `TAPER` of the
band's end the slab and recess grow smoothly to FAR. Above a sunk face values are a lower bound, as Boolean
Subtract's. Hole Pattern's `moved` ("Faces moved by", `holes._depths(moved=)`) starts its shapes from the moved
surface; a Face Mask finds moved faces when its Band ≥ Distance. Demo: `recipes/offset_faces_demo.json`.

**Pipes** (`engine/pipe.py`, node `implicit.pipe` Pipe; after LEAP 71's ShapeKernel BasePipe / LatticeManifold):
a tube along points (Points "x, y, z; ..."), a channel to subtract or a stem to add. Path smooth = a cubic Hermite
spline through the points (bisector tangents, each span's as long as its chord, parabolic end spans; the editor's
`pipeShape.ts` draws the same curve), cut into straight pieces within `TOLERANCE` (Douglas-Peucker) and at most
`_max_piece` long; straight = the polyline. Radius linear along the length to End radius. Section round = a ball,
teardrop = the ball with a cone on top along Up, sides at Roof from horizontal (apex r / cos Roof): the sweep keeps
the apex on Up everywhere, so a horizontal channel's roof prints without supports and a curved one has no notches.
Each piece is the convex hull of its end sections, its distance exact: the section's distance (iq's uneven capsule)
is that of the ball, the apex or the cone side, each minimized over the piece in closed form (`_argmin_parameter`,
c = beta / (A D) is per piece), the smallest of the section at those three parameters is the exact minimum. Values are
exact `reach` (`REACH`, at least `PAD` samples) out and that beyond, computed per piece on its box's samples only (a
pure function of position, the same in blocks and on the GPU bit for bit; 7.7M samples of a teardrop in 0.5 s);
`regrow(distance)` reaches farther. Flat ends: max with the end plane within a ball reaching `far` past every
section. One point = a ball or drop. Drawn by the viewport (`DRAWN_BY_VIEWPORT`, Guides: handles per point and
a middle one; Place adds a point per click, `placing.count`, the first click starts a new path, Backspace takes
one back); a body's *Modify ▸ Cut out / Add shape ▸ Channel (pipe)… / Pipe…* adds it with the Boolean at the click
and starts placing. Demo: `recipes/pipe_demo.json`.

**Lattices** (`engine/lattice.py`): TPMS (value / |grad|, exact gradients in `TPMS_GRADIENT`, so
thickness is in mm; a sheet's level is looked up so that its mean wall is the typed thickness, `tpms(true_walls=True)`: area per volume x thickness = solid share, since value / |grad| alone made a 2 mm gyroid's walls 1.56 mm), periodic strut lattices (points folded into one octant of a cell,
`|q - rint(q)|`; valid because every lattice there is mirror-symmetric about cell faces and
mid-planes: a lattice without that symmetry, e.g. diamond struts, needs another method) and a
Voronoi foam (struts cut into pieces ≤ cell/3; exact nearest-piece distance in
`engine/segments.py`, one Warp kernel with a BVH and a doubling search cube, run on the GPU or on
Warp's CPU device in threads). All are pure functions of position, so block meshing works.
`units="density"` turns the thickness (TPMS solid: offset) input into the solid share: the
lattice's distance values are sampled once (one cell, or the foam's box) and their quantiles give
the thickness for each density (`lattice._density_curve`, `_lookup`).

**FEA** (`engine/fea/`, nodes in `engine/graph/nodes_fea.py`; plan in docs/TOPOLOGY_PLAN.md):
static stress analysis on a voxel grid. `model.py` lays the grid from the part's lowest corner
(element size from `detail` and the part's volume), fills elements from the part's signed distance
(`phi`, stiffness `phi * E`), and turns Fixed Faces / Load (CAD triangles sampled h/3 apart, via
`facemask` face numbers; a load partly off the part keeps its total, put back by what each point
carries, not by area; `sample_triangles` puts loads' long thin triangles on stretched grids, while
supports and topology's skin keep `stretch=False`, since which nodes lie near a face depends on how
densely it is covered) into fixed DOFs and nodal forces; `Condition.traction(normals, points)`
gives force, pressure, bearing (contact side, cosine weighted; only the part of the typed force square to the hole's axis is applied, 200 N at 45° = 141 N with a note, `Condition.bearing`, `hole_axis` = the smallest eigenvector of the faces' area-weighted normals, `resultant()` and the arrow use the same force; a direction along the faces, a hole's axis, is refused
by `_bearing_norm`, `MAX_BEARING_GROWTH`: scaling rounding noise up to the amount gave 1.2e18 N, and compliances of
1e31 that left the real loads hanging in the air) and torque, and a torque or a
force's Offset is a rigid-connection turn about the faces' centre (`_turning`: w = I^-1 M, adds
up to exactly M and no force). Load cases: node Load Case (`sim.load_case`, Loads / Name / Add to) sets
`Condition.case` on the loads of its chain that have none (in the key only when set);
`Conditions.cases()` gives each case with the supports and the loads in no case (those act in every
case), in natural order of the names; `apply_cases` -> fixed DOFs and forces (cases, X, Y, Z, 3);
`Model.forces` / `cases`, `analysis.solve_cases` (one hierarchy, a solve per case, displacements kept
per case on the SSD); Static Analysis reports each case (`report["cases"]`) and colours by the worst of
them everywhere; topology minimizes the sum of the cases' compliances (energies added; `Optimizer.u` a
list; pruning takes the most stress of any case); Frame Optimization takes one case. The editor
(`loadCases.ts`) colours a case's Load Case node and loads (card accent and a name chip), their arrows
in the 3D view and a legend (`CasePanel`: hover fades the other cases' arrows, click goes to the node);
pasting a Load Case gives it the next free name and joins it after the end of its original's chain of
cases (`pasteClip`; supports' and loads' body links are kept on any paste); the face menu's "add load"
names the case each chain end is in (`perTail`). Supports that turn (Fixed Faces' Hold, `model.HOLDS`; FINDINGS "Supports that turn"): ball joint, hinge (about `hole_axis`) and link (its centre held along Direction only) move their faces as one rigid piece with some motions free: their nodes stay fixed DOFs of the multigrid, and each free motion is an extra unknown of the conjugate gradients (`solver.Joints`, `Hierarchy(joints=)`; `support_joints` from `apply_cases`, whose 5th result they are: orthonormal modes per joint at its held nodes, a fixed support's nodes staying fixed; `Model.joints`, `Problem.joints`); preconditioned through each motion's rough response of the part, W = K_uu^-1 K_u G (`JOINT_TOL`, topology starts each iteration's from the last, `joint_start`), and the stiffness of those coupled motions (with G^T K G alone the upright took 48-55 iterations a case instead of 13-15). The centre is where the faces' normal lines meet (`joint_centre`: a ball's centre, a hole's axis) plus Offset; `_check_held` refuses supports that leave a rigid motion free (two ball joints alone: the turn about the line through them, axis and point in the message); submodels hold a joint's nodes at the global displacements. Topology's result warns about a support whose boss stands apart from the part (`_loose_supports`, metadata `loose`). `element.py`: hex8 with Wilson's
incompatible modes (bending exact on cubes). `solver.py`: matrix-free products (slabs for full
levels, element lists for sparse ones), multigrid with Galerkin coarse levels and Chebyshev
smoothing, CG; float32 hierarchies (GPU, and static analysis on the CPU) run CG and the fine
product in float64 (all-float32 was 15% wrong while reporting convergence); topology passes each
iteration's lmax power vectors to the next hierarchy (`power`). On the GPU the products (with the
Chebyshev and residual updates fused in), restriction / prolongation and topology's OC root finding
are fused Warp kernels (`fea/gpu.py`, `solver.GPU_KERNELS`, off with `DESIGN_ENGINE_FEA_KERNELS=0`;
the CuPy code stays as the reference):
a thread per node over its 8 elements (no atomics, block sums in fixed order: the same result every
run), launches recorded once and run on CuPy's current stream (no synchronizing; only changed
parameters are set). Loops with constant counts are unrolled by Warp: a 2x2x2 loop around the
element maths made each kernel compile ~60 s. Objects that hold GPU arrays must not sit in
reference cycles (a level and its kernels' data, a direct solver's closure and its level were): they
then wait for Python's cycle collector. GPU or CPU per analysis: `nodes_fea._array_module` releases
this process's CuPy pool, then compares `gpu_bytes` (measured: 128 MB + 470 B per box element,
topology 720 B) plus `GPU_HEADROOM` with the card's free memory; when it does not fit it drops this
process's GPU search structures (`backend.release_gpu_caches`: sdf_gpu's meshes, the foam's and frames'
BVHs), then stops the run's idle workers (`core.stop_idle_workers`, they hold RAM and a CUDA context
each), deciding again after each; an analysis left on the CPU says so in the log. `analysis.py`: element-centre von
Mises stress, nodal fields (`Field.unit`, `display_range` without the artificial peak at supports),
report lines, displacements kept on the SSD for E = 1 (`FEA_VERSION`; keyed without density,
strength and E). Stress is read at the surface (`fea/recovery.py`, FINDINGS "Reading stress at the surface": the element-centre values matched CalculiX's C3D10 to 1-3% at every depth, but read at the centres a fillet's peak came out 5-29% low): per element the surface runs through, its nearest surface point (`centre_distance` and its gradient), the tensor sampled 1, 2 and 3 elements in along the normal over elements at least half full and extrapolated quadratically, only its in-plane components kept (`surface_tensors`; a wall too thin for the deeper samples gets a linear or constant one); then the hot spots are solved again (`refine`, `static_analysis(refine=)`): boxes of at most 40^3 elements 2-8 x smaller (`PER_RADIUS` elements across the bend's radius, measured off the surface itself, `radius_at`, the lower quartile over the spot's hottest neighbours), the global displacements held on their cut faces, loads and supports in them applied as far as they reach (`apply_conditions(partial=)`), their reading smoothed along the surface (`SMOOTH`), at most 3, the highest always, ranked by how low the reading can be at their radius (`UNDER`), a box following its peak (`MOVES`); a bend the finest box cannot resolve is solved at 4 and 8 x and called a sharp corner (no settled stress, a note) when its peak grows over `SHARP_GROWTH`. Four parts against CalculiX: -2.9..+3.0% at draft and medium. The result fields take each box's own nodal values inside it (`nodal_field(patches=)`, blended over an element), and the field arrays are kept under the analysis' key: bump `READING` when the reading changes. Max deflection is read from elements at least half full (`analysis.SOLID`), and the displacement legend ends at it; `build_model` fills part-filled elements from 2 x 2 x 2 samples (`FILL_SUB`; topology's own grid keeps the centre sample, so its states stay valid) and notes walls under `THIN_WALL` (8) elements thick (`_wall_elements`), which read too stiff. Static analysis' coarsest multigrid level, factorized directly, is the finest one whose
factorization is predicted to keep at most `direct_fill` nonzeros (`analysis.DIRECT_FILL`: on the CPU 25M or 5
per box element, on the GPU, where every millisecond iteration solves it on the host, 1 per box element;
`Hierarchy(direct_fill=)`,
`_finest_direct`: from the coarsest up, by the last level's fill ratio and how it grew; SuperLU without
pivots, `solver._factorize`, as the matrices are symmetric positive definite: with its partial pivoting a
23k-unknown level was not done in 10 minutes, 0.2 s without). Coarse levels whose elements are wider than
a part's members cannot bend them (a strut web: 154 iterations with the grid's levels, 28 with one), and the
fill depends on the shape, not the unknowns (a web's 86k 1.2 s, a solid block's 121k 44 s). Topology keeps the
grid's levels (it factorizes every iteration, `MAX_COARSE`). Port types `material`, `conditions`, `part`; node
options `paint` (Static Analysis colours its own body, `paint_ready` source "result") and `preview`
(Fixed Faces / Load run in every preview once wired, their `markers` go out with `node_done`).
`topology.py`: SIMP with density filter (cone, radius = the thinnest member; by FFT from
`FFT_TAPS`), Heaviside projection and optimality criteria on the same grid and solver (`prepare` ->
`Problem`, `Optimizer.step/run/state`); the stiffness is the eroded design's (`carrying`: projected at
`ERODED`, plus `THIN_SHARE` of what erosion removes, so the loads keep a path), so members thinner
than Min thickness cost mass and give nothing (the filter and a 0.5 projection alone made members of
1-2 elements), and reports use the design's own stiffness (`design_compliance`, saved as
`compliance`); Skin is never thinner than a set Min thickness; Max thickness adds a local
volume constraint (Gaussian neighbourhoods, outside the design space counting as empty, at most
`LOCAL_SHARE` full, adaptively scaled p-mean) handled by a two-multiplier OC update (`_update_two`, Illinois root finding;
the volume's multiplier never under `PRICE_FLOOR`: when Keep % does not fit, material must not be free, or
what carries nothing grows, e.g. loose pieces); Max section (`max_section`, mm2, in the key only when set) is the same
constraint on a neighbourhood wider than the members (`section_limit`, `Problem.section`, pooled with Max thickness's in
`_local_constraint`): along a long member the Gaussian integrates to 1, so at its axis the local density is its section
area / (2 pi sigma^2) whatever the section's shape, and sigma is chosen so the thickest plate that fits is `SECTION_PLATE`
of the thinnest member (0.5 x; filter radius between `SECTION_MIN` of a round member's diameter and diameter / 1.5). Only
`free` material counts (a skin cannot get thinner), a joint of n members holds n / 2 sections, the share does not depend on the area (15% with a Max
thickness, 8% alone), so Keep % above about 15-20% is not reached at any area. `_room` measures the design space (thickest
spot, second side, longest side, largest section): a Max thickness or Max section that cannot bind is off with a note, forced
members stop at what fits and sigma at half the longest side, and a Min thickness over the second side is refused (typed as
"no limit" these asked for gigabytes of filter in seconds, or a grey blob reaching no load). Max section's linearization overshoots at a sharp projection, a load path going
and coming back every other iteration, so with Max section a design variable that turned back gets a smaller move limit
(`_track_moves`, `TURN_SHRINK`, as MMA's asymptotes; `moves` and `last_step` are in the state; never without Max section,
so other results stay the same); the node's body is `fields.sampled_body` of `density_field`'s samples, with no mesh in
between (the polished body, 2026-11-12, step 2 of docs/ORGANIC_PARTS_PLAN.md; FINDINGS "The polished body"): the
smoothed samples (h / 2 apart) are the control values of a cubic B-spline, C2, so the facets of the h / 2 mesh the
body used to be the distance to no longer show as stripes; the samples themselves as control values, not a spline
through them, so a value never leaves the range of the 64 samples round it (no ringing, no loose bits the samples
do not have); one axis at a time on the part of the samples a grid covers, positions and weights from the grid's
float64 axes (blocks bit for bit, the GPU the same numbers as the CPU), the samples a `Shared` array; the samples are
of the members alone, the state's `members` (`T.members_field`, `MEMBERS_FIELD` its version, `saved_members`: the
filtered design variables on the free elements, solid in the same free elements as the densities but running
smoothly across a member's surface, carried `CARRY` elements into the fixed regions from the nearest free element so
members overlap them; dead ends cut are emptied in it too), and the node joins them with the exact bodies of what the
optimizer kept solid (step 3, 2026-11-12, FINDINGS "Exact bosses and a fillet"): `T.skin_body`, everything within the
skin's reach (`skin_reach`) of the faces the skin is kept around, per connected piece of faces, a cylinder piece
measured as a cylinder (`frame.geometry._cylinder`: a hole's wall is a ring all round, also under a bearing load, whose
contact side alone the optimizer keeps: with that side alone the hanger's shaft holes came out as open slots, 17% more
stress; the bolted bracket's closed pin eyes are 10% of its mass), growing with the distance beyond its boxes, and the
Keep body itself. Order in `nodes_fea._result.shape`: members, bosses and Keep joined first, then cropped by design
space union Keep (cropped first the members had the design space's faces, which are Keep's too where Keep is part of it,
and no corner between two bodies was left: half a fillet). Fillet (input `fillet`, mm, default 0, not in the topology
key): `smooth_union(order=2)` of width `FILLET_SIZE` x the radius, as the frames' (the Booleans' `union_edged` reads each
body's curl and pitted on the sampled field). `density_field(fixed=)`: those exact bodies count as material where thin
members, tips and pieces are told (`thicken` / `cut_tips` `backing`), are not in the samples, and a design with no member
is no error. States saved without `members` get it once (`topology.members_of` in the node: `T.prepare` on the saved
level, `members_field` of the saved `x`, saved back); when that fails the densities with the fixed regions in them, as
before, and no fillet. In the densities those regions are whole elements: bosses 0.3 mm off their cylinder, a Keep plate
up to half an element thicker than the CAD one;
the Smoothing's blur is narrower by the spline's own
(`SPLINE_VARIANCE`), and the samples are made distances in mm again: divided by their slope (`_as_distances`,
`SLOPE_MIN` / `SLOPE_MAX`: the blurred distance runs at 0.64 per mm across a strut 3 elements thick, and a Texture
0.5 mm high stood 0.8 mm off it), never farther from 0 than the nearest sample of the other side (without that cap the
division moved the surface itself at Smoothing 0), and from `FAR_SAMPLES` on blended over to that distance blurred by
`FAR_BLUR` samples (`_far_distances`: a speck pushed "just outside" came back under an Offset Body of 1 mm; unblurred it
is stepped by the samples, and a fillet's blend reads both bodies well away from their surfaces); values 1 mm from the
surface read about 5% high. Even out (input `even`, x, default `T.EVEN` 1, 0 = off, not in the topology key; step 4,
2026-11-12, FINDINGS "Even out"): `T.even_out`, in `_density_mesh` after `thicken` and before `cut_tips`, a level-set
flow that moves the members' surface inwards by its smaller principal curvature (outwards where that is negative) for
`EVEN_TIME` (2) x Even out elements^2: a straight strut and a plate keep their thickness (the mean curvature thins a
strut at 1 / r), bulges and necks level out, joints and the corners of openings get round, loose ends pull back, and
holes shrink (R^2 falls by 2 x the time: at 1 those under 2 elements' radius close). With Extrude along (`axis`) it is
the curvature of the outline in the planes across the axis: a flat side's smaller curvature is 0 where it bulges, and
only its necks filled. Explicit steps of `EVEN_STEP` samples^2 on the samples near the surface only (flat-index gathers,
found again every `EVEN_BAND` steps, `EVEN_CHUNK` at a time, every sample from the values before the step): the same
array code on numpy and CuPy, 0.7-1.6 s for 9-15M samples on the GPU, 46 s on the CPU. The two curvatures' soft minimum
is their mean where they are closer than `EVEN_SOFT` per element (the prototype's formula was half of that too large
on every strut). Nothing moves where the values turn back within a sample (`EVEN_GATE`: central over one-sided
differences; half way between two members and along the middle of one the values have a ridge the samples cannot
resolve, and a flow over it pulls flakes out of gaps; the prototype's gate on the slope froze 5-27% of the surface,
thin members most), except that a hole down to a sample or two, which is all ridge, is filled by the second largest
eigenvalue of the values' second derivatives (`_second_largest`, `EVEN_PINHOLE`: large along the middle of a hole, 0
along the middle of a gap, which stays open), to half a sample over 0 (the level moves afterwards: holes came back as
pits). Nothing moves in a fixed body or within `EVEN_HOLD` samples of one (at most `SKIN_BEYOND`: with the skin
field's cap as "far" the shape depended on the fillet), nor where the extension past the design space ends (its
cut-off ends pulled back into the part); the material in the design space outside the fixed bodies stays what it was
(`_level_keeping`). Only of the members' field (a state without one gets none). It needs smoothed values: on a raw
distance every sharp edge is a ridge and stays. Edges (input `edge`, mm, default 0, with `edge_shape` round / chamfer, neither in the topology key; called Round edges until the chamfer;
2026-11-12, FINDINGS "Round edges, and a hanger like the reference"): the crop that ends `_result.shape` is
`F.intersect_edged(within, out, edge, keep=keep_body)`: the edges the crop makes, where a member's side or a boss
meets a face of the design space (the rims of the openings in an extruded web), are arcs of that radius (`_meeting`'s
angle between the two surfaces, `_round_union` on the negated values; exact inside and to half a radius outside, the
plain max from one radius out; one sample of halo, `_with_neighbours`, as `union_edged`). Faces the shape shares with
the design space stay (their gradients agree), and so do the design space's own edges: round those in CAD. `keep`: an
edge of Keep's that lies on a face of the design space (a plate's lower edge over an opening) reads as crossing
surfaces on one side of it only and came out half rounded, with a step: no rounding where the shape is Keep
(`KEPT_EDGE`), and nothing is taken off Keep. Not rounded well: a member lying along an edge of the design space (its
surface meets two faces at once: a rough line there, as without). Measured at 2 mm on the hanger: mass -1.1%,
deflection +0.3%; 1.5 mm on the brackets: -1.1% / -1.2% and +1.3% / +0.1%, one piece each. Edge shape chamfer
(`intersect_edged(edge="chamfer")`): the Booleans' `_chamfer_union` on the negated values, a flat cut through the two
lines where the arc would touch (legs of the size at 90 degrees, exact to 0.001 mm on a bar through a face), same
fade, `keep` and halo. Walls (input `walls`, mm, default 0 = solid; FINDINGS "Walls and chamfers"): the design space
hollow, `nodes_fea._hollow` = everything deeper than that inside the part (CAD bodies measured again with a band of
walls + 1 mm: beyond their usual 2 mm band distances are interpolated) less Keep and the skin's bosses
(`T.skin_body`), joined with a connected Avoid and from there an Avoid body like any other (in the topology key
through its own key, cropped exactly, its rims broken by Edges too). `density_field(avoid=)`: Avoid's elements
count as outside when the members are extended, so a member by an Avoid body runs straight on into it and the exact
cut leaves it a flat face (before, the smoothing pulled the surface back from Avoid: in walls every member was flat
outside and round inside; not the gap's elements, which nothing cuts). A hole's faces are faces like any other: a
blind hole ending in the hollow has walls round its end, and a Skin round it is a ball in the hollow (hold a
countersunk screw by its cone). Members are then strips of a wall, flat outside
and inside, each wall with its own pattern; Min thickness must not be over the walls (6 over 5: not settled at 200
iterations, cavities), Max thickness is measured across the wall and does nothing, and members get narrower only with
Keep % (the hanger: 50% a truss, 45% three separate brackets). Members as bars (inputs `members_as` optimized /
bars, `bar_form` follow / straight and `bar_size`, mm, 0 = auto; none in the topology key; `engine/fea/bars.py`, `nodes_fea._bars`; FINDINGS
"Bars along the optimized members"): the optimization only says where material goes, and the members are drawn
again as straight bars. `bars.trace`: the smoothed members and the fixed bodies (bosses, Keep) on the element grid
are thinned to centre lines (skimage's 3D `skeletonize`: it keeps loops and connections, what hangs loose shrinks
away, so the fixed bodies must be in the solid; a perfectly even-sided lone bar thins to nothing), the lines in the
fixed bodies are dropped and the rest read as joints and chains (`_chains`: neighbours counted on the whole
skeleton, so a line with a leg into a fixed body is a joint held by it; a link of one sample between a joint and a
body is a chain of its own: taken for a ring it left the hanger's outer eyes hanging on their back struts). Then
loose ends under `SPUR` x the width go, a joint with two bars is none, joints within `MERGE` x the width become one
(a held one keeps its place), each member's line follows its joints as they move (`follow`), held joints come
to rest in the middle of their body (`nodes_fea._settler`: the node walks up the signed distance from the body's
surface to its ridge, a boss's axis or a plate's middle, at most `INTO` x the width: every bar at a boss ends on its
axis and the eye has one outline; straight on by a width they ended past it; signed, since the trace leaves a held
joint on the last free sample, up to a sample or two outside a thin ring, where the distance inside was a flat 0:
at detail fine such an end then counted as in no boss and its square end stood beside the eye), and each line
is cut into straight pieces within `STRAIGHT` x the width (Douglas-Peucker), whose corners are turned in arcs of
`ROUND` x the width (`_rounded`: a true arc touching both pieces, at most 0.45 of each, as pieces turning `ARC`
degrees each; a bar bent at a sharp corner had a crease inside the bend and across its chamfered faces). Bar form
follow (the default; FINDINGS
"Bars that follow their members"): a bar keeps its member's form instead. Its line is the member's own, smoothed
(`_smooth_line`: continued past each end by its mirror image, so the ends stay and the middle does not move), bent
to a moved joint only within `BEND` x the width of it (`follow_joints`; by shares a chord whose ends moved 13 mm
into its eyes moved 13 mm all along). Its width is the member's there: every line sample's share of the material
(the free samples nearest it) over the length of line it stands for (of the smoothed line: a zigzag of samples
read 30% low) and over the member's thickness through that sample along the bar's normal made square to the line (`normal=`, `SPAN`; where that is shorter than `SPAN_SURE`, on the design space's middle ridge or for a member running at a face, the rest of the member's: walked in steps of the raw gradient's length, a 5 mm strut read 11-14 mm thick and 2-4 mm wide, and the clevis's bars came out deep and narrow, 0.70 -> 1.09 when fixed),
smoothed, at most `WIDEST` x the member's median; line and width together are cut into pieces within `CURVE` x the
width (Douglas-Peucker in x, y, z and width), each piece a taper. `bars.mirrored`: with Symmetry the low
side's bars and their mirror images (the skeleton is not quite symmetric). `bars.body`: per piece a stadium outline, tapered
from `width` to `width_b` (iq's uneven capsule in the bar's plane), in the plane square to its normal (the design
space's gradient at its middle: its faces lie as the nearest face) times a slab along it; a member's pieces
(`member=`) are joined plainly, they share their end circles (blended, every joint between two pieces bulged), the
members' outlines are blended (G2 `bulge`, Fillet) on prisms `TALL` taller than the bars and the
faces are the slabs' own, so fillets never pillow the flat faces; the blend is per member (`blend` (n,):
`_bars` gives a bar fillets of max(Fillet, `BAR_FILLET` x its width, at most `BAR_FILLET_MOST`), members are
laid widest first and each joins what is there by its own blend, so the narrower bar decides a fillet, as in the
frames; the bosses and Keep are joined with the bars' middle radius, and the bosses' field is right that far out)
and only within a `layer` (the members of one plane, a wall's: across two walls a blend was a web from wall to
wall cut to the two slabs, a patch of skin and voids beside every eye; the layers are joined plainly, except round `knots`, joints where the ends of members of two or more layers lie together, a free 3D frame's: a ball there and a blend in space of the finished layers that fades out within twice `BAR_KNOT_REACH`, `nodes_fea._bars`; `BAR_BY_JOINTS`, off: an experiment that lays a free part's bars by their joints' planes, FINDINGS "Bars laid by their joints"; a free part's joints outside the bosses and Keep are lofts instead, `BAR_LOFT`, `bars.lofts`, FINDINGS "Lofted joints": every member is cut square `LOFT` x its larger side short of the joint, farther at sharp angles, and between every two members there is a loft along a cubic Bezier that leaves the one's line where it was cut, in its direction, and arrives on the other's so, its width, thickness and faces going evenly from the one's to the other's, never twisting over 45 degrees since a section turned a quarter with its sides swapped is the same; no ball, no fillet in a plane; a stub member with both ends in one joint is left out, and so is a loft tighter than half the bar's side, a hairpin between bars that leave side by side, where both its bars have other lofts; `body(curves=, flat_a=, flat_b=)` works a loft out as it is, per span on the samples' nearest points of the curve by 5 Newton steps from the span's middle, a sample being a span's only where the steps came to rest square to the curve, each loft a layer of its own joined plainly, also near knots, whose blend in space drew the cut ends out into stripes; as straight pieces a loft's faces showed every piece as a rib; where lofts of different planes come together they leave a three-sided dimple and creases where they cross: `BAR_FILL`, `bars.fills` reads the bars as drawn on samples `FILL_VOXEL` apart round each lofted joint, smooths them over a sample and lets their surface flow outwards (`bars.flow`: a level set flow as Even out's, numpy on the host, explicit steps on the samples near the surface) for `FILL_TIME` x the bars' side^2: by its larger principal curvature where that is hollow (a pit, hollow in every direction: it fills flat) and by what its smaller one is hollower than 1 / (`FILL_SHARP` x the side) (a groove sharper than that radius, a crease or the foot of a step: rounded to it)); `flow(ridge=)` can also round convex edges (`FILL_RIDGE`, a `cut` patch, gated by `body(seams=True)`, the second nearest loft's values): off, since a union of lofts makes only hollow creases and every sharp outside edge is some loft's own, the joints' rims and the step tops alike, and three lofts overlap all over a joint (FINDINGS "Sharp edges rounded too"); one plane per joint, `LOFT_PLANE`, and a mix of a joint's lofts (taken out again) left off too; a node per joint, `LOFT_NODE` (faces from the convex hull of the bars' cut ends, the outline from the lofts, FINDINGS "A node per joint"): no steps but faceted, built and off until the user chooses; patched joints, `nodes_fea.BAR_PATCH` / `bars.patches` (as Rhino's Patch: one loft's surfaces kept, the rest of the joint a thin plate through them, `_biharmonic`, a "replace" patch), the same, FINDINGS "Patched joints"; face by face, `LOFT_FACES` (each joint face its own patch: Shepard's mix of the bars' face planes, the lofts' outlines for the sides), the same, FINDINGS "Face by face"; a face, a bend between two bars (hollow one way, straight the other, rounder than that), a slot's walls and a round opening wider than twice that radius do not move, so it needs no rules about openings (the user's point: what is sharp, or hollow all round, tells a defect from what is meant to be hollow); what that adds is a patch of samples per joint (`fields.spline_values`, a sampled body's cubic B-spline) joined plainly in its box, `FILL_UNDER` under the flow's surface, so a face nothing was added to is the bars' own, and fading out past the joint's core; taken out again, FINDINGS "Filling them flat" and "A flow instead of balls": balls rolled over the joint (lumpy pads, lids over openings, and the rules against those took most of the fills away), caps from the convex hull of a joint's three lofts (ripples over every loft face), smoothing the solid (a film in every bend, rings on hollow faces); `FILL_SHARP` 0.6 and `FILL_TIME` from 0.35 closed openings 4-5 mm wide, and a strict `FILL_GATE` left a dot at the bottom of a filled pit; what no fill takes away is the steps where a joint's lofts cross at different depths; `_bars` 6 -> 33 s for the bolted bracket's 11 joints on the CPU; walls keep their fillets in the plane; or Joints (input `bar_joints`, lofted / PicoGK / folded (**Folded bars** below), not in the topology key; FINDINGS "PicoGK joints") PicoGK: `bars.square_tubes`, each member a straight-sided tube along a spline through its pieces (`TUBE_TURN`; its section, `_section`, with the Edges' chamfer or round, flat ends), laid out from its joints (FINDINGS "Bars laid out from their joints", "Joints in space"): every joint has a plate, the bars that leave it within `JOINT_PLANE` (15) degrees of one plane (their ways read `JOINT_LOOK` x the side out, the plane unweighted: by size² a wide bar decided it), all of them at a planar joint; at a joint in space the largest such set (bars' sizes x how nearly the plane lies along the design space's face there: by size alone plates stood 54-71 degrees to it and the crop cut wedges off them), three of four or two of three, and the rest are struts that end in the plate's middle plane (`JOINT_STRUT_FACE`; cut along its far face the end stood out beside narrow plate bars) with their own section, turned square to the plate (`JOINT_STRUT_TURN`, `square_to`: two faces across the plate and two meeting it along lines in it, whichever is the smaller turn from their own, and so all along, `JOINT_STRUT_BACK` 0: turning back to their own section, 30-43 degrees within an eye's arm 11-14 mm long, made a fold across it; the fit only shifts them near the plate and they are turned square again after it) and narrowed there to the plate's widest bar, their footprint on the plate both ways, but no narrower than keeps the plate's bars' sections together (`JOINT_STRUT_FIT`, `JOINT_STRUT_AREA`, over `JOINT_STRUT_TAPER` x their side: an eye's short arm 13 mm wide stood out of a corner of 4-6 mm bars as a box at an angle; narrowed to the widest bar alone, to 32 mm2 where its two bars had 53, it was the stress peak, 0.90 -> 0.75; FINDINGS "Struts square to their plate"); no convex nodes (their facets were a band beside the next joint). The plate's bars end at its middle, run into it in its plane (laid in it over `JOINT_LAY`), stand across it as thick as the joint (the median of their sizes across it; a bar on its edge there, its width across the plane, is the same rectangle named the other way round, `upright`), as wide as keeps their area (evened out over `TUBE_AREA_SPAN`; 3 narrowed the bars by their eyes), so their faces are flush and the joint is flat; two of them within `JOINT_ON` (35) degrees of straight run on through it as one bar, bending from one shared line over `JOINT_THROUGH` x the side (`run_through`; meeting at an angle, the inside of the bend was a sharp V); of two neighbouring bars there the narrower widens over `JOINT_FLARE` x its side to the wider's width x -cos of the angle between them (all of it where they run on through the joint: the wider one's end corner stood out as a step); where its bars leave a side open (over half a turn between two) a round join (`_round_joins`: the bars' outer half sections turned round the middle) instead of a convex node; a bar between two planar joints turns from the one's plane to the other's along a rotation minimizing frame (`_transported`) and the rest spread evenly (mod half a turn, to stand across the other plane with its thickness or its width, whichever turns less), rings `TUBE_TWIST_RING` degrees apart (farther, the twisted quads' diagonals rippled); with one plate it turns back to its own section at an end in a boss or Keep (kept in the joint's orientation it stood 29 degrees against the face there, where the fit is faded out: a cut stripe; not at a joint in space: a 12 mm bar twisted 27 degrees), fitted into the design space (`bars._fit`, outside walls; FINDINGS "Square bars fitted into the design space": drawn round the member's centre line, a bar along an edge, a slanted face or in a wall turned against its section was half cut off by the crop): its move, a turn about its line (`TUBE_TWIST`, at most 20 degrees: twisted bars looked crumpled) and its sides' narrowing or widening are cubic B-splines along it (`TUBE_KNOT`), the change that bends least (`TUBE_BEND`; the least change alone made waves), sliding along its line dear (`TUBE_ALONG`: bars slid out of their eyes), its area kept above all (`TUBE_AREA`: narrowed alone, deflection 10 -> 25 mm), that keeps every corner of its sections `TUBE_CLEAR` inside: the design space's distance and gradient (`_bars`' `space_at`) taken as linear round the corners, least-distance programming by NNLS (`_least_move`, eased per ring where it cannot fit, `_eased`), measured again `TUBE_SOLVES` times; rings in a boss or Keep need nothing (an end hangs into its eye's hole), change dearly (`TUBE_HOLD`) and the fit fades in over `TUBE_HELD` (2) x the side from them (fitted up to the loaded eyes the bolted bracket bent 56% more); tubes fitted alone, then again with each joint's ends held where they went on average (`TUBE_JOINT`: alone they came 7 mm apart); within `JOINT_FIRM` x the side of a planar joint the fit only shifts a tube (its turn, shape and tilt there `TUBE_HOLD` dear, `_fit(firm=)`), and after it every plate is laid out again where its ends went: its bars in its plane, as thick as the joint, their faces turned back into it, the bars that run through on one line (the design space's faces tilted ends 7 degrees, a hairline crease; turned bars about their lines, 6.4 to 8.1 mm across one plate; swung one 19 degrees); a joint with no two bars in a plane would get a node, the convex hull of its bars' end sections and the same `NODE_OUT` x the side along them; made voxels by LEAP 71's PicoGK (`engine/picogk.py`: its Windows runtime by ctypes in a process of its own, `-I`, so a fault or Stop ends that process only; installed by `tools/get_picogk.py` in %LOCALAPPDATA%\DesignEngine\picogk, else an error on the card), joined and closed by the bars' middle fillet (DoubleOffset +r, -r: every inside corner an arc of r), back as its mesh, reduced within `PICOGK_TOLERANCE` x the voxel (`PICOGK_SIDE` voxels across the thinnest bar) and kept on the SSD (`nodes_fea._picogk_bars`, `PICOGK_VERSION`), the body the distance to it (`body_from_mesh`), joined to the bosses and Keep by the engine's fillet as before; Section (`bar_section`, square / round, not in the topology key) round: `bars.round_beams`, each member a run of round beams of the square section's area along the same spline, PicoGK's Lattice (`picogk.closed_mesh(beams=)`: a cone between two balls), no nodes (the balls meet at the joints); where the design space is thinner along the bar's normal (`_bars` room: walked to its faces, the distance is exact near them only) a stadium of the same area made of beams side by side, moved off the faces, evened out along the bar (`ROUND_*`), never flattened in a boss or Keep; not with Walls; FINDINGS "Round PicoGK bars"); a slab
reaches a sixth of the blend past its bar's outline (the whole blend: a tab beside every eye); the rims between the two chamfered or rounded
(Edges); member by member on the samples round each, as the pipes (blocks bit for bit, GPU = CPU). Width: Bar size,
or the member's own (straight: its mean section over its mean thickness). `nodes_fea._bars`: a member's pieces get
one normal and lie in one plane where most of its length looks one way (`BAR_FLAT`, `BAR_MOSTLY`: near an edge of
the design space single pieces look the neighbouring face's way, and a joint inside a boss lies at the boss's
depth; pieces a hair askew of each other were shards at every joint between them; in a free part its ends in a boss or Keep stay where the trace put them and the member bends to them within `bars.BEND` x its width, `BAR_ENDS_STAY`: laid in its plane whole, a bar running up beside a ring had its end pulled 7 mm out of the ring, a square end beside it; a member that looks no one way, deep in a free 3D part, gets the plane its line bends in, `BAR_BENT`, and is laid in it when it leaves it by under `BAR_LIFT` x its width: FINDINGS "Bars deep in a part"). In walls every
bar is a strip from `BAR_COVER` + Edges outside the design space's face (which cuts it and breaks that rim) to
`BAR_PAST` past the hollow's, which cuts it, sharp (a hair short of it a slot was left under Keep; an edged cut
between two faces a hair apart left streaks), its depth measured from its middle straight out along its normal. When the bars leave the part in
more pieces than the members did (plates, which have no centre line), or more than `BAR_STUBS` of the members' length is in
members shorter than `BAR_STUB` x their side (a web, not a frame: the wall bracket at Max thickness 4, 136 members, 48% of
their length in stubs, drawn as bars a tangle; the brackets 3-10%; FINDINGS "A web is no frame"), the optimized shape is
shown with a warning. The note says "drawn as N bars W mm wide" and its safety factor is the bars'. Measured:
smoothing 1.6-2.1 -> 0.4-0.7 s
(no marching cubes or mesh smoothing on the host), a view's 7-17M samples 0.03-0.11 -> 0.014-0.035 s on the GPU and
1.4-2.5 -> 0.06-0.16 s per eighth on the CPU (no search tree per worker), hanger and brackets one piece, mass within
0.9% and deflection within 1.7%. `density_mesh` (the same steps, then marching cubes and Taubin smoothing) stays for
tests and comparison: it turns the
densities into a smooth closed mesh (its array work on the GPU when `SMOOTH_GPU_BYTES` per sample fit beside the
headroom, `_smoothing_module`; the node makes room first as for an analysis, `nodes_fea._room_for_smoothing`:
this process's GPU caches, then idle workers, and logs a smoothing left on the CPU; else or on running out of
memory the CPU: the same code on either, `_modules` by the
arrays' device; a fine result's 39.7M samples 87 -> 8.6 s; CuPy's pool given back between the steps; marching cubes
on the host, since Warp's splits cells along other diagonals and the Taubin smoothing then moved vertices half a
sample: the shape is the same to 1e-5 mm whichever ran it; extended straight out past the design space, the state's `space`
mask, not into Avoid or the gap, from the nearest element inside, which the design space then crops (except members lying along a face, touching it with their side: `_lying_along` tells them from plates on a face and members running into one by the spreads of the elements round each contact patch, and a kiss from a member flush all along a face by how far it touches its main face (`ALONG_SHORT`, `_main_face`: the contact's elements whose CAD normal is within `ALONG_FACE` of the commonest, since a leg bending round a concave knee touches both faces and joined read as long as a flush strip), and empties the patch by the CAD body's depth before the extension, so the strut stays round inside the face instead of a D-shaped flat on its crest; not with Avoid or Extrude along; FINDINGS "Members lying along a face");
after smoothing, outside `crop` (the design space less Avoid) no sample is more solid than the nearest
one inside it, and loose bits are found in `crop` itself: a surface bulging over a hole wall left
paper-thin loose shells once cropped;
Gap to faces keeps elements near the design space's faces empty except around supports, loads and
Keep, `_gap_cells`; Smoothing blurs the signed distance to the densities' 0.5 surface
(`_surface_distance`; members keep their thickness, thin ones get at most `LIGHT_BLUR`), the level
chosen so the material in the design space stays that of the densities; Smoothing (default 2) is not
part of the topology key, so changing it never optimizes again; `thicken` moves what is still thinner
than Min thickness out smoothly, and `cut_tips` takes off what it cannot help, the points and ribs the crop leaves of
skins and plates at holes and folds (`TIP_SHARE`, `TIP_SECTION`; only what reaches `TIP_OUT` ball radii out, hangs by
one patch, has empty space all round it, `_free_all_round`, and under `TIP_FACE_SHARE` of a support's or load's faces on
it: a sharp edge, a strut as thin between two thicker places, a plate or flange as thin, a thin spot in a skin or a
loaded pin stays; thin is measured against Min or Skin as set, `tips_under`, never the grid's 3 elements, and with neither set
nothing is cut; the card's note counts them), and it says in `mesh.metadata["unreached"]` which loads the shape leaves
in the air (`_unreached`: over `REACH_MISS` of the force on no piece joined to a support, so a load on a loose piece or
one of its two holes counts; a warning on the card, from `_result`); the eroded design's filter counts the faces as empty,
`filter_empty`, so plates lying on them are not half as thick). Smoothness (off by default) minimizes
compliance x outline^Smoothness, the projected design's outline (`Optimizer.outline`; the filtered
densities' outline rewarded thin grey members and never shrank the real surface); Symmetry lays the
grid symmetrically about planes through the design space's middle and averages the sensitivities with
their mirror images (`Problem.mirror`, `symmetric`), so free densities stay exact mirror images; both
are in the key only when set. Extrude along (`extrude`: none / x / y / z, `Problem.extrude`, in the key only when set; step 1 of docs/ORGANIC_PARTS_PLAN.md, measured in FINDINGS "Extrude along"): the free densities of each grid line along the axis are one design variable, so members run straight through the design space with flat sides: sensitivities averaged along the line (`Problem.along`, after Symmetry's), x set to the line's mean after every update and after a coarse level's handover, dead ends pruned as whole lines; the filter's cone is its middle layer only (in the plane; kept in a cubic array, which the convolutions and `gpu.Volume`'s taps expect), so a member's thickness is its width seen along the axis and the eroded design loses nothing at the two faces; Max thickness's neighbourhoods are in the plane too (`_gauss`), `_room` measures the design space seen along the axis, Members and Max section are off with a note (and out of the key). Keep % must leave room for walls Min thickness wide: a 30 x 10 mm outline at 30% with 3-element members fell apart. Sample: `recipes/topo_hanger_extruded.json` (a plate as Keep, a wedge-shaped web under it, held by its four outer screws, each of the three shafts loaded alone three ways: 9 load cases, which is what gives a web of triangles; Fillet 4, Round edges 2; `tools/make_hanger_sample.py` writes its STEP file, the rounded outer edges are CAD's). `recipes/topo_hanger.json` is the same part free in 3D with Walls 6 mm (no Extrude along, Symmetry x, Keep 50%, Min thickness 5.5, Fillet 5, Edges 1.5 chamfer, Members as bars, Bar form straight, 7 mm (the user's choice of the bar forms, 2026-11-14), held by the countersinks of its four outer screws, faces 29, 30, 33, 34, the loads 12 mm in front of the web by their Offset, so the shafts twist it): a truss of 11 square bars 7 mm wide running to the shaft eyes, their bends arcs and their joints 5 mm fillets, in the front wall and the back wall, which is what the user's reference is (not an extrusion, and its members are square bars with chamfers, not round struts: without Walls the free 3D result was a flat-faced truss with round struts behind it, which the user turned down). Start coarse (default yes, fine detail only, in the key then): `T.levels`
gives the coarser details whose elements can hold the Max thickness, `_optimize` runs each until the
projection sharpness reaches `HAND_OVER[level]` (`Optimizer.run(hand_over=)`), then `handover()` /
`take_over()` move the design variables (trilinear, `_transfer`), sharpness, iteration count and history
to the next grid; states carry their `level`, so a Stop continues on that level. Prefer (a guide body,
`Problem.prefer`: 0..1 per element, fading over `GUIDE_FADE` x the thinnest member) rewards the design's
material there in the sensitivities (Prefer strength x the mean stiffness sensitivity; negative keeps
material away softly); in the key only when set. The node analyses its
shown body with Static Analysis (`nodes_fea._check`, sized from the shape's own volume, finer than the
optimization's grid: on that grid a strut web came out 38% too stiff; the solver's progress on the card,
`_solver_progress`; kept in `_TOPO_RESULTS`): safety factor
and deflection in the note, warnings below 1 or for large deflections; Show colours the body by that
analysis (`paint="result"`, output `result`, None while Show is shape). Dead ends (default remove,
`T.dead_ends`: regions of the design under `DEAD_SHARE` of the median stress that reach the surface and
meet the rest through one patch, or carry nothing, `DEAD_IDLE`; with `reach`, only those sticking out
farther than that): while optimizing, every `PRUNE_EVERY` iterations from projection sharpness
`PRUNE_BETA` to the last, a solve with the design's own stiffness finds them (`Optimizer._prune`; the tree of the supports' and
loads' faces built once, `faces_tree`, each set of faces sampled once, `_face_points`; quiet
patches of member surfaces included; its sensitivities come from the eroded design, where they look
loaded): what lies farther than Min thickness (`min_member`) from what stays is emptied and kept empty
(`pruned`, saved in the state; `_upper` caps growth at 0), nearer it is set to `PRUNE_REGROW` (a variable
at exactly 0 never grows again), so members keep room to grow; in the key as `prune` (results optimized
without are still shown, trimmed, with a note); after smoothing what sticks out farther than Min thickness
is emptied in the densities by the final body's analysis and the body smoothed and analysed again,
`DEAD_PASSES` rounds, the cut kept on the SSD (`topology-dead-ends`). Max iterations (input, default `MAX_ITERATIONS`) is not in the
key: states say whether they `settled` or stopped at it (`T.settled`, `T.finished`; older states: done
under 125 = settled), and a stopped one continues when it is raised (`Optimizer(max_iterations=)`, power
vectors kept unless settled, so it continues exactly). A state with nothing left to do (`T.finished`) is told to the
card as soon as the node has read it (`core.report_finished`, event `finished`; `out.finished` in node_done for the
cached node; `status.finished`): the result takes minutes to build, and a settled design's Optimize looked dead, so
`OptimizeBar` shows Finished ✓ and why instead of a button that does nothing. A click shows Starting… (`store.starting`)
until `/api/optimize` answers, which is when a running preview has stopped. Node
Topology Optimization only computes when its hidden `compute` input is set: `build_run_graph`
sets it for the node of an "optimize" job (`/api/optimize`, queued like exports: `LONG_JOBS`) and
in exports, and `stamp` (`Session.stamp`, bumped after such jobs) makes previews read the saved
state again. States are in `cache\topology` (`load_topology` / `save_topology`, keyed by
`topology_key`; bump `TOPO_VERSION` when the method changes), checkpointed every 5 iterations and
on Stop (unfinished ones with the power vectors, so a resumed run continues exactly; both stay in the optimizer's
thread: at fine detail a live view takes ~0.1 s every 3 iterations and a checkpoint ~0.05 s every 5, under 3% of
~1.7 s iterations, and a thread beside it measured no gain, 2026-11-09);
`core.report_view` shows the shape while it runs (`live_view` event, `topology.LiveSurface`); a node's first
output can carry a `note` shown on its card.

**Folded bars** (Topology Optimization's Members as bars, Joints folded; `engine/fea/folded.py`,
`nodes_fea._folding` / `draw_folded`; FINDINGS "One outline folded round the walls", "Folded bars in the editor"):
for a part of thin walls (a hollow CAD body as the design space, or Walls). The bars are not joined: all walls are one
sheet, the bars and the rings round the eyes one outline on it, and the solid is what lies under that outline as deep
as the walls, so a bar goes round a corner like a folded strip and every corner of an opening is an arc. Lengths marked
k are for walls of `WALL` (8) mm and grow with the walls. `outside(mesh)`: the CAD body's outside with its holes closed
by lids, from the B-rep faces: a hole is a border loop running the other way round in the face's own (u, v) than its outer
one, beyond which the next face goes down (a boss's foot goes up); a mouth across several faces is known by its hollow
cylinder (`_mouths`); with the lids in, the closed shells with something in them are the outside (a blind hole's bottom and
its lid are a closed shell of no volume), the rest lies behind lids: the hollow, and the walls' thickness by rays
straight in. `Skin`: that outside sampled, its edges rounded (`ROUND`; `OUT` for the part's own faces; less, `ROUND_LESS`,
where a ball of it does not fit), its inside corners softened (`SOFT`: what the outline is folded round); it runs straight
on past the walls' ends and into Keep (`contacts`). `Drawing`: the members traced (`bars.trace`, follow=True: straight
chords cut an edge of the part through its hollow), laid on the skin, joints nearer than `MERGE` one, each member ending at
the ring of the hole it is held by (`holes`, `eyes`: a hole's ring on each side its axis comes out; a hole on through the
hollow gets a tube between them, `sleeves` / `tubes`, or, with the rings closer than `DRUM` x the walls, rings that meet
halfway, `half`; Walls' hollow is not cut there: along a ring's own side it left a wavy seam); members on walls inside
the part (`INNER`) are left out, and over `FOLD_INNER` of them it is not drawn. `layout`: curves of least bending in the sheet, the heaviest first, members within `TURN` degrees of straight through a
joint one curve; `outline`: the openings' corners arcs of min(`BEND`, `OPEN` x the inscribed radius), openings under
`OPEN_LEAST` filled, judged by what shows of them outside
Keep, and at Keep also those its fillet would close (`_fill_slits`); `solid`: the values, the rims broken by Edges (round or chamfer; at least `RIM`); round an eye the
outline goes straight in along its axis, no deeper than its own wall (`EYE_PAST`: past it lies the wall beside it);
beyond `KNOWN` k the values are distances to the nearest surface point (`_far_out`: the fillets to Keep read them). `sized` (Bar size
auto, on Optimize, after the optimization): the members' and rings' widths from the part's own stress, up to `ROUNDS` (6)
rounds of drawing it at `FOLD_VOXEL` and a Static Analysis at medium, stopping when no width would change by `STILL`, at the
mass of the optimizer's own shape (`_result`'s `plain`, whose analysis finds the dead ends too; at least `ROOM` x the
thinnest bars' mass, at most the widest's / `ROOM`: bars as deep as the walls can weigh more than the optimized shape at
their thinnest); stress alone wanders, so the round kept is the best SF^2 / deflection near that mass. The widths are
saved after every round (`_sizes_key`, `save_topology`), the memo key counts the rounds; a preview draws the saved ones
or says "press Optimize to size the bars". The finished drawing is kept on the SSD (`packed`). When the part is
solid, falls apart or its members lie inside, the optimized shape is shown and a warning says why. Not kept: Gap to
faces. Its peak in RAM is ~5 GB on a fine part: one at a time beside anything heavy.

**Optimize for strength** (input `goal` stiffness / strength, `safety`; `engine/fea/strength.py`, `engine/fea/mma.py`;
FINDINGS "Optimize for strength", the prototype's measurements before it): the lightest shape whose stress stays under
material strength / Safety factor in every load case. `StrengthOptimizer` is a `topology.Optimizer` (Problem, filter,
`carrying`, `_solve`, state, handover, live view, Max iterations) with its own `step`: the eroded design's element-centre
von Mises relaxed by xc^0.5, over elements at least half in the design space and not within `NEAR` (2) of a support or a
loaded node, all cases in one P-norm (8) scaled to the highest (damped), its gradient by an adjoint solve per case (slab
by slab, `_stress` / `_adjoint_load`), then MMA with the volume as objective from the full design space (moves 0.03,
sharpness doubling every 30 iterations or once settled; Max thickness / Max section a second MMA constraint). MMA runs
on the problem's arrays (CuPy: 0.13-0.19 s a step for 250k-1M variables, 0.84-3 s on the host). Settled when the volume
is steady and the highest stress at the limit, or steadily over it (`over_limit`: no shape in the design space holds it,
a warning). `prepare(allow=)` skips the Keep % checks (target 1: the start is full); `topology_key(allow=)` puts the
limit and `strength.identity()` in the key and leaves Keep %, Smoothness, Prefer and pruning out (not used: the volume
objective empties what carries nothing). Max iterations 0 = auto: 125, strength `MAX_ITERATIONS` 300 (runs settle at
110-140). The note adds the optimizer's highest stress, and when the checked part's safety factor is over `SAFETY_NEAR`
(1.15 x) off the one asked, what to type (safety^2 / got, never under the input's 1): what is limited is the eroded
design's element stress, before smoothing and fillets (the rounded L-bracket asked 2.25, got 3.83; the clevis 2.56;
with mixed cases asked 2, the clevis 2.44, the bolted wall bracket 3.73, the extruded hanger over 10: FINDINGS
"With mixed load cases, in the editor"; and the other way, unsafe: an upright with nine combined cases asked 1.5
and got 0.80, plates 3 elements thick read at their centres, FINDINGS "The clevis's knee, and an upright"). `CARRYING = False` (stress of the
design itself) broke the load path at sharpness 16. Measured at medium on the GPU: rounded clevis 85 s (the prototype's
319 s), the same 48.8 g at safety factor 2.56.

**Shape optimization** (inputs `shape_opt` off / strengthen / strengthen and lighten and `shape_rounds`, Rounds,
default `SHAPE_ROUNDS` 8, neither in the topology key; `engine/fea/shape.py`, `nodes_fea._fitted`; FINDINGS "Shape
optimization of the peaks, a prototype" and "Shape optimization in the node"): after Mattheck's CAO, the finished part's
surface moved round by round, one Static Analysis a round (the check's element h fixed at round 0's): out where the
surface stress is over strength / Safety factor while the check's safety factor is under it (over it, what the samples
read over the limit is where the check does not count it: the filleted motor mount at 2.05 for 2 moved by its wall
bolts for ten rounds; Safety factor then shows in the stiffness mode too), and with lighten in
where the highest stress across a member is under `LOW` of it while the part is over (1 + `SLACK`) x the target. The
move D (mm, out > 0) is on samples about h / 2 apart (`shape.plan`, at most `MAX_SAMPLES`, `EDGE` samples at 0 round
it), a cubic B-spline that keeps its edge's values beyond its samples (`fields.sampled_values`), taken off `_result`'s
body before its crop (`_result`'s 5th result `extra`: `pre`, `rebuild(move)`, which crops as the body is and joins Keep
again): where D is 0 the fillets, bosses, bars, Keep, Avoid and Edges stay exact. `shape.Fit` samples the uncropped body,
the design space (with Keep, less Avoid) and Keep once; `Fit.step` is the prototype's rule: growth held at full height
`GROW_AROUND` x h round each sample over the limit, then smoothed along the surface; the check's own peaks (cases, hot
spots) counted within h of where they are; growth on the design space's faces spread over the thinnest member's width;
nothing for stress within `SUPPORT_NEAR` (3 x h, as far as the check's `_near_supports`) of a support; trimming gated by the highest ratio across the member, never to
under the thinnest member, never within the skin's reach of the faces of supports and loads. `shape.run`: round 0 is
`_result`'s own analysis, the best round the lightest at `OK` x the target or more, else the safest; it stops when no move
is over `STILL` x h (settled) or after Rounds; the next move is worked out after the last round too, so raising Rounds
goes on exactly. Rounds run only on Optimize (`compute`), after the optimization; the state is saved after every round
(`save_topology(compressed=True)`, key `_fit_key`: `_result_keys`' memo key, the target, lighten and
`shape.identity()`): the best round's D and the next one at float16 (`PRECISION`: what a preview reads back is what was
analysed, bit for bit, so its displacements come off the SSD), the history, `settled` and `blocked` (the share of the
surface over the limit that lies on the design space's faces). A preview applies the best round saved (its analysis kept
in `_FITTED`), or says "press Optimize to fit"; the card's Optimize is not finished while rounds are left (`fit_left`,
before the result is built); a fit short of the target says why (`SHAPE_BLOCKED`). Each round shows in the 3D view
(`Fit.view`). Measured in the node, medium, GPU checks, 10 rounds at most: upright 1.08 -> 1.50 for +0.3 g (664 g) in 2
rounds, then settled; fork crown 0.98 -> 1.60 for +4.6 g (733 g); motor mount 1.44 -> 1.50, blocked by its design space's
sharp inside edge (100% of the surface over the limit on its faces); lighten: clevis 54.8 -> 50.3 g, 2.46 -> 2.36,
deflection +26%; wall bracket 16.5 -> 14.6 g, 3.73 -> 3.02, +36%; rocker 204.6 -> 174.9 g, 2.14 -> 2.10, +27%;
20-30 s a round. A preview after a restart rebuilt the same body (key) on all six.

**Frames** (`engine/frame/`, plan and status in docs/FRAME_PLAN.md; node Frame Optimization in
`engine/graph/nodes_frame.py`, run on Optimize like Topology Optimization, results in `cache\frame`,
bump `FRAME_VERSION` when the method changes; the body, `frame/geometry.py`: one Warp kernel for
every profile: round bars and tubes round one quintic spline per continuous bar (`geometry._curves`,
C4, straight on past its ends; the kernel's `_closest` Newton steps; per bar the piece whose curve point
is nearest decides, then its ends are rounded, `ramp`), rectangles with holes as mitred pieces; it keeps
the nearest *different* bars (`kernel.SLOTS`) and blends them thickest first, each into those before it
(k from that bar, the thinner of each pair), its fillet faded out between one and two fillet sizes away
(`fade`; the boxes and the outside value `cap` cover two); Fillet continuity G1 / G2 (default) / G3
picks the blend's polynomial (`fields.bulge`, the kernel's `_bulge`) and the ends' rounding (G2 and G3
are `CONTINUITY_SIZE` larger, so the fillet's middle is as deep as G1's; in the frame state's `shape`
only when not G1, since older states were G1). Two nearest bars only tore seams, a union of pair blends
creased, a polyline of capsules creased at every node: FINDINGS "G2 and G3 fillets". Plus the skin
at support / load faces joined with the same fillet (`skin_body`: a piece of faces that is a cylinder,
`_cylinder`, is measured exactly as one, a hole as a ring all round, its ends rounded by `ramp`, the
distance from its axis rounded within half the radius; other pieces by their triangles; the field capped
only past the fillet's reach); `frame/curves.py`: `smooth_bars` makes each
path of linked bars one Hermite spline through all its nodes, and the bars' orientation, shared
with the frame check):
`optimize.optimize_frame` builds a ground structure (`ground.py`: lattice nodes inside the design
space, an automatic spacing made `FINER` while a support or load gets no bar (`Unreached`: a lattice
coarser than a wall can miss it) or all nodes lie on one line or plane with a load across it (`_across`, `Flat`: a
slender bar's single row; its error suggests a spacing a bar apart across where the part is 3 x Min size thick, else
says no frame fits: jumping there made LPs of 6 GB); a typed
spacing is counted before the design space is sampled (`_Inside`: at most `MAX_INSIDE` samples, beyond its grid the
distance grows, `thickest()` measured again round the deepest sample, a part under 4 steps thick sampled again at a
quarter of it; Min size thicker than that is refused), one node per hole or pin and clustered nodes on flat support / load faces; supports whose
nodes lie on one line, `_on_a_line`, get two nodes per bolt hole along its axis instead, else the
pin-jointed frame turns about that line, and holes on one axis (an axle's lugs) nodes round their walls;
a piece of faces acts at one node in its middle, with bars free to leave the design space within its reach,
only if it is a hole or pin (`_cylinder`) or small (`_compact`), else it gets nodes on its faces; nodes
carry their `piece`, so Supports: connect all joins a hole only when none of its nodes is used; a piece chosen twice
(a load on a held face, two loads on one) is clustered alike (`_face_nodes`' memo), so their nodes merge and a load
all on supports or loads that cancel are refused; bars from a face node may leave the design space within
max(half a spacing, `FREE_SIZE` x Min size); a load no chain of candidate bars joins to a support (a neck, separate
bodies) is `Unreached` (`_joined`); candidate bars that stay inside), solves the plastic minimum-volume truss LP (`layout.py`;
one layout's LPs are one model kept in scipy's own HiGHS bindings, `layout._Model`: member adding adds columns, the
Min size rounds change costs, each solve interior point without crossover, the vertex crossover cost as much again and
its duals named 6x the bars to add; a simplex from the last basis, PDLP and the dual simplex took minutes; Stop and the
card's "LP 8, interior point iteration 28" come from HiGHS's IPM callback, `TICK`; without the bindings `linprog`;
member adding above 80k candidates, stopped after `STALL_ROUNDS` rounds that lower the volume by less than `ADD_STALL`
(a degenerate optimum's duals kept naming bars: 30 s LPs for 60 rounds) and going on from the round before's bars,
its reweighting stopped after `PATIENCE` rounds without a lighter layout; the first LP's cost bounds the volume any
truss needs (`Layout.least`): over twice the design space's, the frame is refused at once; `LY.NoFrame` says when Min
size is nearly the part's thickness (`_why_none`);
loads outside `optimize.LP_LOADS` are scaled for every LP together with Min size's area, as the tolerances are
absolute; reweighted LPs so weak bars pay for the smallest size; joint
cost as extra length per bar), moves the free joints off the lattice (Move joints, `joints.py`: sequential
LPs in forces and joint moves together, each joint's balance and the bars' lengths linearized in the moves,
moves within a shrinking box, kept when the layout's LP over the moved joints costs less and every bar stays
inside (`_stays_inside`); then joints that met merge, idle bars go, joints on a straight bar are taken out;
states are judged by their volume after `REWEIGHT` LPs, `_settle`, and the lightest is kept, without idle
bars; `LY.connect` keeps moved positions and joins left-out supports only through joints that did not
move; in the node key only when on), joins straight-through pieces into continuous bars, sizes them
(`sizing.py`: stress, Euler/Johnson buckling over the unbraced length, optimal grouping into *max
sizes*; Max size, `max_size`: the layout's LPs and the joint moves' LPs bound each candidate's tension and
compression by what a bar of that size carries over its own length, `sizing.force_limits`, times a share, so
a load goes over more bars; `MAX_SIZE_SHARES` are tried in turn while bars at Max size fail the beam check,
`MaxSizeShort`, since the elastic frame does not share a load as the layout did; sizing, the beam check and
the body check never go above it; in the node key only when set) and checks the frame with 12-dof beam elements (`beam.py`: clamped supports, von Mises at
the bar ends, linear buckling factor, from two elements per compressed piece: one read a propped column 44% high), bumping sizes until it passes (`optimize._checked`, at least `MIN_GROWTH` a
round; never thicker than fits the design space, `_room_size`: the section's thinner side against the thickest spot;
bars that need more fail as `MaxSizeShort` with `room`, and `optimize_frame` lays the frame out again with that as Max
size; the body check stops there too, the report's `room`); Light bars:
remove then takes out bars under `LIGHT_SHARE` of their strength one by one, lightest force first, each
only if the frame, checked again, passes and weighs less (`_drop_light`: dangling bars go along, loads and
supports keep a bar, nodes left without bars are held in the check; a brace that shortens a compressed
bar's buckling length stays, since that bar would have to be thicker); then the node analyses the
body (joints, fillets, bosses) with Static Analysis at medium and thickens the bars at its most
stressed spot until it reaches the safety factor (`nodes_frame._size_for_body`, keeping the safest
round; one round may dip, two in a row without gain stop it; the beam check before it thickens up to `MAX_ROUNDS`; still short
by a support's or load's faces after a fresh layout, `_spread_where_weak` spreads those faces over several
nodes, `ground` mode "around", lays out again and keeps the safer body; the state keeps
`beam_sizes`, the body settings checked as `shape`, and the `check`, so a changed skin, joints or
fillet sizes the bars again on Optimize without a new layout; the body's key includes the sizes). *Mid-bar joints*:
`ground.refine` adds nodes along the used bars and the LP runs again (not when that makes over `optimize.MID_BAR_LP`
candidates: a note says so; their bars reach twice as far, so those LPs grow dear fast: 2 mm on the block 374k, 11
minutes); a bar runs on (straight or as
one curve) through joints where others land (`layout.continuous_bars`). `layout._held_bars` drops
solver leftovers that reach no support (a lone 0.1 N bar made the check singular). Joining: a list
of design spaces is one ground structure (`ground._Inside` replaces the union's zero seam where
spaces only touch by a voxel distance; bodies are cropped by `geometry.seamless`); *Connect to*
(port type `frame`: a Frame output or a CAD body) adds held nodes on the other frame's nodes and
bars or the body's surface (`ground._attach_nodes`, `Ground.attach`; the log gives the force put
on it, which is not added to the other frame); Join Frames (`geometry.join_body`) draws all frames'
bars in one kernel so joints between frames get the same fillets, and analyses the joined body with every frame's supports and loads (input Check, `nodes_frame._joined_check`; frames carry their material, `FrameRef.material`): safety factor and deflection on the card. A frame laid out and sized for these settings (its state's `shape` the
same) reports `finished` (`core.report_finished`), as Topology Optimization does. Frame view: `node_done` carries
`frames` (`nodes_frame.frame_view`), drawn by `FrameBars` / `FramePanel` in Viewport.tsx. While it optimizes,
`optimize_frame(live=)` reports the frame after every step (the layout's LPs, mid-bar LPs, each joint move and
tidy, sizing rounds, light bars; `_size_for_body` each body-check round with its weakest `spot`) to
`nodes_frame._Live`, which sends `live_frame` events (`core.report_frame`, `live_view`: bars not sized yet as
thick as their force needs; the layout's every member adding round and Min size round with its `numbers`: LP count,
bars in the LP of the candidates, bars to add, volume and volume with Min size; every step's `mass` as drawn; at most
every `LIVE_EVERY` s, every new stage at once, which also moves the card's progress through `optimize.STAGES`; an LP's
iterations go to the card's step through `_Live.tick`, every `TICK_EVERY` s); the editor draws `store.liveFrames`
instead of the node's frames, its body see-through (`ghost`), until the node's result or run_done, and keeps the
run's steps (`liveHistory`) for Replay in the bars panel (`ReplayBar`: joints move and bars are sized in under a
second) and its calculation view (`CalcView`: the stages done, now and skipped, what the stage does, `STAGE_INFO`,
the LP's numbers, the iteration it solves, and the mass over the steps on a log scale; a click there replays from
that step). Show (stress, safety
factor, displacement) colours the body from the body check's analysis (`nodes_fea._check` at `CHECK_DETAIL`,
output `result`, `paint="result"`, as Topology Optimization). Show: candidate nodes (`NODES_SHOW`, also before
Optimize) builds the ground structure Optimize would (`_ground_view`; when a support or load gets no bar,
`ground.Unreached` carries what there was and which nodes are `lonely`), sent as node_done `ground`
(`store.grounds`): `GroundNodes` in Viewport.tsx draws the lattice grey, support / load / connection nodes in
their colours and unreached ones as large red balls over everything, the node's body see-through; with the
section on only the lattice layer one spacing behind the cut, so a wall the lattice misses shows no dots.

**Meshes** (`engine/meshing.py`): `simplify` (pyfqmr quadric collapse, error threshold scaled by
voxel², so `keep` is reached at any voxel size) serves both `decimate` and the blocks. `reduce`
(node Reduce Mesh) works to a tolerance instead: the threshold schedule ends at tolerance²
(pyfqmr's own lossless mode cannot keep borders, `simplify_mesh(lossless=True)` hardly reduces),
folds (triangle pairs on the same vertices) are removed, and around remaining bad edges the
original triangles are kept and the rest reduced again with those borders locked. Mesh from
Implicit Body's `tolerance` runs it per block in the workers (open block borders kept, `snap=False`)
and `tiles.stitch` then reduces only the triangles touching inner block planes (half tolerance).
`engine/dualcontour.py` is dual contouring (sharp CAD edges and Boolean rims at a coarser voxel; plan,
measurements and what did not work in docs/DUAL_CONTOURING_PLAN.md): Mesh from Implicit Body's
`method` (`nodes.MESHERS`); its views get no detail (`server.detail_floor`: details are marching cubes).
In blocks (`mesh_tiled(method=)`, `tiles.dual_blocks`): each block is sampled with `BLOCK_HALO` more,
keeps the vertices of its own cells and the quads of its own edges, names vertices by global cell and
piece, and `dualcontour.join_blocks` joins them by name (fold-repair moves of a neighbour's vertex are
sent as requests); Keep / Tolerance then reduce the whole mesh in the main process.
`mesh.merge` with fuse = yes is a manifold3d Boolean union (main process; ~12 s for the lamp);
`build_run_graph` switches fuse off below Final. Every mesh that ends up in a file after
decimation or fusing goes through `snap_float32`. Never call trimesh's `.volume`, `.triangles`,
`.area_faces`, `.face_normals` or `.is_watertight` on a mesh that is kept (a node result, a CAD body):
trimesh caches 72-216 B per triangle on it, pickled with it to and from workers; use
`meshing.signed_volume` (chunked) or compute on the triangles needed. `field_to_mesh` and the blocks replace NaN /
inf samples (`finite_values`: NaN and +inf one voxel outside, -inf inside, the same in every
block) and record `mesh.metadata` `nonfinite` and `clipped` (the body reaches the grid's outer
samples); `nodes._report_mesh` warns about both (not for a Domain or a lattice's own box,
`fills_box`).
`core.report_message(text, level)` puts a line in the editor log from inside a node (levels
info, warning, error); `core.report_progress(done, total, step)` drives the card's and status bar's
progress (`parallel_map`'s `title` is its step; a node's events go out at most every `core.PROGRESS_EVERY`, 80 ms, the last one and every new step always); runs slowed down to stay within memory say so in the
log (`Evaluator._notice`). Warnings and errors are kept with the node's cached result and sent with
every `node_done` (`messages`), so the card shows them on cached runs too (the hidden mesher's as
`viewWarnings`; a group's inner nodes' on the group). In a worker process the lines go back with
the item's result (`_current.sink`); the same line from many list items is reported once, "(xN)".

**Field normals for views** (`meshing.field_normals`): views, list pieces and details of implicit bodies
(`mesh.view` / `mesh.detail` -> `nodes._mesh(normals=True)`, `tiles.mesh_tiled(normals=True)`) carry each vertex's
normal from the field: central differences at the two samples of the vertex's grid edge (the edge found from its
position: the one coordinate that is not a whole sample), interpolated along the edge like the vertex, pointing up the
values (out of the body). CuPy on the card for a whole body (only the normals come back, `_marching_cubes_gpu`), numpy
in a block's worker. Kept as int16 x 3 (x `NORMAL_SCALE`) in `mesh.vertex_attributes["field_normal"]` (trimesh keeps
it through `remove_unreferenced_vertices`, `merge_vertices` / `snap_float32`, `concatenate`, pickling; decimation drops
it). Blocks: a gradient needs both neighbours and a block's grid cannot start a sample earlier (ALIGN), so with normals
each block's cells move one sample up (`blockmesh.normals_block`, `NORMAL_MORE` 2: 6% more samples): a seam's vertex
gets the same normal from both blocks (one-sided differences were 23° off there); block views then differ from before
in vertex order and last-bit float32 positions only. Only views: Mesh from Implicit Body, Keep, Tolerance, dual
contouring and exports never get them, STL files have none (`DESIGN_ENGINE_VIEW_NORMALS=0` turns them off). On a
sphere 0.02° mean error (the triangles' own 1.0°, skimage's `normals` output 0.6°: not used); creases (hex studs, CAD
edges) are softened over about a voxel. `display_arrays` sends them when every item has them and nothing was
decimated; `pack_meshes` appends them after the triangles (+17% bytes), and view_ready / view_part / detail_ready say
`normals: "i16x3"` (older editors read by the counts). In the editor `api.parseMesh` tells them by the blob's length;
`ViewObject` and `MenuHighlight` set them as a normalized Int16 `normal` attribute instead of `computeVertexNormals`
(0.69 s for 12M triangles); View ▸ Field normals (localStorage `fieldNormals`) draws the triangles' own normals instead.

**Trace** (`engine/trace.py`, `tools/trace_report.py`, `tools/trace_run.py`): opt-in with `DESIGN_ENGINE_TRACE=1`
(`app.py --trace`). Each run (a server job in `Session._run`, else `Evaluator.run`) gets a folder in
`DESIGN_ENGINE_TRACE_DIR` (default `%LOCALAPPDATA%\DesignEngine\trace`, never cleaned up) with each process's spans
(`trace.span(stage, node=, item=, device=, xp=)`; nested spans inherit node and item; `xp` = cupy marks the device gpu
and synchronizes at the span's end while tracing) and samples (GPU use and memory by NVML, CPU and RSS per process,
every 0.1 s, from a sampler process: this file run with `-I`, since a thread was starved 0.5 s by a C extension
holding the GIL). The clock is `perf_counter` (QPC, the same in every process) plus one offset the main process sends
to the workers (`time.time()` on Windows steps 1-15 ms). A traced map's tasks carry `trace.task_meta()` as a 4th
tuple element (none when off). A hook costs ~0.3 µs when off; a new heavy step should get a span.

**Value ranges**: `Field.range` is propagated by interval arithmetic (`fields._interval`,
`_unary_range`; constants, noise and 3D waves -1..1, masks and Smooth Step 0..1 set explicitly). Noise really spans it: `fields.noise` multiplies by `noise.gain(octaves, roughness)` (1 / the largest value on a fixed sample: 1.49 at 3 octaves, as it came it reached about ±0.68) and clips.
`node_done` events carry it to the editor (range tag on the card); Remap's `auto` uses it. A new
field type with a known range should pass `range=` to `Field`. Offsets use it for bounds: body -
d (or + d) grows the bounds by d's reach, and `Field.grown` keeps (the box before, the reach), so
the mesher (`fields.mesh_box`) uses max(Padding, reach - voxel) around the original box: the grid,
and the distance fields cached on it, do not change while Padding covers the offset. A custom
field that keeps a body's bounds should copy its `grown` (otherwise it just gets a bigger grid).

**Caching and memory** (`engine/cache.py`): `memory_limit()` = min(60% of RAM, what the engine
holds + the PC's commit room (`commit_room`: commit limit = RAM + page file, less what all programs
committed) - `COMMIT_STOP`), set when each run starts (`refresh_memory_limit` in `Evaluator.run`,
which also resets the RAM caches' budgets: 20% of the limit, but only of what is held and free) and fixed
during it (recomputed on every check it would grow with the engine's own use). Planning (parallel slots,
`_make_room`, an analysis's CPU memory, a whole-grid mesh) uses `memory_room()` = commit room -
`COMMIT_TIGHT` (a GPU worker that starts takes `backend.GPU_WORKER_COMMIT` of it beside its RAM, since Windows counts
its GPU memory as committed), not free RAM: a full RAM pages other programs out to the NVMe, while running out of commit
fails any program's allocations. `ArrayCache` is a small RAM LRU in front of `DiskCache`, an SSD folder of `.npy`
files (`%LOCALAPPDATA%\DesignEngine\cache`) named by content fingerprint, so all processes share
it and it survives restarts (arrays from `DiskCache.MIN_BYTES`, 64 KB: with 1 MB a lamp petal's Draft distance
field, ~0.4 MB and ~160 ms to compute, was lost once Medium and Final pushed it out of a worker's RAM, and every
edit's Draft took 5 s instead of 0.7). Hits from `DiskCache.MAP_BYTES` (32 MB) are memory-mapped, as `Shared`
arrays from 1 MB are: shared by every process that reads the file, dropped by Windows for free, no commit,
but up to 2x slower to read whole the first time (page faults), so small hits are read. Every array from a
cache or `Shared` is read-only: never write into one. A mapped file cannot be deleted or replaced, so
trimming and `clear()` skip it. Bump `CACHE_VERSION` whenever SDF or noise numerics change. Two
subfolders: `step` (imported STEP meshes), `shared` (arrays for workers, `prepared` ones) and `topology`
(optimization states); `clear()` empties all. What the engine holds (`Evaluator.memory_in_use`) is the sum
of its processes' private working sets (`cache.resident_memory`), not RSS, which counts mapped files and
DLLs in every process again.

**Graph** (`engine/graph/`): `core.py` holds ports, the `@node` registry, the JSON `Graph`
model and the `Evaluator`. `Graph.from_dict` expands groups (recipe `groups`; a node of type
`group:<name>` becomes copies of the group's nodes with ids `<node>__<inner id>`, `$in.<name>`
links are its inputs, Number nodes inside its settings) and resolves face selection names, so
the evaluator only sees plain nodes; `Graph.owners`/`aliases`/`groups` map back for events and
previews. A node with `"bypass": true` passes its first linked input of its first output's type on
(`bypass_input`): `from_dict` relinks what used it (chains followed, `Graph.bypassed`), and a shown
bypassed node shows what it passes on. The evaluator caches each node's outputs by a signature of its inputs
and upstream signatures (so an edit only recomputes downstream nodes), maps nodes over `Many`
lists (one STEP file with many bodies flows through the same graph), runs `parallel=True` nodes in
`workers.StickyPool`, and runs a memory watchdog during each run. `StickyPool` sends item *i* to
worker *i % active*, so a worker keeps the caches for "its" bodies between edits (each worker starts
when first given work: runs limited by free GPU memory left half of them idle at ~0.3 GB each; it imports what
its tasks use and `gc.freeze()`s it first, `workers._freeze_imports`: every collect between items walked ~350k
module objects, ~150 ms; only at start, since an object frozen while alive is never collected as part of a cycle);
cancelling only
skips queued tasks (killing workers would throw the warm caches away). `nodes.py` is the node
library; a new `@node` function appears in the editor automatically. A `Port` can say when it applies
(`when={"shape": [...]}`, a list of such dicts = any of them; the editor's `portApplies` hides it otherwise,
on the card and in QuickEdit) and be `advanced` (under the card's "▾ N more settings" row while it has its
default and no link): keep cards short, e.g. Surface Pattern shows 12 of its 28 inputs for round shapes.
A number input also takes a `unit` ("mm", "°", "×"; or `{"kind": {...}}`, by another input's value, as the
Load's Amount), `zero` (what 0 means: "auto", "no limit", "sharp", "through"; the field shows that word and
emptying it sets 0) and `slider=(low, high)` (a bar under the field for the usual values; typing may go
beyond). The editor's fields are one set, `components/PortInputs.tsx`, used by cards, QuickEdit and the
analysis wizard: yes/no and on/off choices are switches, up to 4 choices of 20 characters in all are
buttons, Shape / Morph To / Layout / Profile are pictures (`choicePictures.tsx`, keyed by input name), a text
input whose default is three numbers (Centre, Size, Vector) is three X / Y / Z fields.
A `Port` can also give a list to choose from (`pick`, `components/PickLists.tsx`, on cards and in QuickEdit):
"body" (an int, Pick Body's Index: every item of the node's first cad input with its STEP name, size and faces
from `/api/bodies`, read again after each run; the hovered one's box is drawn in the 3D view, `store.bodyHint`,
`BodyHint.tsx`; a filter box, arrows and Enter; a list not made yet offers to show its source) or "font" (Text's
Font: `/api/fonts`, `picture.font_list`, every installed font shown in itself). `switch=True` shows a 1 / 0 int
as a switch (Skip duplicates); int inputs named seed get a dice; path fields show the end of the path (the file
name) and a folder button (`/api/reveal`: Explorer with the file selected, or its nearest folder). The lists are
drawn on `document.body` (readable at any zoom), so QuickEdit's outside-click check lets `.pick-list` clicks by.
Every wired cad input on a card (not Pick Body's own list) has a body chip (`PickLists.BodyChip`) after "← source",
so the body is chosen where it is used: with a Pick Body above it (`pickAbove`: the wired node, or up through
nodes with exactly one wired cad input, as Scale or Mirror) the chip shows that body and a choice changes the Pick
Body (every node after it follows); an input that gets a list of more than one body shows "all N bodies", and a
choice puts a Pick Body in front of it (one edit: an existing Pick Body of that list and body, else a new one).
Every chip asks `/api/bodies` after each run: `Session._body_infos` keeps each result's answer by its signature.
Math nodes are `numeric`: with plain numbers in they give a float64 number out (`nodes._number`), so
"spacing = 1.5 x size" can set number and int inputs. A scalar output may feed those when
`Graph.gives_number` (the editor: `graphConvert.outputType`, used to check wires) finds every scalar input
of the Math node, and of Math nodes before it, typed in or a number; otherwise `problems()` says the input
needs a plain number. `problems()` also checks typed values before a run (`core._literal_problem`: a choice that is one of the choices, a number that is a finite number), names inputs by their card labels, and asks a bypassed node only for the input it passes on.
Texture (`implicit.texture`) is Offset Body for textures: pattern stretched from its `Field.range` to
0..1 (`stretch` auto), times Height, times Fade (or 1 - Fade), so a texture is Pattern → Texture instead
of Multiply, Multiply and Offset Body (`tests/test_fields.py` checks it equals that chain; the texture
presets use it). Heavy per-body nodes take
`parallel=True` plus an `estimate` (bytes per call) that limits how many run at once; a node with an
`estimate` that runs in the main process (Merge Meshes: 650 B per input triangle to fuse) makes room
first (`Evaluator._make_room`: stops the idle workers when it does not fit beside them, else a
readable GraphError). Previews drop the cached results of nodes no longer in the recipe
(`Evaluator.forget`; node ids are names recipes share) and the server's views of nodes not shown
(`Session._forget_views`); before, a closed recipe's results stayed for the life of the server.
Memory findings and the remaining fix list: docs/MEMORY_AUDIT.md.

**Server** (`engine/server.py`): the browser owns the graph and POSTs the whole recipe for every
run. `build_run_graph` applies preview quality (Draft = voxel ×4, Medium ×2: a typed voxel is scaled, a
linked one through Mesh from Implicit Body's hidden `coarser`; no decimation and Reduce Mesh's hidden `skip`
except at Final; `mesh.reduce` is one of the `QUALITY_TYPES`, so its view refines on to Final), makes no
views in exports (the editor keeps what it shows; they meshed every shown body again at 512 cells), adds
hidden `mesh.view` nodes for visible implicit bodies and slice jobs for visible plain
fields (also group nodes). Each view (`ViewSpec`) has a content key (`_content_key`: type and inputs
of every node it needs, before the quality changed them, no positions) and `exact` (nothing in it
changes with the quality: no `QUALITY_TYPES` node, not an implicit body, no own colours); a preview
gets `have` (the editor's views: key, level, version) and leaves out the views it shows with the same
key at that quality or finer (`kept`; their field colours are redone only for a changed field), so
refining only recomputes what changed. run_start echoes the editor's `tag` and lists `keep_status`
(cards that keep their state), `phase` events name the steps after the nodes (views, colours,
slices), run_done has `shown` (the coarsest quality on screen) and `sharper`; `/api/queue` reports
the `running` run, so an editor opened during an export shows it (only a run of its own tab). One editor tab
uses the engine at a time: every tab gets every event and views are kept by node id, so an old tab
reconnecting after a restart (start.bat opens a new one) showed its part in the new tab under the same node
name. A tab sends its `store.CLIENT` with every run, optimize and detail (`Session.claim`, `/api/claim`, an
`active` event to all, also on connecting) and in the run's `tag`; the store takes only its own runs' events,
and a tab another one claimed from runs nothing and shows `InactiveBanner` ("Use this tab" claims back and
makes every view anew). A freshly loaded page claims; a reconnecting one does not. Every connection first
gets `hello` with `Session.engine` (pid and start time): a tab that reconnects to another engine (a restart)
numbered runs and views from 1 again and had dropped every new view as older than its own, so it now resets
its run, sets its views' versions to 0 (keys dropped), forgets details, colours and face data, reads the
catalog again and previews anew (`api.engineRestarted`, `store.engineRestarted`). Details (`/api/detail`,
`Session.detail`, job mode "detail"): the part lo..hi of a shown body meshed finer than its view,
from the graph of the run that made the view (`view_sources`) plus a hidden `mesh.detail` node
(`tiles.mesh_tiled(close=False)`: open where it leaves the box, blocks near the surface only, the
voxel grown to `DETAIL_MAX_BLOCKS`, trimmed to the box); a body's view may go down to
`DETAIL_MIN_VOXEL`, a Mesh from Implicit Body only to its own voxel (`detail_floor`; view_ready
carries `voxel` and `floor`). A detail never stops another run (it answers busy) and any preview
stops it; its cached node_done events are not sent, so the cards keep their state. A preview keeps going past a failing node (`Evaluator.run(keep_going=True)`,
`Evaluator.failed`): only what needs it is left out, `run_done` lists those nodes (`left_out`) and the
editor drops their old views and markers (supports picked on the previous STEP file once kept a new part
from showing at all); exports and optimizations still stop at the first error. Stop (`/api/cancel`,
`Session.request_stop`) only sets the evaluator's flag and returns (a `stopping` event: the editor's
`run.stopping`, "Stopping…" until run_done); a run stops at node boundaries, `report_progress` and
`check_cancel()`, so a long step inside one node must call it (FEA solver callbacks, frame LPs and
resizing rounds, topology's result building; frame LPs are stopped from HiGHS's callback, `layout._Model`, or
without scipy's HiGHS bindings run over `layout.APART` columns in a spawned process that Stop terminates). The flag
is cleared by `Session._launch` before the
run's thread starts and when a run ends (`Evaluator.clear_stop`), never as a run begins: a stop in between, from
the next request in line (Optimize right behind a preview a changed setting started), was wiped out there, and that
request waited out the whole run. Progress streams over `/ws` (events of nodes inside a group are sent as
the group node; it reports done once, when its output is). Views go out as soon as their node is done
(`Evaluator.on_result`, `Session._publish_view`; coloured ones at the end, with their colours), packed and announced
by the session's `ViewPublisher` (`Session._views_out`: one thread, in the order handed in; `on_result` / `on_item` only
queue, so the next node starts at once; `_run_job` waits for it after `evaluator.run`, also when stopped or failed,
before the views loop, colours and every run_done: a run's views are all out before it ends, none after the next
run starts; `start()` plans a preview again without the `have` entries its stopped predecessor re-sent meanwhile;
view_ready carries `timing`: node_s, cached, run_s, wait_ms, pack_ms, bytes), and a list's items
while they are made (`Evaluator.on_item`: a node mapped over a list, or `parallel_map(parts=)` as `mesh.view` does;
`StickyPool.map(on_item=)`): `view_part` events, `/api/view/part:{i}:{node}`, dropped when the whole view comes, whose
view_ready lists each item's triangles (`parts`, from `display_arrays`); meshes, slices and surface colours are
fetched as binary from `/api/view/{id}` (`slice:{id}`, `paint:{id}`: a field sampled on a grid and
interpolated at the view's vertices, `engine/paint.py`; CAD views are not coloured). Exports queue
(`Session.queue`; never cancelled by previews, which wait in `pending`; `/api/run` `only` writes just
those Export nodes); `/api/check` runs print
checks on a shown view (`engine/checks.py`: shells and cavities by connected components, wall
thickness by Warp ray casts; `distance`: points to a mesh, unsigned); `/api/autosave` keeps unsaved recipes in
`%LOCALAPPDATA%\DesignEngine\autosave` (one slot per recipe path, "untitled" for a new one). While the
recovery banner offers a slot's changes the editor does not write that slot (`Toolbar.mayAutosave`: the
first edit after opening used to overwrite it), Discard asks first, and New offers the untitled slot;
`/api/presets` stores node clips in `presets/`. Every Open / Save in the editor (`FileBrowser.useBrowser.open`)
is Windows' own dialog: `/api/file_dialog` runs `engine/native_dialog.py` as a process of its own (tkinter's
dialogs are the system's IFileDialog; shell extensions load into that process, not the engine), its hidden owner
topmost, since the engine cannot bring a window to the front; one at a time (`busy`). It starts where
`FileBrowser.startOf` says: the current file's folder, else the last folder used for those extensions, else where
the editor saves them (`recipes\`, else the project folder). When it is `unavailable` the editor shows its own
dialog (`/api/browse`), as it does with localStorage `fileDialog` = "editor".

**Looks** (`frontend/src/look.ts`, `stage.css`): two, read once as the page loads. *Stage* (the default since 2026-12-25;
`STAGE`, `<html data-stage>`, `stage.css` over `styles.css`): the 3D view fills the window, the graph lies in a sheet
over its lower part (`App.SheetTabs`: `--sheet`, dragged at its top edge; `data-sheet` closed / full = Large graph, the
part in a small view, which comes back large while faces are picked or a shape is placed), `Viewport.StageOffset` draws the scene's middle
above the sheet. *Classic* (`styles.css` alone): graph and 3D view side by side, every setting on its card. The graph's
View menu switches (`Toolbar.switchLook`: the page loads again, the open recipe carried over in sessionStorage with its
unsaved changes; not while the recovery banner waits); kept in localStorage `look`, `?look=classic` for one visit. A
rule for Stage only starts with `[data-stage]`; try a change in both looks. In Stage:
- Cards are small (`EngineNode.SmallCard`): name, a line of facts, a named row per connection (`linking.isWirePort`; the
  dot full = connected, a ring = free, amber = needed), what is missing ("Needs faces"), progress, error, and the
  Optimize / Place button. All other settings are in the panel of the one selected card (`Inspector.tsx`: tabs Settings and
  Connections; every input can be fed from a list of the cards that fit, `linking.sourcesFor`; note and warnings folded
  to two lines). A setting or button added to the big card must reach the panel too.
- Pulling a wire (`linking.ts`, `useLink`): cards that cannot take it fade; let go anywhere on a card it connects, or lists the
  places when several fit, also with one node in between (`between`: a CAD body into an implicit input). Else the graph
  says why not.
- `cardLayout.COLUMN` / `cardSize` are the small card's; Tidy (`graphFrames.columns`) puts a card beside the one it feeds
  and breaks a long graph into rows where that draws it bigger. A graph too big to read whole opens at the shown card.
- `StartCard.tsx`: what a recipe without a part offers (a STEP file, a drawn shape in place of the starter's import, a recipe).
- `.editor-pane` has a backdrop-filter, so `position: fixed` inside it is not the window's: menus and lists are portalled
  to `document.body`. The toolbar takes no room of its own (`.tb2`), so banners push it and everything below down.

**Frontend** (`frontend/src`): one zustand store (`store.ts`) holds the graph, groups, face
selections, visibility, run status, views, slices, paints, variants, the export queue and undo
history (snapshots include groups and selections; undo/redo keep only what is drawn for nodes still
shown, `shownOnly`; `remember` makes one step of changes to one input within 0.8 s, and of a whole value drag, `valueDragStarted`); `graphConvert.ts` converts recipe JSON ↔ React
Flow (and a group ↔ its edit view with `groupIn`/`groupOut` nodes). Group specs are built in the
browser (`groupSpec`). While a group is open, `nodes`/`edges` are its inner graph and the recipe's
own are in `editing.outer`; `recipe()` composes both. Edits bump `graphVersion`, which triggers a
debounced (450 ms) preview run. Refine (`store.refine`; it and the quality are kept in localStorage):
a change previews at Draft, and when a preview is done and `graphVersion` is still its `tag.version`,
the store sets `run.next` and `App.useRefine` runs it, up to the chosen quality, after a pause: after a
preview done within `QUICK_RUN` (2.5 s) once the graph has been quiet for `REFINE_DELAY` (800 ms) counted from the
last change (at least `SHORT_PAUSE`, 150 ms), after a slower one `REFINE_DELAY`; never while `store.valueDrag`
(`startValueDrag`: scrubbed labels, PortInputs sliders, the Settings and slice sliders, from press to release).
View timing (the 3D view's View ▸ View timing, or localStorage `viewTiming` = "1"; `viewTiming.tsx`): a line per
received view in the top-left overlay, always pushed to `window.__viewTiming` (last 200): the engine's timing,
download_ms, bytes, parse_ms, normals_ms, frame_ms (geometry made -> first `onAfterRender`), total_ms, skipped.
Then, while the camera rests and nothing runs, `Viewport.DetailProbe` finds each body's part on screen
(front-facing sampled triangles inside the frustum, `onScreen`) and the voxel that spans
`PX_PER_VOXEL` pixels there, and asks for a detail when that is `DETAIL_GAIN` finer than the view;
`store.details` are drawn instead of their view inside their box, both cut per pixel in the shader
(`useBoxCut`), so they meet exactly; kept while the view's key is the same and they are finer. A list's items
from a run still going on (`store.pieces`: `api.fetchPiece`, handed over every `PIECE_BATCH` ms) are drawn instead
of those items in the view shown (`base`; `hideItems` collapses their triangles in the geometry's own copy of the
index, by the view's `parts`) until the whole view comes (`setView` drops them); not over coloured views.
The toolbar's `RunStatus` shows the run kind and level, the running node (progress `step`, the hidden
view mesher, a group's inner node), the `phase`, view downloads (`loadingViews`), a change waiting
for an uninterruptible step to stop (`requested`) and, with Auto off, changes not shown yet. The
toolbar fits the window like the library's tabs (`useToolbarFit`, `data-fit` 0-4: brand and memory
figures, action button words, quality words, then the status on a row of its own) so the status
always keeps `STATUS_ROOM`; content changes refit it through a MutationObserver, not ResizeObserver. The node library (`NodeLibrary.tsx`) is a ribbon over the graph: All,
then the categories in build order (`ORDER`), groups and presets; each opens a panel of tiles (first
sentence of the doc, input → output type chips without plain settings); a click adds at the canvas
centre, a drag (`NODE_DRAG_TYPE`) where it is dropped (`NodeEditor` onDrop, `addFromLibrary`); "/"
focuses its search; tabs drop counts, then names, as the pane narrows (`data-fit`). The viewport is three.js / react-three-fiber with Z up, drawn on demand (`frameloop="demand"`: an idle view draws nothing, it drew 120 times a second; code that changes a uniform, a geometry's index or the camera outside React's props must call `invalidate()`, as `viewCut.useBoxCutUniforms`, `useHideRanges`, CameraFit and CameraTurn do) (section
plane via `clippingPlanes`, variants drawn to the left of the result, check panel). Ball, Bar, Box and Pipe
nodes (`fields.ball/bar/box`, `pipe.pipe`, exact distances) are drawn by the viewport itself (`Guides.tsx`; the server
runs them but adds no view, `server.DRAWN_BY_VIEWPORT`), translucent and faintly through the bodies:
Place (`store.placing`) puts a point in the middle of the wall under a click on a shown body (meshes
marked `userData.placeable`), the selected one's yellow handles drag in the view's plane.
CAD bodies (views of kind `cad`, unpainted; `components/CadBody.tsx`, also inside `PickableView`) are drawn as a CAD
program does: `useLook` loads the view's face data (`api.loadFaces`, for every shown CAD view) and `cadLook.requestLook`
has `cadLook.worker.ts` (a Web Worker, typed arrays, once per view and face data, cached in a WeakMap by view; 853k
triangles of the lamp's petals 0.36 s) split the vertices where the CAD face changes (smooth, angle-weighted normals
within a face, shared across tangent borders) and find the lines: sharp face borders, open edges, and tangent borders (two
faces whose triangle pairs along the border mostly bend under 30°, as `facemask.tangent_groups`; two flat faces only when
coplanar). Without face data (a decimated view, a piece or detail, an error) the edges are where the surface bends over
35°; views over `LOOK_MAX_TRIANGLES` (3M) are drawn plainly. Triangles keep their order (the geometry's
`userData.source` is its whole index: `hideRanges`, `faceSubset`), so picking and menus work unchanged. Lines are
`LineSegments` with a patched `LineBasicMaterial`: pulled `EDGE_PULL` of their distance towards the camera (no z-fighting,
over face highlights), clipped by the section plane, box-cut (`viewCut.ts`: `useBoxCut`, `hideRanges`, `CAP_COLOR`), and on
opaque bodies hidden where both triangles beside a line face away (else a section showed them on the cut face). Options
(`useCadLook`, localStorage `cadLook`): the toolbar's Edges (also E and the View menu) ▾ `CadLookPanel`: Shaded,
See-through, Lines (hidden lines removed), Wire; tangent edges shown / dimmed / hidden; colour by faces or bodies
(`tintColors`); colour swatches. Shaded bodies get a `RoomEnvironment` reflection (`useCadEnvironment`, CAD only).
Right-click menus in the 3D view (plan and status in docs/VIEWPORT_MENU_PLAN.md): a DOM `contextmenu`
on the canvas (only when the right button moved ≤ 5 px, since right-drag pans) raycasts the meshes
tagged `userData.menu = {view}` itself (`MenuProbe`; not R3F events, so a left-drag never raycasts
big bodies). Their search trees are built in a Web Worker as soon as a body is drawn (`bvhBuild.ts`,
`bvh.worker.ts`: ViewObject and CadBody, once its look is there, call `scheduleBoundsTree` with the whole index, so
items hidden by `hideRanges` are found once shown; copies in, `MeshBVH.serialize` roots and the indirect buffer
back, `deserialize(setIndex: false)`; one at a time, newest first, at idle; dropped and the worker terminated when
the body goes; the worker let go after 5 s idle; three-mesh-bvh's own `GenerateMeshBVHWorker` cannot be used: it
transfers the geometry's buffers, which are views into the one download buffer). `ensureBoundsTree` (always
`indirect: true`: the default build reorders triangles and breaks CAD face numbers) builds on the main thread when
the tree is not there yet, as PickableView always does. Hits are skipped where
the section plane cuts away. `viewActions.ts` builds the entries (`faceMenu`, `bodyMenu`,
`pickingMenu`, `markerMenu`) from the store alone; every action is one `store.applyEdit(GraphEdit)`:
one undo step, nodes placed next to their anchor without overlapping (`cardLayout.spotBeside`), changed nodes
flash in the graph (`flash`), a toast lists the changes with Undo (`toast`, `ViewportMenu.tsx`).
Face data per CAD view is cached in `store.faceData` (`api.loadFaces`, by view version) for picking
and menus; `api.loadFaceInfo` (`/api/faceinfo`, `facemask.face_info`) gives a face's surface type
and size. New supports and loads link to the source the body's face nodes already use (a Pick Body
of that body before Import STEP; a new Pick Body in the same edit when other bodies of the list have
one) and are appended to its supports-and-loads chain (`add_to` from the tail, the tail's consumers
relinked to the new node); deleting one from its marker splices the chain back. Support and load
arrows carry invisible hit balls (`userData.menu.marker`; markers list the CAD face and body of
each point, `faces` / `bodies`). After adding a load, `store.quickEdit` opens `QuickEdit.tsx` at the
cursor (inputs per node type in `QUICK_INPUTS`; Shift on the menu item skips it). On an implicit
body or mesh the face menu acts on the CAD face under the click: `/api/face_at` walks the last run's
graph (`Session.view_sources`, `cad_sources`) up to the first `cad` outputs and finds the nearest
face (`facemask.nearest_face`, bodies ranked by box distance, trees in an LRU of ~2M triangles).
The menu's face is highlighted while it is open: on a CAD view from `faceData`, on other views by
`/api/face_region` (`facemask.face_region`: the shown triangles, and a detail's, that lie straightest
off that face, `_straightest`, so an offset's rounded edges split down the middle).
Slices (`userData.menu.slice`) and frame bars (`userData.menu.bar`, instance = bar piece) have their
own menus. A still left-click (≤ 4 px, no modifier, not picking or placing; objects with their own
R3F click handlers, like the load arrow's handles and guide shapes, keep their clicks) selects,
flashes and pans to the node that made what is under the cursor: a marker's, slice's or bar's node,
and for a body `/api/node_at` (`engine/creator.py`: walks up from what the view shows, following
`implicit` inputs whose surface also passes through the point, within max(`tol`, 1.5 × the node's
own value there); where none does, that node made the surface: an Offset Body's bump, a Hole
Pattern's hole wall, the CAD node for a plain face). `tol` is a quarter of the clicked triangle's
longest edge: the whole edge (a Draft edge is as long as a 1 mm bump is high) sent every stud click
to the CAD node. The axis gizmo's corner (`GIZMO_MARGIN`, its own scene) never selects. A double-click
opens `QuickEdit` for that node (any node: `QUICK_INPUTS`, else all plain inputs; several nodes' inputs
with `fields`; a linked input links to its source node). Changes to a shown body (*Texture ▸* on a face:
Noise / Wave → Texture with a Face Mask as Fade, or a Surface Pattern style (`SHAPE_TEXTURES`, the
presets' settings) → Texture, in one edit; in *Texture ▸* too, *Woven and tiled ▸*: a Relief Pattern (`RELIEFS`, the presets' settings, smaller on a small face), which the shown body runs through; *Grown and random ▸*: the same with `GROWN`;
*Holes ▸*: a Hole Pattern or Two-sided Grille (`HOLES`, the vent presets' settings)
into Boolean Subtract, or Union for raised shapes; *Text or picture ▸*: Text / Picture → Texture, a picture
asking for its file first; all three through `faceMenu.changeItem` and a `BuildChange`; *Modify ▸*: Offset,
Shell, Smoothen, lattice fill, cut / add a Ball, Box or Bar at the click) go in through `viewActions.bodySlot` / `modifyEdit`:
after an implicit view's output (its users relinked, the result shown instead), before a Mesh from
Implicit Body, or after a new Implicit Body from CAD Body of a CAD view. Ctrl+click chooses faces
(`store.faceSel`, highlighted; `/api/similar_faces` → `facemask.similar_faces` for *Similar faces*); a
right-click on a chosen face acts on all of them (`FaceHit.targets`). *Again: …* repeats the last face
action on another face; typing in any `ViewportMenu` searches all its items. Measure (M,
`/api/thickness`: a Warp ray straight in; `/api/section`, `checks.member_section`: the member's cross-section, the
smallest closed cut through the point halfway in, cut loops linked by mesh edge, `SectionMarks`), standard views (Space, 1-7; `store.camera` → `CameraTurn`, Z
stays up), *Section here*, the section plane's drag ball (`SectionGizmo`), Sliders for Number nodes and
group settings (`SettingsPanel.tsx`), variant menus (`store.restoreVariant`). Plan and status:
docs/VIEWPORT_MENU_PLAN.md (M4). Node editor: right-click a node (`nodeMenu`: bypass B, collapse H,
rename, duplicate, reset, select up/downstream, tidy, group, delete and reconnect = `store.deleteNodes`)
or a wire (insert a node; also double-click), Ctrl+F finds, Tidy lays out (`tidyPositions`); `bypass` and
`collapsed` are recipe node keys (`graphConvert`). The graph's View menu (`wires.ts` options, kept in localStorage):
zoomed out below `FAR_ZOOM`, simple cards (NodeEditor sets `data-far` and `--zoom` on `.editor` from React Flow's
store subscription, so zooming re-renders nothing; CSS covers each card with its `FarFace`, name sized by `--zoom` and
cq units, the card keeping its size so nothing moves; only `.wired` rows keep their dots; frame labels grow above
their box). Wires: the selected nodes' wires stand out and the rest fade (lightly while only hovering, after
`HOVER_WAIT`); with View ▸ Shared outputs / Long wires as labels (both off by default, so every wire is drawn), wires of an output with `SHARED_WIRES` or more and those longer than `LONG_WIRE` are drawn only
while an end is selected or hovered (dashed), else as labels on the inputs they feed (`wireLabels`, memoized on
the nodes and edges arrays; a click goes to the source). While a wire or its label is hovered, each end
less than 60% in view is shown as a copy of its card (`WirePeek.tsx`: the card's DOM cloned, React Flow's
handle ids stripped, the wired port ringed, `pointer-events: none` so the wire keeps the hover) at the
graph's side towards it, portalled to `document.body` (under `.editor[data-far]` it would get the far face). React Flow draws `drawnEdges` (copies: the store's edges stay as
they are). A wire's input end moves: edges are `reconnectable: 'target'` (`makeEdge`); pressing a wired input's dot
starts React Flow's reconnect from the wire's end anchor (`wires.pickUpWire`: a mousedown dispatched on
`.react-flow__edgeupdater-target`, the dot's own pointerdown stopped; a labelled wire is drawn first), so it can
be picked up from the dot or the wire's end. `NodeEditor.onReconnect` moves it (`store.reconnectEdge`, one undo
step); `onReconnectEnd` (React Flow's `toHandle` is the nearest port, valid or not): an output there feeds the
input instead, empty canvas removes the wire, anything else (a card, an unfitting input, outside the graph) keeps it (the dot's mousedown is stopped as well: React Flow started a new wire from it, whose drop opened the palette). A wire dropped on a port that cannot take it says why in the log (`NodeEditor.refusal`: the types, or a loop). Frames in the graph (`graphFrames.ts`, `GraphFrameNode.tsx`; recipe key `frames`, store `graphFrames`,
in undo snapshots; not the bar frames of Frame Optimization, store `frames`): labelled boxes made round the
selection (F, node menu, selection bar). Membership is by position (a node's or smaller frame's middle inside), so
there are no member lists to keep up to date except a folded frame's `folded` (what it hid when folded; `hiddenBy`
maps hidden ids to the outermost folded bar, `foldedEdges` ends their wires on it). They are React Flow nodes only
in `NodeEditor` (ids `frame:N`, zIndex below the wires, `measured` given: without it React Flow drops their handle
bounds), never in `s.nodes`; `onFlowNodesChange` sends their changes to `store.frameChanges`, which moves what is
in a dragged frame along (except what is selected: React Flow moves that). Only the title bar and resize border take
the pointer. Tidy with nothing selected lays out frames as blocks (`tidyFrames`, each frame's contents first, fitted);
a frame's menu tidies its own. A folded frame takes no Delete key (React Flow would delete the wires on its bar).
Not drawn while a group is open. Cards never lie on each other (`cardLayout.ts`): new ones go to a free spot by their
expected size (`cardSize`; `spotNear` library, `spotBeside` edits and Insert node, `dropFor` paste and presets), and when
React Flow measures a card taller than before the store's `settle` moves what was clear below it down (`Push`: back up
when it shrinks, as long as nobody moved it; frames grow with their cards); a loaded recipe that overlaps is `spread`
first; neither is an undo step or marks the recipe changed, and a card dragged onto another stays. Place cards through
these, never at a fixed offset. The minimap is drawn only while a card is out of view (`MapWhenNeeded`), the
selection bar from two cards. Names typed for nodes, groups and ports go through `store.asName` (accents off, other
characters `_`). In the 3D view everything over the canvas is in one layout, `.viewport-hud` (picking banner, legend
beside the buttons, tool panels in a scrolling column, toast at the bottom; container queries for a narrow view): put
a new panel in it, not at an absolute position. The recovery and other-tab banners are rows between toolbar and
`.main`. Bodies that share faces (one made from the other through the graph, or the same box) are pushed apart in
depth, `stackedBodies` → polygonOffset (picked body in front, then coloured, then what is made from the other), else they were
striped; the wizards hide the part their result came from (`viewActions.hideCovers`). Analysis wizard (`AnalysisWizard.tsx`, the 3D view's
Analyse button or a body's *Analyse ▸ Wizard ▸*): a tool panel for a goal (`GOALS`: Topology
Optimization or Frame Optimization, run with Optimize; Static Analysis, run by showing it) with steps
Part (a CAD output; a body of a list gets a Pick Body), Held, Loads, Settings (the goal's few inputs),
Optimize / Analyse (progress, Stop, the node's note and warnings, Colour by). Its first step adds Fixed
Faces, Material and the goal's node in one edit (one Undo); the steps pick faces into those real nodes
with the normal picking (`store.picking`, its banner hidden while the wizard says what to pick), loads
are a chain after the supports; its state (`useWizard`) is in memory only and resets on another recipe
or when its nodes are gone. Static Analysis's card note has its safety factor, deflection, stress and mass
(`nodes_fea.judge`, shared with the optimizers' checks). Texture wizard (`TextureWizard.tsx`, the 3D view's
Texture button or a face's *Texture ▸ Wizard…*, which starts on those faces at the Texture step): Faces (a
Face Mask whose faces are a new saved selection `texture_faces_N`, so a Surface Pattern shares them and
picking updates both), Texture (the face menu's kinds, `viewActions.TEXTURES` / `SHAPE_TEXTURES`; the first
Next adds pattern → Texture into the shown body as *Texture ▸* does, `bodySlot` / `modifyEdit`, or after a new
Implicit Body when only the CAD body is shown; another kind replaces the pattern node), Masks (the mask's
edge fade and Apply to; Multiply nodes into the Texture's Fade: a Face Mask "all other faces" to leave faces
out, a Smooth Step of a Coordinate to fade along an axis), More (Smoothen / Shell after the texture, another
texture on top of the result, Mesh and export). It keeps only the mask, the Texture and which kind each
pattern node it made is; the pattern, the Fade chain and the steps after are read from the graph
(`patternOf`, `factorsOf`, `afterOf`), so Undo and edits in the graph keep it right. After picking, the CAD
body goes out of sight again while the textured one is shown (`settle`). Lattice wizard (`LatticeWizard.tsx`, the
Lattice button or a body's *Modify ▸ Fill with lattice ▸ Wizard…*): Part, Lattice (`LATTICES`: TPMS, struts,
Voronoi with the CAD body as its domain; always Units density, so Thickness is the solid share; Fill Body with
Lattice with a 1 mm skin; the section plane is turned on, `store.requestViewTool`; `Amount` gives the volume of
the shown view, `meshVolume`, against the part's before), Solid, Grading, Check (the print check panel, the same
request). Density changes are a chain into the lattice's Thickness: per change a Max (A: what came before, the
first holds the base share) of a Remap 0..1 → 0..To High of a factor: a Face Mask with Reach volume (To High 2:
solid for the first half of its Fade), a Smooth Step of a Coordinate, or of a Static Analysis' safety factor
(densest under 2; not its stress, whose range has the support peak); open faces are a Face Mask "all other
faces" times the skin in the Fill's Skin. All read back from the graph (`modsOf`, `openOf`). The wizards share
`wizardParts.tsx` (finding the part and the body a change goes into, `Setting` rows) and `wizards.ts` (opening
one closes the others). The toast of an edit that also shows a node keeps its Undo
(`applyEdit` re-stamps its version after `toggleVisible`).

**Recipes** (`recipes/*.json`): `{"version": 1, "nodes": {id: {"type", "inputs", "pos",
"visible"}}}`; an input is a literal or `{"link": "node.port"}`. Unknown keys are preserved, so
UI data lives in the same file. `lamp_noise.json` is the user's current main design.

## Rules that are easy to get wrong

- Edit files only with the Edit/Write tools or Python with `encoding="utf-8"`. PowerShell 5.1
  `Get-Content`/`Set-Content` round trips garble UTF-8 (`●` became `â—` and broke the UI).
- Worker processes re-import `__main__` (spawn): every entry script needs an
  `if __name__ == "__main__":` guard.
- Check an exported STL by reloading the file. In-memory checks miss problems caused by float32
  storage and vertex merging (`engine/meshing.py` handles both; keep `process=False` there).
- libigl's `FAST_WINDING_NUMBER` signed distance returns approximate distances (~0.02 mm off);
  use `WINDING_NUMBER` as the test reference.
- Raise `frame.geometry.GEOMETRY` with every change to the frame kernel, `_curves`, `skin_body` or
  `_cylinder_distance` (and `FRAME_VERSION` with every change to the layout): field values and Static
  Analysis's displacements are kept on the SSD by key, and a change that kept the key loaded another shape's
  displacements (11000 MPa in a boss; the editor showed safety factor 0.047 for a frame at 1.16).
- A `cKDTree` of points sampled on flat faces, queried with `distance_upper_bound`: build it with
  `compact_nodes=False` (`topology._face_tree`). The default's flat boxes made one query 25 s instead
  of 1.5 s (same distances).
- A step inside a node that can run for more than a few seconds must call `check_cancel()` (or take
  a `cancel` callable) between its parts: Stop only takes effect there.
- Measure memory with a kill switch (psutil, whole process tree) before claiming a memory fix;
  an uncapped run once crashed the user's PC. The machine has 32 GB, other programs use ~15-21 GB.
  Since 2026-10-24 the page file is on the NVMe SSD: running out of RAM no longer froze the PC in a
  13-minute thrashing test, but a program that does not fit crawls (31.5 GB read back in 4-9 min;
  FINDINGS, "The PC freeze"). Since 2026-10-31 the guards watch commit, not free RAM: other programs
  commit ~53 GB of the 77.8 GB, and out of commit allocations fail in any program (SolidWorks too).
  Every process that loads numpy and scipy commits ~23 MB per BLAS thread for each (1.5 GB at 32
  threads, never touched): worker processes start with `OPENBLAS_NUM_THREADS` = their share of the
  cores (`StickyPool._start`); a new kind of child process should too.
- Before running tests or anything heavy, check that the user's own editor (port 8765) is not
  busy. A full test run (then including GPU tests) on top of an export froze the PC
  (2026-10-12); GPU tests now need `--gpu`. The engine's thresholds: commit room `cache.COMMIT_TIGHT` /
  `COMMIT_STOP` / `COMMIT_LAST_RESORT` 6 / 3 / 1.5 GB (free caches and stop idle workers / stop the run /
  end the process 30 s after a stop); free RAM `core.FREE_TIGHT` 1.5 GB only frees caches, and a run stops
  when it stays under `FREE_STOP` 0.25 GB for `STARVED_SECONDS` (30). An idle editor releases workers and
  cached meshes when the PC runs low on either (`Session.watch_idle_memory`).
- Tests redirect the SSD cache to a temp folder and pin the CPU path (`tests/conftest.py`).
- Block meshing depends on fields being pure functions of position: a coarse sampling grid must
  come from `grid.coarser(factor)` with a factor dividing `tiles.ALIGN` (12), and a field that
  reads neighbouring samples must declare its reach (like `smoothen`'s `blur`) so `fields.halo`
  counts it. `tests/test_tiles.py` checks block values against the whole grid bit for bit.
- A CPU stage (`stages.cpu_stage`) must be a module-level function in a lean module (meshing, dualcontour,
  blockmesh, or one importing neither the graph nor fields/sdf/cad_import), take numpy arrays and plain data only
  (no CuPy, no Field), report through `stages.report` and take `check=None` (Stop skips queued stages, it cannot
  stop a running one). Keep `engine/__init__.py` free of imports: importing the node library cost every CPU worker
  0.2 GB.
- Memory per worker scales with the CAD meshes a field reads (each worker builds its own
  search tree; a big mesh's arrays and normals are mapped, one copy for all): `tiles.worker_memory`
  counts them so big parts get fewer workers. Wrap big arrays a field captures in `shared.Shared`
  instead of putting them in task payloads, work that every process would derive from them the same
  way in `shared.prepared`, and don't queue all payloads at once (the pool feeds 2 per worker;
  terminate drains the queues).
- Never combine a single big body (the lamp center) with a per-body list in implicit nodes:
  every list item then meshes the big body's whole box (hours). Mesh them separately and join
  them with `Merge Meshes`. Bodies only fuse where they overlap; touching is not enough.
- Any GPU change must keep `tests/test_gpu.py` green: it compares GPU results with the CPU on a
  part with cracks and a hole (the cases that broke earlier GPU versions).
- Warp kernels run on Warp's own CUDA stream: synchronize between CuPy and Warp work
  (see `sdf_gpu._launch`).
- No single GPU kernel may run for seconds: Windows then resets the display driver (TDR), and every process's CUDA
  context with it. cupyx's labelled measurements grow with labels x samples (`ndimage.maximum`: 95 ms for 4M
  samples and 4k labels); use one scatter pass (`topology._label_max`, `cupyx.scatter_max`). Time a new CuPy or
  Warp step on a grid an eighth of the real size first.
- Two threads loading one Warp module on the GPU at once fail with CUDA error 700, which spoils the process's CUDA
  context for good (every later allocation fails). The server answers requests in threads: Measure's wall and section
  requests did this, so `checks._cast` runs one ray cast at a time (`_CAST_LOCK`). New Warp code reached from request
  threads needs the same.
- A "children" level has 8, 4 or 2 children per element (`gpu.rows`'s `kids`): a sheet or bar is not halved along every
  axis. Test GPU kernels on such grids too, not only on bulky ones.
- On slender parts and sheets a float32 multigrid gives up beside soft elements: `Optimizer._solve` hands over to float64
  for the rest of the run (`wide` in the state) and takes float64 within `SOLVE_NEAR` x the tolerance; `solve_cases` retries.
- FEA on the GPU: keep the conjugate gradients and the fine-level product in float64 (only the
  multigrid in float32), and check a change against the CPU (`tests/test_gpu.py --gpu`): a
  float32 solver can report convergence and still be 15% off. Scalars in the multigrid must be
  Python floats: a NumPy float64 scalar (lmax was one) silently made the float32 multigrid float64
  (NumPy 2, CuPy 14), 2.5x slower on the GPU; `tests/test_fea.py` checks the preconditioner's type. Fully fixed faces make artificial
  stress peaks that grow with finer detail; don't read them as the part's strength.
- Write TypeScript with the Edit/Write tools, not Python string patches: escapes (`\n`, `\\`)
  were silently changed twice.
- Profile with the user's editor stopped, or say that it ran: an idle editor held 10.6 GB of RAM
  and ~6 GB of the 12 GB GPU (worker CUDA contexts, cached search structures), and with 2.6 GB of
  GPU memory left Windows moved allocations to shared memory: GPU timings came out ~10x slow.
  Ask before stopping it; check `/api/memory` (gpu_free) first.
- Testing the editor: use the "design-engine-test" launch config (port 8766), never restart the
  user's editor on 8765 (it may hold unsaved changes). The test editor shares the autosave folder
  and `presets/`: delete what a test created. Autosaves are keyed by recipe path, so editing a
  recipe in the test editor overwrites the user's autosave of it: copy that file first and put it
  back after (never click Discard on the restore banner). The test tab reopens its own
  `lastRecipe` at start-up (once the user's hex_studs, whose autosave was then lost): back up the
  whole autosave folder before starting it, and open a test recipe by typing its full path in
  Open… and pressing Enter (the test tab has localStorage `fileDialog` = "editor", so Open… shows the
  editor's own dialog: without it Windows' dialog opens on the user's desktop, where only a script finding
  the "#32770" window by its title can answer it; native confirm dialogs are auto-cancelled in the browser pane: with
  unsaved changes Open… does nothing until `window.confirm = () => true` in the test tab; the path
  field is pre-filled with the last folder, so select all before typing). Copying the backup back
  changes the autosaves' file dates: restore those too.
