# UI audit (2026-10-26)

The question: does the editor work as expected, and what can be simpler? Two concrete pains: a
surface texture took Surface Pattern → Multiply (height) → Multiply (Face Mask) → Offset Body, and
topology optimization took ~10 clicks in three different menus with no prompt for Keep %, material or
detail.

Tried in the test editor (port 8766) as a user would: opening recipes, right-click menus on faces and
bodies, Fix this face / Add load / Analyse ▸ Topology optimization / Optimize, Texture ▸ on a face,
picking faces by clicking, the quick-edit box, undo, a recipe with two bodies.

## Built

- **Texture node** (`implicit.texture`, Implicit): Body, Pattern, Height (mm), Fade (0..1), Invert fade,
  and Pattern range under "more". A pattern's own range is stretched to 0..1 (Noise -1..1 → 0..Height),
  so Remap is not needed either. A texture is now *Pattern → Texture*; with a fade, *Pattern → Texture ←
  Face Mask*. The 15 texture presets use it (2 nodes instead of 4; Labyrinth 6 instead of 10), and so
  does the 3D view's *Texture ▸* menu (3 nodes instead of 5 for noise). Old recipes are unchanged:
  Multiply and Offset Body still work. The user's `kakformsgrej.json` would go from 8 nodes to 5:
  surface_1 → Texture (Fade ← face_mask_1, Invert fade yes, no Remap), surface_2 → Texture (Height 0.5).
- ***Texture ▸ Shapes*** in the face menu: round studs, hex studs, dimples, tiles, bricks, knurl,
  Voronoi web, scattered dots, low-poly facets (the presets' settings), each one click.
- **Shorter cards.** `Port.when` hides inputs that do not apply (Sides only for polygons and stars,
  Length for long shapes, Web for Voronoi / Delaunay, Morph only with a Morph To, a Load's Vector only for
  a custom direction, Face Mask's Position and Band only for surface reach, Start coarse only at fine
  detail); `Port.advanced` puts rarely changed inputs under "▾ N more settings" (shown anyway once changed
  or linked). Surface Pattern with round shapes: 12 of 28 inputs (497 px instead of ~970); Topology
  Optimization 12 + 8 under "more"; Frame Optimization with round bars 12 of 24 (Height / width and Wall
  only for the profiles that have them, Fillet and its continuity only for fillet and ball joints, also in
  Join Frames); TPMS Thickness only in sheet mode and Offset only in the solid ones; the lattices' Units
  and the foam's Seed under "more". Static Analysis has 5 inputs that always apply: nothing to hide, but its
  card now shows safety factor, deflection, stress and mass (they were only in the log) and warns below a
  safety factor of 1. The quick-edit box follows the same rules.
- **Analysis wizard** (the 3D view's *Analyse* button, or right-click a body ▸ *Analyse ▸ Wizard ▸*):
  Find (topology optimization, frame optimization or static analysis) and Part → Held (click faces) →
  Loads (click faces, kind, amount, direction, + Load) → Settings (material plus the goal's few: Keep % and
  min thickness; profile, min size, safety factor, joints and curving; detail) → Optimize or Analyse
  (progress, Stop, the result's note and warnings, Colour by, Mesh and export…). It makes the normal nodes
  (one Undo takes them away), so everything stays editable in the graph. Checked on the bolted wall
  bracket: topology 117 iterations, safety factor 2.02, 0.38 mm.

## Clearer settings (2026-10-27)

The question: can the settings be more intuitive? Going through all 232 settings of the node library:
no number showed its unit (it was only in the hover text), two dozen inputs used 0 for "automatic", "no limit",
"sharp" or "through" without saying so, on/off was a yes/no list, points were typed as "0, 0, 0", and
choices like a hole's shape were a list of words. Now, on cards, in the quick-edit box and in the wizard
alike (`components/PortInputs.tsx`):

- **Units in the field**: 4 mm, 15 °, 100 N (MPa for a pressure, N·m for a torque: the Amount's unit
  follows Kind), 30 %, 1.24 g/cm³, × for factors; a lattice's thickness says mm or solid (density units).
- **What 0 means**, shown in place of 0: Min thickness *auto*, Max thickness *no limit*, Depth *through*,
  Corner radius *sharp*, Mesh Tolerance *off*... Empty the field to go back to it.
- **Sliders** under 0..1 values and percentages (Randomness, Morph, Fade, Roughness, Curving, Keep,
  Poisson's ratio, Keep triangles): drag them, or type beyond them.
- **Switches** for yes/no and on/off (Invert, Fuse, Start coarse, Move joints...).
- **Buttons side by side** for a few short choices: x / y / z, sharp / round / chamfer, draft / medium /
  fine, fillet / plain / ball, inside / center / outside.
- **Pictures** for a pattern's Shape and Morph To (14 shapes), Layout (grid, staggered, rings, spiral) and a
  frame's bar Profile (8 cross-sections).
- **X / Y / Z fields** for Centre, Size, Start, End, a Load's Vector and Offset.
- Clearer names: Smooth Step's Edge0 / Edge1 are *0 at* / *1 at*; Voxel size, Keep triangles, Warp size,
  Max angle (rad); a Boolean's Radius only shows for round and chamfer edges.

## Easier and faster: the first three (2026-10-27)

The question: what else would make the editor easier or faster to use? Done first:

- **Move, Rotate, Mirror and Pattern Bodies** (Transform, next to Scale Bodies): on CAD bodies, before they
  become implicit bodies. Faces keep their numbers, so Face Masks, patterns, supports and loads picked on the
  original apply to the moved body and to every copy. Rotate turns about the bodies' middle (a list as one),
  the origin or a point; Mirror about YZ / XZ / XY at a position, or a flat face (Keep original: yes gives
  both); Pattern in a row, rows (more settings), or round an axis (360° = evenly all round). In the 3D view:
  right-click a CAD body ▸ *Transform ▸ Move… / Rotate… / Mirror… / Pattern…* (the node goes in after the
  body, what used the body uses the result, the quick-edit box opens), or a flat face ▸ *Mirror about this
  face* (half a part made whole).
- **Math gives numbers**: Add, Multiply, Remap... with only numbers in give a number out, which can set any
  number input: Number → Multiply (x 1.5) → Spacing. A wire from Math that depends on a field into a number
  input is refused on the card, and a field reaching one later (a Noise wired into the Math) is named.
- **An engine restart no longer leaves the open tab deaf**: the tab used to drop every new result (the new
  engine numbered them from 1 again) until it was reloaded; it now sees the restart, makes everything again
  and reads the node library again.
- **The recovery banner keeps what it offers**: the first edit after opening a recipe overwrote the kept
  changes 2 s later, while the banner still offered them. Now nothing is written over them until Restore or
  Discard (the banner says so once you edit); Discard asks first; New offers a new recipe that was never
  saved.

## Speed fixes (2026-10-27)

- **A voxel size from a Number or Math is coarsened in Draft and Medium** like a typed one (Mesh from
  Implicit Body's hidden `coarser`): before, such a Draft meshed at the export's full detail. On the test
  part, Number 0.15 x 2: Draft at 1.2 mm, Medium 0.6 mm, Final 0.3 mm.
- **Reduce Mesh waits for Final**: Draft and Medium show the mesh unreduced (it looks the same); Refine then
  reduces it at Final (test part: 46k → 13k triangles, 0.2 s).
- **Exports make no views**: they meshed every shown implicit body again at 512 cells after writing the
  files. The 3D view keeps what it showed.
- **The preview voxel is on the legend**: "Draft · voxel 1.2 mm · 12k tris", and its hover text says what
  that hides (walls, bumps and gaps under ~2 voxels look thinner or vanish; Final or zooming in shows them).
  A Reduce Mesh's Final view shows no voxel (its triangles are no longer the grid's).

## Fixed on the way

- An edit that also shows a node (every Texture, Modify, the wizard's Pick Body) lost the Undo button on
  its toast at once: showing bumped the graph version. `applyEdit` now re-stamps the toast.
- *Again: …* in the face menu survived opening another recipe.
- The wizard kept the previous recipe's part after Open and waited forever for its faces (found while
  testing it).

## Found, not fixed

1. The log keeps the previous recipe's last message after Open/New (NODE_AUDIT P3 "Layout", still so).
2. ~~On a narrow graph pane the minimap covers a third of the graph and the log box sits on the zoom
   buttons; the pick banner turns into a tall narrow column when the 3D view is narrow~~: fixed 2026-12-25 (below).
3. Shape textures are not scaled to the face like noise is: on a narrow face a preset's Edge margin and
   Spacing leave 0 shapes (the card says so). The menu's hex studs now use a 1 mm margin.
4. `recipes/kakformsgrej.json` and `recipes/testlamp2.json` have a Mesh node without a body, so
   `tests/test_graph.py::test_recipes_are_valid` fails.
5. The wizard's progress lives in memory: after a reload it starts at Part (its nodes stay in the graph).
   Frame Optimization takes one load case only, so the wizard's loads all act together.
6. ~~NODE_AUDIT P1 4 and 5~~: fixed 2026-10-27 (above).

## Next simplifications worth doing

- Load cases (+ Case) and Keep / Avoid regions in the wizard; checking a topology or frame result with
  the static analysis goal in one click.
- From the 2026-10-27 list, not done yet: node search with CAD words (gyroid, stl, simplify, fuse, rotate,
  hollow); a wire dropped on a new node going to the right input, and a Number dragged out of an input
  starting at its value; cards saying what came out (body count, "x150" on lists, a mesh's triangles and
  volume); Shell inside / centred / outside; shape textures scaled to the face; Undo / Redo buttons and a
  shortcut list. Faster: the engine work in FINDINGS ("Performance": the CPU sign test and noise as kernels,
  the VTK thumbnail) and warm workers after opening; a warning when a wall is thinner than ~2 preview voxels
  (the legend's hover text only says so).
- Transforms of implicit bodies: a move is a shifted grid (exact in blocks), but a turn needs points off
  the axis-aligned grid; for now transforms act on CAD bodies.

## Editing values, nodes and wires (2026-12-18)

The question: does everything work as expected when values change, and when nodes and wires are edited? Tried in
the test editor on the wave sample part (a 16-node recipe), as a user would, 33 checks:

- **Values**: typing into a card's field (it takes the value as you type; one undo step per field within 0.8 s), Enter,
  Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y (inside a field Ctrl+Z undoes the typing there, outside it the last graph edit), "abc"
  (put back on leaving the field), a voxel size of 0 (a clear error on the card, gone with Undo), arrow keys five times
  quickly (one step, the last value wins), a card's slider, the 3D view's Sliders panel (the card's field follows),
  a dropdown, the x / y / z buttons, the quick-edit box (commits on Enter), a change while a slow Final run was going
  (it stopped within 0.5 s and the last value was shown).
- **Nodes**: adding from the library, Bypass (menu and B), Delete and reconnect, Delete, Duplicate (Ctrl+D, inputs
  kept), copy and paste (at the mouse), rename (and names refused: taken, spaces, dots, empty), Group (Ctrl+G), editing
  inside the group (the preview follows), closing it (Esc) and undoing back through it, Collapse (H), Reset to
  defaults, Save and reading the file back (the same recipe).
- **Wires**: dragging one, a wire of the wrong type or one making a loop (refused), a second wire into a wired input
  (it replaces the first), picking a wire up by its input's dot and moving it or dropping it on the canvas (removed,
  with a line in the log), a new wire from an empty input or an output dropped on the canvas (the palette, the new
  node wired in), Insert node on a wire, selecting a wire and Delete.

Fixed (all checked again in the test editor):

1. **A slider drag was several undo steps** when the pointer rested for more than 0.8 s during it (cards' sliders and
   scrubbed labels, the Sliders panel, the slice slider). A drag is now one step from press to release
   (`store.remember`, `valueDragStarted`).
2. **"A is not connected (a required input)"** on a new Add, whose A has a field to type in: number inputs now say "A is
   empty: type a number or connect a wire" (`Graph.problems`); bodies, meshes and the like still say "not connected".
3. **A refused wire said nothing**: dropped on an input it does not fit, or one that would make a loop, it snapped back.
   The log now says why: "Not connected: mesh gives a mesh, but Path of export takes a file path or text", "... the wire
   would make a loop (x already feeds y)" (`NodeEditor.refusal`; also for a wire picked up and dropped on such an input).
4. **A wire picked up by its input's dot and dropped on empty canvas also opened the node palette.** Pressing the dot
   started two drags: the picked-up wire and, from React Flow's mousedown, a new wire from that input, whose end opened
   the palette. The dot's mousedown is now stopped too (`EngineNode`, `onMouseDownCapture`).
5. **Names with å, ä or ö were refused with "only letters, digits..."**: the messages now say a-z, 0-9, - and _ (names
   are still ASCII, as the engine's selection names are).
6. **The "Editing group" banner covered the graph's View button** on a narrow graph: it and the selection bar are now
   centred between the graph's buttons and wrap.
7. **Closing a group framed the whole recipe**, so the place you were working at was lost: it now goes back to the view
   it was opened from (unless another recipe was opened meanwhile).
8. **Insert node put the new card on top of its neighbours** (between two cards a column apart it covered both): it goes
   below the wire where it covers nothing (`clearSpot`).
9. **A preview whose shown body failed was refined anyway** (the engine counts the views it was asked for, also those of
   nodes it left out), so a cut chain's error ran and was logged again at Medium: no refining when nothing visible came
   through.

Not changed: Undo back to the saved state still marks the recipe unsaved. Not tested: Ctrl+click to add a node to the
selection (the test tool sends no real Ctrl key; the selection was set another way).

## Things on top of each other (2026-12-25)

The question: does it look good while it is used, since things sometimes were stacked on top of each other? The test
editor was used as a person would, at 1600 x 900, 1280 x 720 and 1024 x 768: every saved recipe opened, cards added
from the library, presets and the 3D view's menus, settings opened, faces picked with all panels open, the three
wizards run, groups and frames made, sliced, optimized. A script looked for cards over cards, panels over panels or
buttons, and text cut off; pictures were looked at for the rest.

Found and fixed, cards in the graph:

1. **Cards lay on cards**: 6 of the 22 recipes opened so. Cards got taller after they were placed (a note, warnings,
   "more settings"), and recipes had been laid out when cards were smaller. A card that grows now moves those below it
   down, and they go back when it shrinks (`cardLayout.settle`); a recipe whose cards overlap is spread out as it opens
   (`spread`), without counting as a change. Cards you drag on top of others stay there.
2. **New cards landed on old ones** (library, presets, paste, Ctrl+D, the 3D view's menus, wizards: a new Topology
   Optimization covered a Load). They go to the nearest free spot by their real size (`cardSize`, `spotNear`,
   `spotBeside`, `dropFor`), with room left for the wires.
3. A folded frame left its bar among other cards, and unfolding came back over them; it now unfolds exactly as it was.

The 3D view:

4. **Buttons, legend, the picking banner, slices, variants and panels were each placed by themselves**, so the banner lay
   under the buttons and the legend under both. They are now one layout (`.viewport-hud`): banner, then legend beside the
   buttons, then panels, which scroll when there are more than fit; the message at the bottom keeps clear of the axis
   gizmo and wraps instead of being cut.
5. **Stripes and speckles over a part** while a body and what is made from it were both shown (the CAD part and its
   textured or optimized body share faces): one of them is now clearly in front (`stackedBodies`): the picked one, then a
   coloured one, then the one made from the other (so a part shows through the holes cut in it). Guide shapes (Ball, Bar, Box, Pipe) likewise.
6. **After the wizards the original part hid the result** (an optimized shape inside its design space, a lattice in the
   cut): the wizards hide it and say so in the log (`hideCovers`).

The rest:

7. The recovery banner covered the toolbar's buttons and the library: it and the "another tab" banner are rows of their own.
8. The small map lay over cards in its corner: it only shows when some card is outside the view. The log box no longer
   sits on the zoom buttons, the "1 selected" bar no longer pops up for a single card, and names on zoomed-out cards
   keep the lower half of their g's. The graph zooms out far enough for the lamp's 50 cards.
9. The library's tabs keep their names at 1280 px (they turned into bare icons), and a wizard's Next stays in sight
   when its step is taller than the view.
10. F (frame) typed its own f into the name box ("Framef"); B, H and F work with Caps Lock too. Names with spaces, å, ä
    or ö are written the way the engine takes them ("våg nummer 2" becomes vag_nummer_2) instead of being refused.
11. The quick-edit box can be dragged by its head, off what it covers.
12. The face menu ran off a 720 px high view: *Woven and tiled* and *Grown and random* are inside *Texture ▸*.
13. **A force "into the face" on a hole does nothing** (the pushes cancel all round it), and it is what the wizard
    starts with: the optimizer then warned about "too little material". The Load now says so as soon as the faces are
    picked, on its card and in the wizard, and what to choose instead (`nodes_fea.CANCELS`).

After: 0 cards on cards in all 22 recipes, and nothing over anything else at the three sizes. Still so: at 1024 x 768 the
panels cover a good part of the 3D view, and a tall wizard step reaches over the axis gizmo. Not tested: Ctrl+click to
add a node to the selection (the test tool sends no real Ctrl key).

## The Stage look (2026-12-25)

Chosen from five proposed looks: the part fills the window, the graph is a sheet over it with small cards, and the
selected card's settings are in a panel. The look before is still there (*View ▸ Graph and part side by side*); in five
use cases its pictures were the same as before the change but for the clock.

Tried in the built editor, in pictures: a new recipe from a STEP file or a box, texture, lattice and analysis wizards, picking faces,
Ctrl+click on faces, section and print check together, static analysis, topology and frame optimization with progress and Stop, groups
(folded, opened), a field slice, an error, variants, menus on body and node, library, Find, "+ Node", the kept-changes
banner, Save, Export, changing a source from the panel, a graph of 50 nodes, windows from 1000 x 640 to 2560 x 1300.

Found on the way and fixed:

1. The banner of kept changes lay behind the floating toolbar.
2. A long result note and its warnings pushed the settings out of the panel: they fold to two lines, a click shows all.
3. A shape drawn in a new recipe left the empty Import STEP behind, so every run failed: the shape takes its place.
4. "+ Node" opened its list below the window's edge.
5. A message with a long path lost the path ("Exported …").
6. In narrow windows the status lay over the panel's title.

Still so: recipes laid out for the big cards open spread out until Tidy is pressed once; at 1000 x 640 the panel covers part of the 3D view.
