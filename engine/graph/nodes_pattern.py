"""Face pattern nodes: holes (and later raised or sunk textures) laid out on picked CAD faces
(engine/holes.py, shapes and layouts in engine/pattern2d.py)."""
import math
import re

import numpy as np

from .. import copies as C
from .. import designs as D
from .. import facemask
from .. import fields as F
from .. import grille as G
from .. import holes as H
from .. import offset_faces as OF
from .. import pattern2d as P2
from .. import relief as R
from .core import GraphError, Many, Port, check_cancel, node, report_message, report_progress
from .nodes import MAX_COPIES

PATTERNS = "Patterns"
S = "scalar"


def chosen_faces(cad, faces, apply):
    """Face numbers a pattern goes on: the picked ones, or all others (Apply to)."""
    ids = facemask.cad_faces(cad)
    if ids is None:
        raise GraphError("this body has no CAD faces: connect a body from Import STEP")
    unknown = re.findall(r"[A-Za-z_][\w-]*", str(faces or ""))
    if unknown:
        raise GraphError(f"no face selection named '{unknown[0]}' in this recipe")
    if apply not in facemask.APPLY:
        raise GraphError(f"Apply to must be one of: {', '.join(facemask.APPLY)}")
    body = facemask.cad_body(cad)
    picked = facemask.faces_on(faces, cad)
    count = int(ids.max()) + 1 if len(ids) else 0
    wrong = [f for f in picked if f >= count]
    if wrong:
        raise GraphError(f"face {wrong[0]} does not exist (body {body} has faces 0-{count - 1})")
    if apply == "all other faces":
        return sorted(set(range(count)) - set(picked))
    return picked


def second_shape(morph_to, sides, size, length, corner_radius, rotation, web):
    """The shape to morph into, or None."""
    if morph_to in (None, "", "none"):
        return None
    if morph_to not in P2.SHAPES:
        raise GraphError(f"Morph To must be none or one of: {', '.join(P2.SHAPES)}")
    return shape_from(morph_to, sides, size, length, corner_radius, rotation, web)


def card_note(found, what):
    """The note under the node's card: how many shapes, and that regular cells are all alike."""
    if not len(found):
        return "none placed"
    note = f"{len(found)} {what}"
    if found.regular:
        note += f"\nall regular {found.regular}: Randomness makes organic cells"
    return note


def shape_from(shape, sides, size, length, corner_radius, rotation, web=1.0):
    """The shape; for Voronoi cells its size is the web between them."""
    try:
        if shape in P2.CELLS:
            if web <= 0:
                raise ValueError("Web must be greater than 0")
            return P2.Shape(shape, web, corner=corner_radius)
        return P2.Shape(shape, size, length, sides, corner_radius, rotation)
    except ValueError as err:
        raise GraphError(str(err)) from err


# which inputs apply to which shapes (the editor hides the others)
_POLYGONS = ["polygon", "star"]
_SIZED = [s for s in P2.SHAPES if s not in P2.CELLS]
_CORNERED = [s for s in P2.SHAPES if s not in ("round", "slot")]
_TURNED = [s for s in P2.SHAPES if s not in P2.CELLS]
_MORPHED = [s for s in P2.SHAPES]


def _either(shapes):
    """Applies when Shape or Morph To is one of `shapes`."""
    return [{"shape": list(shapes)}, {"morph_to": list(shapes)}]


_JOIN_PORT = Port("join", "text", "tangent", choices=list(H.JOIN_FACES), label="Join Faces", advanced=True,
                  doc="tangent = chosen faces that meet smoothly (a floor, the fillets around it and the walls they "
                      "run into) are unfolded together into one flat sheet and get one pattern that runs across "
                      "their borders without a seam, lined up with the largest face. Where the surface curves both "
                      "ways the sheet stretches a little, so the spacing varies a few % there (the log says how "
                      "much). Faces that close around (the two halves of a cylinder) keep a pattern each, which "
                      "closes around them. no = every face gets its own pattern.")

_SHAPE_PORTS = [
    Port("shape", "text", "round", choices=list(P2.SHAPES),
         doc="round, square, hexagon, triangle, octagon, polygon (any number of sides), slot (rounded ends), "
             "diamond, cross, rectangle (Size x Length), star (Sides points; Size across the valleys, Length "
             "across the tips), chevron (Size thick, Length tip to tip), voronoi (every centre's own cell of the "
             "layout, with Web between the cells; with Randomness 0 they are regular: staggered gives hexagons, "
             "grid squares. Randomness 0.6-0.9 gives organic cells), delaunay (the triangles between the "
             "centres, with Web between them; with Randomness a faceted, low-poly look)."),
    Port("sides", "int", 6, when=_either(_POLYGONS), doc="Polygon: the number of sides. Star: the number of points."),
    Port("size", "number", 4.0, when=_either(_SIZED), unit="mm",
         doc="mm: the diameter of a round hole; across the flats of a polygon (odd sides: the circle that fits "
             "inside); the width of a slot, a diamond or a cross's arms. Always the largest round pin that fits "
             "through."),
    Port("length", "number", 8.0, when=_either(P2.LONG), unit="mm",
         doc="Slot, diamond, cross, rectangle and chevron: overall length, mm. Star: the diameter across its tips."),
    Port("web", "number", 1.0, when=_either(P2.CELLS), unit="mm",
         doc="Voronoi and delaunay: the wall between neighbouring cells, mm."),
    Port("morph_to", "text", "none", choices=["none"] + list(P2.SHAPES), label="Morph To", advanced=True,
         doc="A second shape every hole blends into by Morph (same Size, Length, Sides, corner and rotation): "
             "e.g. round holes turning into hexagons, or into Voronoi cells, across the part. none = off."),
    Port("morph", S, 0.5, when={"morph_to": _MORPHED}, slider=(0, 1),
         doc="How far each hole has turned into Morph To: 0 = Shape, 1 = Morph To. Connect a field to morph across the "
             "part (Coordinate -> Remap -> Clamp 0..1, a Face Mask, a stress). Read at each hole's centre."),
    Port("corner_radius", "number", 0.0, when=_either(_CORNERED), unit="mm", zero="sharp",
         doc="Rounds the corners of polygons, diamonds, crosses and Voronoi cells, mm (the size stays). 0.3-0.5 mm "
             "gives cleaner printed edges."),
    Port("rotation", S, 0.0, when=_either(_TURNED), unit="°",
         doc="Turns every hole on the face, degrees (counter-clockwise seen from outside). With Layout rings or "
             "spiral, holes also turn with their angle around the centre. A field turns each hole by its value at the "
             "hole's centre (slots, diamonds and crosses are then spaced so they fit in any direction). Not used for "
             "Voronoi cells."),
    Port("layout", "text", "staggered", choices=list(P2.LAYOUTS),
         doc="grid = rows and columns. staggered = every other row moved half a step (round and hexagonal holes "
             "and Voronoi cells pack as a honeycomb: every neighbour Spacing away). rings = a hole at the face's "
             "centre and rings around it, for round grilles. spiral = a sunflower around the face's centre "
             "(evenly spread, no rows), also for round grilles."),
    Port("spacing", "number", 6.0, unit="mm", doc="Centre to centre, mm (for rings: also between rings). Slots, "
                                                  "diamonds and crosses are spaced farther apart along their length, "
                                                  "so the web between their ends equals the web between their sides "
                                                  "(Spacing - Size)."),
    Port("align", "text", "as in CAD", choices=list(H.ALIGN), advanced=True,
         doc="The pattern's direction on each face: as the CAD surface runs, or with its rows along the x, y or "
             "z axis (as seen on the face). On faces that close around (a cylinder) only steps of 90° are "
             "possible, so the pattern closes without a seam."),
    Port("angle", "number", 0.0, advanced=True, unit="°", doc="Turns the whole pattern on each face, degrees."),
    Port("offset_u", "number", 0.0, advanced=True, unit="mm", doc="Moves the pattern along its rows, mm."),
    Port("offset_v", "number", 0.0, advanced=True, unit="mm", doc="Moves the pattern across its rows, mm."),
    Port("margin", "number", 2.0, label="Edge Margin",
         unit="mm", doc="Material kept between every hole and the edge of the chosen faces, mm. Holes that would come "
             "closer are left out whole: a hole is never cut by an edge."),
    Port("randomness", S, 0.0, slider=(0, 1), doc="0 = a regular pattern. Up to 1 = every centre moved at random by up "
                                                  "to that share of half a step: organic Voronoi cells, scattered dots "
                                                  "(shapes that come too close to a neighbour are left out). A field "
                                                  "(0..1) makes the pattern regular in one place and organic in "
                                                  "another."),
    Port("seed", "int", 0, advanced=True, doc="Change it for a different random pattern (with Randomness)."),
    Port("alternate", "text", "none", choices=list(P2.ALTERNATE), advanced=True,
         doc="Every other shape turned: checker 90 = in a checkerboard by 90° (rectangles: a parquet); checker "
             "180 = by 180° (triangles on a grid tile, every other one pointing down); rows 180 = every other "
             "row turned 180° (chevrons pointing both ways)."),
]


@node("pattern.holes", "Hole Pattern", PATTERNS,
      [Port("cad", "cad", label="Body", doc="The CAD bodies to put holes in (the same bodies the part is made "
                                              "from)."),
       Port("faces", "faces", "", doc="The CAD faces the holes go on. Click Pick, then click faces in the 3D "
                                      "view (Ctrl+drag paints over several, Shift+click adds every face joined "
                                      "tangentially). Face numbers or names of saved selections."),
       Port("apply", "text", "chosen faces", choices=list(facemask.APPLY), label="Apply to", advanced=True,
            doc="chosen faces = holes on the faces you pick; all other faces = on every face except those."),
       _JOIN_PORT,
       *_SHAPE_PORTS,
       Port("depth", S, 0.0, unit="mm", zero="through",
            doc="0 = through: each hole is cut as deep as the wall behind it (measured under the hole). More than 0 = "
                "a pocket this deep, mm: subtracted, the shapes are sunk into the face (debossed); a pocket as deep as "
                "the wall goes through. A field gives each pocket its own depth, read at its centre (0 there: no "
                "pocket). Not used with Height."),
       Port("height", S, 0.0, unit="mm", zero="none", doc="0 = holes or pockets (Boolean Subtract the result). More "
                                                          "than 0 = raised shapes this tall instead, mm, measured from "
                                                          "the face at each shape's centre (embossed, flat-topped, "
                                                          "straight sides): Boolean Union the result with the part. "
                                                          "They reach just far enough into the wall to join it. A "
                                                          "field gives each its own height, read at its centre (0 "
                                                          "there: no shape)."),
       Port("size_scale", S, 1.0, unit="×", doc="Every hole's size times this, read at the hole's centre: a number, or "
                                                "a field for graded vents (e.g. a Remap of Noise, a Coordinate or a "
                                                "Face Mask). Where it is 0 there is no hole."),
       Port("min_size", "number", 1.0, label="Min Size", advanced=True, unit="mm", zero="keep all",
            doc="Holes that would come out narrower than this, mm, are left out: no pinholes where Size scale fades "
                "them (1 mm: smaller ones hardly print or clear of powder). 0 = keep them all."),
       Port("tilt", "number", 0.0, advanced=True, unit="°",
            doc="Leans every hole's axis away from the face's normal, degrees, towards the pattern's rows (Align sets "
                "their direction): louvres that keep rain or eyes out. The holes stay straight and are cut through the "
                "slanted wall."),
       Port("moved", S, 0.0, label="Faces moved by", advanced=True, unit="mm",
            doc="When an Offset Faces moved these faces before (cut the holes into its result): its Distance, so the "
                "holes start from the moved surface. Through holes then reach out through a raised face, pockets "
                "are as deep and raised shapes as tall as set, measured from it. A field is read at each hole's "
                "centre. 0 = the faces as in CAD.")],
      [Port("out", "implicit", doc="The shapes as a body (each a straight plug along the face's normal). Holes "
                                   "and pockets: Boolean Subtract it from the part (A = the part, B = this). "
                                   "Raised shapes (Height): Boolean Union it with the part.")])
def hole_pattern(cad, faces, apply, shape, sides, size, length, corner_radius, rotation, layout, spacing, align,
                 angle, offset_u, offset_v, margin, depth, size_scale, height=0.0, web=1.0, randomness=0.0, seed=0,
                 min_size=1.0, morph_to="none", morph=0.5, alternate="none", tilt=0.0, join="tangent", moved=0.0):
    """Whole holes in a chosen shape, laid out on picked CAD faces: vents and grilles. Each hole's
    axis is the face's normal at its centre; holes that would be cut by the edge of the chosen
    faces are left out. Subtract the result from the part (Boolean Subtract). Depth makes pockets
    instead (sunk shapes), Height raised shapes (unite them with the part). For different hole
    types on one part, use one Hole Pattern each and subtract them one after another."""
    chosen = chosen_faces(cad, faces, apply)
    if margin < 0 or min_size < 0:
        raise GraphError("Edge Margin and Min Size must be 0 or more")
    if any(not isinstance(v, F.Field) and v < 0 for v in (depth, height)):
        raise GraphError("Depth and Height must be 0 or more")
    turned = rotation if isinstance(rotation, F.Field) else None
    outline = shape_from(shape, sides, size, length, corner_radius, 0.0 if turned is not None else rotation, web)
    second = second_shape(morph_to, sides, size, length, corner_radius, 0.0 if turned is not None else rotation, web)
    try:
        found = H.place(cad, chosen, outline, layout, spacing, align, angle, (offset_u, offset_v), margin, depth,
                        size_scale, height, turned, check=check_cancel, randomness=randomness, seed=seed,
                        min_size=min_size, morph_to=second, morph=morph, alternate=alternate, tilt=tilt,
                        join=join, moved=moved)
    except H.HoleError as err:
        raise GraphError(str(err)) from err
    for text, level in found.lines:
        report_message(text, level)
    out = H.cutter(found)
    raised = isinstance(height, F.Field) or height > 0
    pockets = not raised and (isinstance(depth, F.Field) or depth > 0)
    out.note = card_note(found, "raised" if raised else "pockets" if pockets else "holes")
    return out


@node("pattern.surface", "Surface Pattern", PATTERNS,
      [Port("cad", "cad", label="Body", doc="The CAD bodies the texture goes on (the same bodies the part is made "
                                              "from)."),
       Port("faces", "faces", "", doc="The CAD faces the shapes go on. Click Pick, then click faces in the 3D "
                                      "view (Ctrl+drag paints over several, Shift+click adds every face joined "
                                      "tangentially). Face numbers or names of saved selections."),
       Port("apply", "text", "chosen faces", choices=list(facemask.APPLY), label="Apply to", advanced=True,
            doc="chosen faces = shapes on the faces you pick; all other faces = on every face except those."),
       _JOIN_PORT,
       *_SHAPE_PORTS,
       Port("profile", "text", "flat", choices=list(H.PROFILES),
            doc="flat = flat tops. dome = every shape round like a rivet or, with a negative Height, a golf ball's "
                "dimple (on Voronoi cells: cobblestones). pyramid = every shape rises to a point or a ridge."),
       Port("softness", "number", 0.5, unit="mm", zero="straight", when={"profile": ["flat"]},
            doc="Width of each shape's sloped side, mm, inside its outline: the base keeps the shape's Size, the top "
                "is this much smaller all round. 0 = straight sides (they come out as steps of one voxel)."),
       Port("invert", "text", "no", choices=["no", "yes"],
            doc="yes = 1 between the shapes and 0 inside them, on the chosen faces only (fading in over "
                "Softness at their edge): a raised web with sunk cells (positive amplitude) or raised "
                "shapes with the face around them lowered (negative)."),
       Port("band", "number", 2.0, advanced=True, unit="mm",
            doc="How far from the surface the pattern is computed, mm. At least the height you use it with."),
       Port("size_scale", S, 1.0, unit="×", doc="Every shape's size times this, read at its centre: a number, or a "
                                                "field (e.g. a Face Mask: shapes shrink towards the faces' edges). "
                                                "Where it is 0 there is no shape."),
       Port("min_size", "number", 0.0, label="Min Size", advanced=True, unit="mm", zero="keep all",
            doc="Shapes that would come out narrower than this, mm, are left out (where Size scale fades them). 0 = "
                "keep them all.")],
      [Port("out", S, doc="0..1: 1 on the shapes, 0 between them (Invert: the other way round). Connect it to a "
                          "Texture's Pattern, whose Height raises the shapes (studs, tiles) or, negative, sinks them "
                          "(dimples).")])
def surface_pattern(cad, faces, apply, shape, sides, size, length, corner_radius, rotation, layout, spacing, align,
                    angle, offset_u, offset_v, margin, softness, invert, band, size_scale, web=1.0, randomness=0.0,
                    seed=0, min_size=0.0, morph_to="none", morph=0.5, alternate="none", join="tangent",
                    profile="flat"):
    """A texture of whole shapes laid out on picked CAD faces: studs, tiles, dimples, a raised
    honeycomb. Gives 0..1: connect it to a Texture node, which puts it on the part with a height in
    mm. Same shapes and layouts as Hole Pattern, so the two line up; shapes that would be cut by the
    edge of the chosen faces are left out."""
    chosen = chosen_faces(cad, faces, apply)
    if margin < 0 or softness < 0 or min_size < 0:
        raise GraphError("Edge Margin, Softness and Min Size must be 0 or more")
    if band <= 0:
        raise GraphError("Band must be greater than 0")
    if invert not in ("no", "yes"):
        raise GraphError("Invert must be no or yes")
    if profile not in H.PROFILES:
        raise GraphError(f"Profile must be one of: {', '.join(H.PROFILES)}")
    turned = rotation if isinstance(rotation, F.Field) else None
    outline = shape_from(shape, sides, size, length, corner_radius, 0.0 if turned is not None else rotation, web)
    second = second_shape(morph_to, sides, size, length, corner_radius, 0.0 if turned is not None else rotation, web)
    try:
        found = H.place(cad, chosen, outline, layout, spacing, align, angle, (offset_u, offset_v), margin,
                        size_scale=size_scale, rotation=turned, check=check_cancel, surface=True,
                        randomness=randomness, seed=seed, min_size=min_size, morph_to=second, morph=morph,
                        alternate=alternate, join=join, tapering=profile != "flat")
    except H.HoleError as err:
        raise GraphError(str(err)) from err
    for text, level in found.lines:
        report_message(text, level)
    out = H.relief(found, softness, band, profile)
    out.surface_band = float(band)
    if invert == "yes":  # the web: 1 on the chosen faces (fading in at their edge) except on the shapes
        ids = facemask.cad_faces(cad)
        on_faces = facemask.face_mask(cad, ids, chosen, softness, "inside", band, "surface")
        out = on_faces * (1 - out)
        out.extent = on_faces.extent
    out.note = card_note(found, "shapes")
    return out


_STRANDED = [name for name, d in D.DESIGNS.items() if d.strand]
_GAPPED = [name for name, d in D.DESIGNS.items() if d.gaps is not None]
_STEPPED = [name for name, d in D.DESIGNS.items() if d.steps]
_RANDOM = [name for name, d in D.DESIGNS.items() if d.random]
_VARIED = [name for name, d in D.DESIGNS.items() if d.vary]
GAPS = ("cut at the edge", "whole only", "closed")
MOST_TILES = 500    # Spacings: tiles that never repeat are laid all over the faces beforehand (at this many 160 MB)
MIN_GAP = 0.5       # mm: gaps narrower than this are left closed
_ALIGN_PORTS = [p for p in _SHAPE_PORTS if p.name in ("align", "angle", "offset_u", "offset_v")]


@node("pattern.relief", "Relief Pattern", PATTERNS,
      [Port("body", "implicit", doc="The part: Implicit Body from CAD Body of the CAD body below, or the part after "
                                    "other changes."),
       Port("cad", "cad", label="Faces of", doc="The CAD body the faces are on, the one the part is made from (e.g. "
                                                 "the Import STEP's bodies): Pick shows it."),
       Port("faces", "faces", "", doc="The CAD faces the design goes on. Click Pick, then click faces in the 3D view "
                                      "(Ctrl+drag paints over several, Shift+click adds every face joined "
                                      "tangentially). Face numbers or names of saved selections. With open gaps pick "
                                      "one side of a wall, not both."),
       Port("apply", "text", "chosen faces", choices=list(facemask.APPLY), label="Apply to", advanced=True,
            doc="chosen faces = the design on the faces you pick; all other faces = on every face except those."),
       _JOIN_PORT,
       Port("design", "text", "trefoil weave", choices=list(D.DESIGNS),
            doc="; ".join(f"{name}: {d.what}" for name, d in D.DESIGNS.items()) + "."),
       Port("spacing", "number", 10.0, unit="mm", doc="The size of the design, mm: from one strand, star, scale or "
                                                      "stitch to the next."),
       Port("strand", "number", 0.0, unit="mm", zero="auto", when={"design": _STRANDED},
            doc="How wide the strands, wires or bars are, mm (star and cross: the groove between the tiles; petals: the "
                "outline; brain coral, fingerprint: the ridges; leaf veins: the thickest veins; cracked earth: the cracks; "
                "hull panels, Penrose tiles: the grooves). Narrower strands leave wider gaps. auto = what suits the design "
                "at this Spacing."),
       Port("height", "number", 1.5, unit="mm", doc="mm between the design's lowest and highest points."),
       Port("level", "text", "raised", choices=list(R.LEVELS),
            doc="raised = the design stands out of the faces. sunk = it is carved into them: its highest points are "
                "level with the faces, and with a Frame it lies in a window (the wall gets thinner by Height)."),
       Port("frame", "number", 2.0, unit="mm", zero="none",
            doc="A plain frame this wide is left along the border of the faces, mm; the design is cut off cleanly at "
                "it. none = the design runs to the border (right for a face that already lies in a recess)."),
       Port("gaps", "text", "cut at the edge", choices=list(GAPS), when={"design": _GAPPED},
            doc="The gaps between the strands go through the wall: cut at the edge = also the ones the frame cuts "
                "into; whole only = those stay closed; closed = none go through. Gaps under 0.5 mm wide stay closed."),
       Port("softness", "number", 0.3, unit="mm", zero="straight", when={"design": _STEPPED},
            doc="How wide the slope is where one strand or scale dives under the next, mm. straight = a sheer step."),
       Port("invert", "text", "no", choices=["no", "yes"], advanced=True,
            doc="yes = high and low swapped (a mould of the design)."),
       Port("fade", S, 1.0, slider=(0, 1),
            doc="Where the design goes: connect a Face Mask (1 on its faces, fading to 0 off them), a Smooth Step or any "
                "0..1 field; the height is multiplied by it, and every gap's size by its value at the gap's middle: "
                "where it is 0 the face stays plain and whole."),
       *_ALIGN_PORTS,
       Port("randomness", "number", 0.7, slider=(0, 1), when={"design": _VARIED},
            doc="How irregular a grown design is: 0 = even (straight lines, regular cells, columns all as high), 1 = wild."),
       Port("seed", "int", 0, when={"design": _RANDOM}, doc="Change it for another random pattern. Every face gets one of "
                                                             "its own.")],
      [Port("out", "implicit", doc="The part with the design on it, gaps cut. Mesh it, or change it further."),
       Port("pattern", S, doc="The design alone, 0..1 on the faces (0 elsewhere and on the frame): for a Texture, or "
                              "to vary something else by it."),
       Port("holes", "implicit", doc="The gaps as a body (with Gaps: closed too), to cut something else with.")])
def relief_pattern(body, cad, faces, design, spacing, strand, height, level, frame, gaps, softness, apply="chosen faces",
                   join="tangent", invert="no", fade=1.0, align="as in CAD", angle=0.0, offset_u=0.0, offset_v=0.0,
                   seed=0, randomness=0.7):
    """Woven, scaled, tiled and grown designs on picked CAD faces: strands that go over and under each other, with
    open gaps between them, fish scales, knitting, Japanese lattices, and ones that never repeat: brain coral,
    cracked earth, basalt, wood grain, a spaceship's hull. They follow curved faces, close around cylinders and end
    cleanly at a plain frame."""
    for name, value, choices in (("Design", design, D.DESIGNS), ("Level", level, R.LEVELS), ("Gaps", gaps, GAPS),
                                 ("Invert", invert, ("no", "yes"))):
        if value not in choices:
            raise GraphError(f"{name} must be one of: {', '.join(choices)}")
    if min(height, frame, softness, strand) < 0:
        raise GraphError("Height, Frame, Softness and Strand must be 0 or more")
    if spacing <= 0:
        raise GraphError("Spacing must be greater than 0")
    if not 0 <= randomness <= 1:
        raise GraphError("Randomness must be between 0 and 1")
    kind = D.DESIGNS[design]
    chosen = chosen_faces(cad, faces, apply)
    nothing = F._lift(0.0)
    if not chosen:
        report_message("Relief Pattern: no faces chosen")
        return {"out": body, "pattern": nothing, "holes": F._lift(1.0)}
    placed = {"align": align, "angle": angle, "offset": (offset_u, offset_v), "join": join}
    try:
        chart = R.Chart(cad, chosen, kind, spacing, check=check_cancel, **placed)
    except H.HoleError as err:
        raise GraphError(str(err)) from err
    for text, says in chart.lines:
        report_message(text, says)
    patch = OF.Patch(cad, facemask.cad_faces(cad), chosen)
    if not len(chart) or not len(patch):
        return {"out": body, "pattern": nothing, "holes": F._lift(1.0)}
    wide = strand if strand > 0 else kind.strand * spacing
    if kind.strand and wide > kind.most * spacing:
        report_message(f"Relief Pattern: a {design}'s strands can be at most {kind.most * spacing:.3g} mm wide at this "
                       f"Spacing: {wide:g} mm was cut to that", "warning")
        wide = kind.most * spacing
    if not kind.closes and np.ptp(chart.xy, axis=(0, 1)).max() > MOST_TILES:
        raise GraphError(f"Relief Pattern: the faces are over {MOST_TILES} Spacings long, too many {design}: use more Spacing")
    if not kind.closes and chart.wrap.any():
        report_message(f"Relief Pattern: {design} never repeat, so where the face closes around they meet in a seam. Offset "
                       "U moves it")
    look = {"strand": wide, "spacing": spacing, "softness": softness, "invert": invert == "yes", "seed": seed,
            "vary": randomness}
    band = max(2.0, height + 1.0)
    pattern = R.relief(cad, chart, patch, design, band=band, margin=frame, fade=softness, **look)
    out = body
    if height > 0:
        out = R.moved(body, cad, chart, patch, design, height, level, frame, fade, **look)
    check_cancel()
    samples = R.wall_samples(cad, patch, spacing)
    wall = float(np.quantile(samples[1], 0.02)) if len(samples[1]) else math.inf
    if level == "sunk" and height > 0 and wall - height < H.MIN_WEB:
        report_message(f"Relief Pattern: the wall is {wall:.3g} mm thick: sunk {height:g} mm, "
                       + (f"{wall - height:.2g} mm of it is left at the design's lowest points" if wall > height
                          else "the design's lowest points go through it"), "warning")
    note, cut, left = [design], None, 1.0
    if kind.gaps is not None:
        shape, places, cell = kind.gaps(wide / spacing, spacing)
        over = height if level == "raised" else 0.0
        if shape.size < MIN_GAP:
            if gaps != "closed" and shape.size > 0:
                note.append(f"gaps under {MIN_GAP:g} mm: closed")
        elif gaps == "whole only":
            try:
                found = R.gaps_whole(cad, chosen, design, wide, spacing, frame, check=check_cancel, size_scale=fade,
                                     min_size=MIN_GAP, **placed)
            except H.HoleError as err:
                raise GraphError(str(err)) from err
            for text, says in found.lines:
                report_message(text, says)
            left = None if isinstance(fade, F.Field) or fade != 1.0 else 1.0     # (how many are left out is not known)
            found.outer = found.outer + over
            cut = H.cutter(found) if len(found) else None
        else:
            sizes = None
            if isinstance(fade, F.Field) or fade != 1.0:
                sizes = R.GapSizes(cad, chart, patch, design, wide, spacing, fade, MIN_GAP, check=check_cancel)
                left = sizes.share
            cut = R.gaps_cut(cad, chart, patch, design, wide, spacing, frame, over, samples=samples, sizes=sizes)
        if cut is not None and gaps != "closed":
            share = (left or 0.0) * shape.area() * len(places) / (cell[0] * cell[1] * spacing * spacing)
            note.append(f"gaps {'' if left == 1.0 else 'up to '}{shape.size:.2g} mm wide" + (f", {share:.0%} open" if left else ""))
            if shape.size < H.MIN_HOLE:
                report_message(f"Relief Pattern: gaps {shape.size:.2g} mm wide hardly print or clear of powder (under "
                               f"{H.MIN_HOLE:g} mm)", "warning")
            if len(samples[1]) and R.both_sides(patch, *samples):
                report_message("Relief Pattern: faces on both sides of the same wall are chosen: their gaps do not line "
                               "up and cut the wall to pieces. Pick one side, or set Gaps to closed", "warning")
            out = F.subtract(out, cut)
    fine = (wide if kind.strand else spacing / 4) / 6
    report_message(f"Relief Pattern: for clean edges, mesh with a voxel of at most {fine:.2g} mm")
    if out is not body:
        out.note = "\n".join(note)
    return {"out": out, "pattern": pattern, "holes": cut if cut is not None else F._lift(1.0)}


@node("pattern.grille", "Two-sided Grille", PATTERNS,
      [Port("cad", "cad", label="Body", doc="The CAD bodies the grille is cut into (the same bodies the part is made "
                                              "from)."),
       Port("faces", "faces", "", doc="The CAD faces of the grille's front. Click Pick, then click faces in the 3D "
                                      "view. Pick one side of the wall only: the other side's hollows are found from "
                                      "it. Face numbers or names of saved selections."),
       Port("apply", "text", "chosen faces", choices=list(facemask.APPLY), label="Apply to", advanced=True,
            doc="chosen faces = the grille on the faces you pick; all other faces = on every face except those."),
       _JOIN_PORT,
       Port("shape", "text", "round", choices=list(G.SHAPES), doc="The hollows' outline."),
       Port("profile", "text", "bowl", choices=list(G.PROFILES),
            doc="bowl = round-bottomed, as cut with a ball-nosed cutter (under other outlines the corners round out "
                "towards the bottom). tapered = sloping sides and a flat floor. straight = pockets."),
       Port("size", "number", 10.0, unit="mm", doc="The hollows' width, mm (across the flats of a square or hexagon)."),
       Port("spacing", "number", 10.8, unit="mm", doc="Centre to centre on one side, mm. A little more than Size: the "
                                                      "difference is the web between them."),
       Port("layout", "text", "staggered", choices=list(G.LAYOUTS),
            doc="staggered = a honeycomb, every hollow in front opening into three behind. grid = rows and columns, "
                "every hollow opening into four."),
       Port("depth", "number", 0.0, unit="mm", zero="auto",
            doc="How deep the hollows go from each side, mm. Over half the wall they open into each other. auto = from "
                "the wall's thickness, so that they open wide and a skin is left at their deepest."),
       Port("margin", "number", 2.0, label="Edge Margin", unit="mm",
            doc="Material kept between every hollow and the edge of the chosen faces, mm: hollows closer to it are left "
                "out whole."),
       Port("corner_radius", "number", 0.0, unit="mm", zero="sharp", when={"shape": ["square", "hexagon", "triangle"]},
            doc="Rounds the outline's corners, mm."),
       Port("size_scale", S, 1.0, unit="×", doc="Every hollow's size and depth times this, read on the chosen faces over "
                                                "its middle: a number, or a field to fade the grille out (a Face Mask, a "
                                                "Smooth Step, a Remap of Noise). Smaller hollows open less, then not at "
                                                "all, and where it is 0 there are none."),
       *_ALIGN_PORTS],
      [Port("out", "implicit", doc="The hollows of both sides as a body: Boolean Subtract it from the part (A = the "
                                   "part, B = this). Edge round or chamfer there breaks the webs' sharp edges.")])
def two_sided_grille(cad, faces, shape, profile, size, spacing, layout, depth, margin, corner_radius=0.0,
                     apply="chosen faces", join="tangent", align="as in CAD", angle=0.0, offset_u=0.0, offset_v=0.0,
                     size_scale=1.0):
    """A grille of hollows cut from both sides of a wall, the ones behind between the ones in front, so that they
    open into each other: the look of the Mac Pro's front. Light and stiff, open to air, and it needs a wall
    about as thick as half the hollows' size. Subtract the result from the part (Boolean Subtract)."""
    chosen = chosen_faces(cad, faces, apply)
    if margin < 0 or depth < 0:
        raise GraphError("Edge Margin and Depth must be 0 or more")
    try:
        found = G.grille(cad, chosen, shape, profile, size, spacing, layout, depth, margin, corner_radius, align,
                         angle, (offset_u, offset_v), join, size_scale, check=check_cancel)
    except (H.HoleError, ValueError) as err:
        raise GraphError(str(err)) from err
    for text, level in found.lines:
        report_message(text, level)
    if found.field is None:
        out = F._lift(1.0)
        out.note = "none placed"
        return out
    out = found.field
    out.note = (f"{found.front} hollows in front, {found.back} behind, {found.depth:.3g} mm deep in {found.wall:.3g} mm\n"
                + (f"openings {found.wide:.2g} mm wide, {found.share:.0%} open" if found.share > 0 else "not open")
                + (" where they are largest" if isinstance(size_scale, F.Field) and found.share > 0 else ""))
    if found.share <= 0:
        report_message("Two-sided Grille: the hollows of the two sides do not open into each other: more Depth, a larger "
                       "Size or less Spacing", "warning")
    return out


@node("cad.pattern_faces", "Pattern on Faces", "Transform",
      [Port("body", "cad", label="Part", many=True,
            doc="The part to repeat, drawn in CAD on its own (a list of bodies is placed together, as one). Draw it "
                "standing on a plane through the origin, with the side that faces out of the surface up."),
       Port("cad", "cad", label="Surface", many=True,
            doc="The body whose faces the copies go on: the shape they follow (a cylinder, a cone, a dome, a vase). "
                "It is not part of the result: mesh it on its own and join the two with Merge Meshes."),
       Port("faces", "faces", "", doc="The faces of the Surface the copies go on. Click Pick, then click faces in "
                                      "the 3D view (Ctrl+drag paints over several, Shift+click adds every face "
                                      "joined tangentially). Face numbers or names of saved selections."),
       Port("apply", "text", "chosen faces", choices=list(facemask.APPLY), label="Apply to", advanced=True,
            doc="chosen faces = copies on the faces you pick; all other faces = on every face except those."),
       _JOIN_PORT,
       Port("layout", "text", "staggered", choices=list(P2.LAYOUTS),
            doc="grid = rows and columns. staggered = every other row moved half a step (a honeycomb). rings = one "
                "copy at the face's centre and rings around it. spiral = a sunflower around the face's centre."),
       Port("spacing", "number", 0.0, unit="mm", zero="auto",
            doc="Centre to centre, mm. 0 = auto: 1.1 x the part's width seen from above (its larger side)."),
       Port("girth", "text", "same size", choices=list(H.GIRTH),
            doc="On a face that runs around an axis (a cylinder, a cone, a vase, a dome) the rows run around it and are "
                "spread evenly from one end of the face to the other, at least Spacing apart. Where it gets wider or "
                "narrower: same size = all copies the same size; a row keeps the number of the row before it until "
                "they would come closer than Spacing or 25% farther apart, then as many as fit (fewer where it is "
                "narrow), set to nest between the row before. same count = as many copies in every row, the same size, "
                "so the gaps grow where it is wider (and Crowded shrinks those squeezed where it is narrow). scale = "
                "as many in every row, and the copies and the rows grow and shrink with the girth, like the scales of "
                "a pinecone (Spacing and the part's size are where the girth is average). On other faces all three "
                "are the same."),
       Port("cells", "text", "none", choices=list(C.CELLS), label="Fit to Cells",
            doc="none = every copy as large as the part (times Size scale). voronoi = every copy gets its own "
                "Voronoi cell around its centre, moves to the cell's middle and is made as large as fits in it: "
                "with Randomness the cells differ, so do the copies (organic, different sizes); with Randomness 0 "
                "they are all alike."),
       Port("fit", "text", "scale", choices=list(C.FITS), when={"cells": ["voronoi"]},
            doc="How every copy fills its cell. scale = the part as drawn, as large as fits (the gaps vary with the "
                "cell's shape). stretch = also stretched, up to 1.7:1, and moved to where it grows largest: fuller "
                "cells, still the part's own outline. fill = the copy's outline becomes its cell (as many sides as "
                "the cell, the same Gap everywhere): its edge (a fillet, a chamfer) keeps its width all round, the "
                "corners are rounded as wide as that edge, and the middle stretches with the cell; on a curved face "
                "the copies bend with the surface. Heights grow with every copy's size. fill splits each copy's "
                "triangles where it bends (several times as many) and takes longer."),
       Port("gap", "number", 1.0, unit="mm",
            doc="The least room between neighbouring copies, mm. Voronoi cells keep it; otherwise Crowded says what "
                "happens to copies that would come closer."),
       Port("crowded", "text", "shrink", choices=list(C.CROWDED), when={"cells": ["none"]},
            doc="Copies that would come closer than Gap to a neighbour (where a narrowing surface or a row with "
                "fewer copies squeezes them): shrink = they get just as much smaller as keeps the Gap; leave out = "
                "one of each such pair is left out; overlap = they stay as they are (the log counts the overlaps)."),
       Port("edges", "text", "leave out", choices=list(C.EDGES), label="At Edges", advanced=True,
            doc="Copies that would reach over the edge of the chosen faces (Edge margin): leave out = they are left "
                "out whole (those that only just reach over shrink a little); shrink = they get as much smaller as "
                "fits inside, so the pattern runs right up to the edge (good with Voronoi cells and Randomness). On a "
                "face that runs around an axis the rows are spread evenly between its ends anyway."),
       Port("turn_fit", "text", "yes", choices=["no", "yes"], label="Turn to Fit", when={"cells": ["voronoi"]},
            doc="yes = every copy turns about the face's normal to the angle at which it fits its cell largest "
                "(bigger copies, an organic look; Rotation is where it starts). no = all turned alike, by Rotation "
                "(for a part that must point one way, like a leaf)."),
       Port("randomness", S, 0.0, slider=(0, 1),
            doc="0 = a regular pattern. Up to 1 = every copy moved at random by up to that share of half a step (with "
                "Fit to cells: cells of different sizes). A field (0..1) makes the pattern regular in one place and "
                "random in another."),
       Port("seed", "int", 0, advanced=True, doc="Change it for a different random pattern (with Randomness)."),
       Port("size_scale", S, 1.0, unit="×",
            doc="Every copy's size times this, read at its centre: a number, or a field (a Remap of Noise, a "
                "Coordinate, a Face Mask) for copies that grow or shrink across the surface."),
       Port("rotation", S, 0.0, unit="°",
            doc="Turns every copy about the face's normal, degrees (anticlockwise seen from outside). A field turns "
                "each by its value at the copy's centre."),
       Port("up", "text", "auto", choices=list(C.UPS),
            doc="The part's direction that points out of the surface. auto = the axis whose plane through the origin "
                "the part stands on (its box starts at 0 there): a part drawn on SolidWorks' Top plane and extruded "
                "up stands on y. The part's x runs along the rows (y when Up is x)."),
       Port("base", "text", "bottom centre", choices=list(C.BASES), advanced=True,
            doc="The part's point that sits on the surface: the middle of its underside (seen along Up), or its "
                "origin (0, 0, 0) as drawn in CAD (to sink it into the surface by design)."),
       Port("lift", "number", 0.0, unit="mm", advanced=True,
            doc="Raises every copy off the surface along its normal, mm (negative sinks it in)."),
       Port("margin", "number", 0.0, label="Edge Margin", unit="mm", advanced=True,
            doc="Room kept between every copy's outline (seen from above) and the edge of the chosen faces, mm: "
                "copies that would come closer are left out whole. Negative: they may hang over the edge by that "
                "much."),
       Port("min_scale", "number", 0.2, label="Min Scale", unit="×", advanced=True, zero="keep all",
            doc="Copies smaller than this (Fit to cells, Size scale, Girth scale) are left out."),
       Port("align", "text", "as in CAD", choices=list(H.ALIGN), advanced=True,
            doc="The rows' direction on each face: as the CAD surface runs, or along the x, y or z axis (as seen "
                "on the face). On faces that close around only steps of 90° turn the rows; other angles turn the "
                "copies."),
       Port("angle", "number", 0.0, advanced=True, unit="°", doc="Turns the whole pattern on each face, degrees."),
       Port("offset_u", "number", 0.0, advanced=True, unit="mm", doc="Moves the pattern along its rows, mm."),
       Port("offset_v", "number", 0.0, advanced=True, unit="mm", doc="Moves the pattern across its rows, mm."),
       Port("alternate", "text", "none", choices=list(P2.ALTERNATE), advanced=True,
            doc="Every other copy turned: checker 90 = in a checkerboard by 90°; checker 180 = by 180°; rows 180 = "
                "every other row turned 180°.")],
      [Port("body", "cad", label="Copies",
            doc="The copies as a list of bodies (not the Surface). Faces picked on the part are picked on every "
                "copy. Nodes after it run once per copy; Merge Meshes joins them into one file.")])
def pattern_on_faces(body, cad, faces, apply, join, layout, spacing, girth, cells, gap, randomness, seed, size_scale,
                     rotation, up, base, lift, margin, min_scale, align, angle, offset_u, offset_v, alternate,
                     turn_fit="yes", crowded="shrink", edges="leave out", fit="scale"):
    """Copies of a part you drew in CAD, laid out over picked faces of another body and standing on
    them: a cylinder covered in scales, a dome in studs, a vase in leaves. They follow the surface,
    its girth (as many as fit, as many in every row, or growing with it) and, with Fit to cells, a
    Voronoi pattern that gives every copy its own size, or its cell's shape. The copies keep the
    part's face numbers."""
    part = list(body) if isinstance(body, list) else [body]
    surfaces = list(cad) if isinstance(cad, list) else [cad]
    if not facemask.parse_faces(faces) and apply == "chosen faces":
        raise GraphError("pick the faces the copies go on (Faces: Pick)")
    if not isinstance(size_scale, F.Field) and float(size_scale) <= 0:
        raise GraphError("Size scale must be greater than 0")
    copies, sizes = [], []
    for surface in surfaces:
        chosen = chosen_faces(surface, faces, apply)
        if not chosen:
            continue
        try:
            placed = C.place(surface, chosen, part, up, base, layout, spacing, align, angle, (offset_u, offset_v),
                             margin, cells, gap, randomness, seed, alternate, join, girth, size_scale, rotation, lift,
                             min_scale, turn_fit == "yes", crowded, edges, fit,
                             limit=max(1, MAX_COPIES // len(part)) - len(sizes), check=check_cancel)
        except (C.CopyError, H.HoleError) as err:
            raise GraphError(str(err)) from err
        for text, level in placed.lines:
            report_message(text, level)
        made = placed.bodies(part, check_cancel, lambda done, total: report_progress(done, total, "copy"))
        if cells == "voronoi" and fit == "fill" and made:
            triangles = sum(len(b.faces) for b in made)
            report_message(f"Pattern on Faces: {triangles} triangles in the filled copies, "
                           f"{triangles / len(placed):.0f} a copy (the part has {sum(len(b.faces) for b in part)})")
        copies.extend(made)
        sizes.extend(placed.sizes)
    if not sizes:
        raise GraphError("no copy fits on the chosen faces (Spacing larger than the faces, or Edge margin too large?)")
    out = Many(copies)
    out.note = f"{len(sizes)} copies" + (f", {min(sizes):.2f}-{max(sizes):.2f}x" if max(sizes) - min(sizes) > 1e-6
                                         else f", {sizes[0]:.2f}x" if abs(sizes[0] - 1) > 1e-6 else "")
    return out


# --- pictures and text on faces ------------------------------------------------------------------
def _placement(cad, faces, apply, mapping, angle):
    from .. import picture as PIC
    if mapping not in PIC.MAPPINGS:
        raise GraphError(f"Mapping must be one of: {', '.join(PIC.MAPPINGS)}")
    try:
        return PIC.Placement(cad, chosen_faces(cad, faces, apply), mapping, angle)
    except PIC.PictureError as err:
        raise GraphError(str(err)) from err


_PLACE_PORTS = [
    Port("mapping", "text", "auto", choices=["auto", "flat", "around"],
         doc="flat = projected straight onto the face (along its normal). around = wrapped around the axis of a "
             "round face (a cylinder or cone), keeping its proportions on the surface. auto = around on "
             "cylinders and cones, flat otherwise."),
    Port("offset_u", "number", 0.0, unit="mm", doc="Moves it to the right on the face, mm (around: along the "
                                                   "circumference)."),
    Port("offset_v", "number", 0.0, unit="mm", doc="Moves it up on the face, mm (around: along the axis)."),
    Port("angle", "number", 0.0, unit="°", doc="Turns it on the face, degrees (counter-clockwise seen from outside)."),
    Port("invert", "text", "no", choices=["no", "yes"], doc="no = dark parts are 1, light parts 0. yes = the other "
                                                           "way round."),
    Port("band", "number", 2.0, unit="mm", doc="How far from the face it reaches, mm: at least the height you emboss "
                                               "it by (it is cut off beyond, so it never reaches the far side of the "
                                               "part)."),
]
_PICTURE_OUT = [Port("out", S, doc="0..1 on the face: e.g. into a Hole or Surface Pattern's Size scale (a "
                                   "halftone), or into a Texture's Pattern (embossed; a negative Height: engraved).")]


@node("pattern.picture", "Picture", PATTERNS,
      [Port("cad", "cad", label="Body", doc="The CAD bodies the picture goes on."),
       Port("faces", "faces", "", doc="The face (or faces) it goes on: its centre and direction place the picture. "
                                      "Click Pick, then click the face in the 3D view."),
       Port("apply", "text", "chosen faces", choices=list(facemask.APPLY), label="Apply to",
            doc="chosen faces = placed on the faces you pick; all other faces = on all the others."),
       Port("path", "path", "", doc="A picture file: PNG, JPG or BMP. Dark = 1, light = 0 (transparent counts as "
                                    "white), as gray levels."),
       Port("width", "number", 30.0, unit="mm", doc="How wide the picture is on the face, mm; its height follows its "
                                         "proportions."),
       *_PLACE_PORTS],
      _PICTURE_OUT)
def picture(cad, faces, apply, path, width, mapping, offset_u, offset_v, angle, invert, band):
    """A picture (a logo, a photo) laid onto a face as a field: dark = 1. Make a halftone of it with a
    pattern's Size scale, or emboss or engrave it with a Texture node."""
    from pathlib import Path as _Path
    from .. import picture as PIC
    if not path or not _Path(path).is_file():
        raise GraphError(f"picture file not found: {path}")
    if width <= 0 or band <= 0:
        raise GraphError("Width and Band must be greater than 0")
    place = _placement(cad, faces, apply, mapping, angle)
    try:
        darkness = PIC.load_image(path)
    except PIC.PictureError as err:
        raise GraphError(str(err)) from err
    out = PIC.picture_field(place, darkness, width, (offset_u, offset_v), invert == "yes", band, key=str(path),
                            depth=0.5 * place.wall(cad))
    out.surface_band = float(band)
    out.note = f"{darkness.shape[1]} x {darkness.shape[0]} px, {width:g} x {width * darkness.shape[0] / darkness.shape[1]:.1f} mm, {place.mapping}"
    return out


@node("pattern.text", "Text", PATTERNS,
      [Port("cad", "cad", label="Body", doc="The CAD bodies the text goes on."),
       Port("faces", "faces", "", doc="The face (or faces) it goes on: its centre and direction place the text. "
                                      "Click Pick, then click the face in the 3D view."),
       Port("apply", "text", "chosen faces", choices=list(facemask.APPLY), label="Apply to",
            doc="chosen faces = placed on the faces you pick; all other faces = on all the others."),
       Port("text", "text", "Text", doc="The text (one line)."),
       Port("font", "text", "arialbd", pick="font",
            doc="A font in the Windows Fonts folder by its file name (arial, arialbd, times, timesbd, consola, "
                "segoeui, segoeuib, ...) or a full path to a .ttf/.otf. Click the list button for every installed "
                "font, shown in itself."),
       Port("height", "number", 8.0, unit="mm", doc="Letter height (the font size), mm. The text is as wide as it "
                                                    "comes out."),
       *_PLACE_PORTS],
      _PICTURE_OUT)
def text(cad, faces, apply, text, font, height, mapping, offset_u, offset_v, angle, invert, band):
    """Lettering on a face as a field: 1 on the letters. Connect it to a Texture node to emboss it
    (a negative Height: engraved), or use it as a pattern's Size scale."""
    from .. import picture as PIC
    if height <= 0 or band <= 0:
        raise GraphError("Height and Band must be greater than 0")
    place = _placement(cad, faces, apply, mapping, angle)
    try:
        darkness, pixels = PIC.render_text(text, font)
    except PIC.PictureError as err:
        raise GraphError(str(err)) from err
    width = darkness.shape[1] * height / pixels
    out = PIC.picture_field(place, darkness, width, (offset_u, offset_v), invert == "yes", band,
                            key=f"text:{text}:{font}", depth=0.5 * place.wall(cad))
    out.surface_band = float(band)
    out.note = f"{width:.1f} x {darkness.shape[0] * height / pixels:.1f} mm, {place.mapping}"
    return out
