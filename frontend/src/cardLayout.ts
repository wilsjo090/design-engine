import { isWirePort } from './linking'
import { STAGE } from './look'
import { FRAME_PAD, contents, frameBox, hiddenBy, inFrame, nodeBox, type Box, type Frames } from './graphFrames'
import { changedFromDefault, portApplies, type EngineNode, type GraphFrame, type NodeSpec } from './types'

/** Cards that never lie on top of each other: where a new card fits (`spotNear`, `spotBeside`, `dropFor`),
 *  and cards making room for one that grew (`settle`: a result's note, warnings, opened settings), going back
 *  when it shrinks. A recipe whose cards overlap is spread out when it opens (`spread`, then `settle`).
 *  Cards somebody drags on top of others stay there. */

/** room kept between cards, and how close they may be before one makes room */
const GAP = 24, CLOSE = 8
/** cards whose left edges are this close stand in the same column */
const SAME_COLUMN = 150
/** one column to the right of a card (a card is at most 340 wide) */
export const COLUMN = STAGE ? 300 : 380
const CARD_W = STAGE ? 236 : 340

export interface Size { w: number; h: number }

/** About how big a card will be (React Flow measures it only once it is drawn): its header, a row per output
 *  and per input shown, and the rows of "more settings", Optimize and Place. */
export function cardSize(spec: NodeSpec | undefined, inputs: Record<string, unknown> = {}, collapsed = false): Size {
  if (!spec) return { w: CARD_W, h: 240 }
  if (STAGE) return { w: 236, h: 58 + 22 * Math.max(1, spec.outputs.length, spec.inputs.filter((p) => !p.hidden && isWirePort(spec, p)).length) + (['sim.topology', 'sim.frame', 'implicit.ball', 'implicit.bar', 'implicit.box', 'implicit.pipe'].includes(spec.type) ? 38 : 0) }
  let h = 36 + 30 * spec.outputs.length
  if (collapsed) return { w: CARD_W, h }
  const valueOf = (name: string) => inputs[name] ?? spec.inputs.find((p) => p.name === name)?.default
  const applying = spec.inputs.filter((p) => !p.hidden && portApplies(p, valueOf))
  const shown = applying.filter((p) => !p.advanced || changedFromDefault(p, inputs[p.name]))
  h += 32 * shown.length + (shown.length < applying.length ? 28 : 0)
  if (['sim.topology', 'sim.frame', 'implicit.ball', 'implicit.bar', 'implicit.box', 'implicit.pipe'].includes(spec.type)) h += 40
  return { w: CARD_W, h }
}

const hits = (x: number, y: number, size: Size, boxes: Box[]) => boxes.some((b) =>
  x < b.x + b.w + GAP && x + size.w + GAP > b.x && y < b.y + b.h + GAP && y + size.h + GAP > b.y)

/** The free spot for a card nearest to `at` (itself when nothing is there): beside, above or below what is in
 *  the way. */
export function spotNear(at: { x: number; y: number }, size: Size, boxes: Box[]) {
  if (!hits(at.x, at.y, size, boxes)) return at
  const xs = [at.x, ...boxes.flatMap((b) => [b.x - size.w - GAP, b.x + b.w + GAP])]
  const ys = [at.y, ...boxes.flatMap((b) => [b.y - size.h - GAP, b.y + b.h + GAP])]
  const spots = xs.flatMap((x) => ys.map((y) => ({ x, y, far: Math.hypot(x - at.x, y - at.y) }))).sort((a, b) => a.far - b.far)
  const free = spots.find((p) => !hits(p.x, p.y, size, boxes))
  return free ? { x: Math.round(free.x), y: Math.round(free.y) } : at
}

/** Where a new card goes that belongs to the card `anchor`: in the next columns to its right, nearest to its
 *  row ('right'; `skip` leaves that many columns free for what comes in between); the same or, when its row is
 *  taken, under it ('after', the next of a chain); under it ('below'). */
export function spotBeside(anchor: Box | undefined, place: 'right' | 'after' | 'below', size: Size, boxes: Box[], skip = 0) {
  if (!anchor) return { x: 0, y: boxes.length ? Math.max(...boxes.map((b) => b.y + b.h)) + GAP * 2 : 0 }
  const under = anchor.y + anchor.h + GAP
  const spots: { x: number; y: number; cost: number }[] = []
  const ys = [anchor.y, under, ...boxes.flatMap((b) => [b.y - size.h - GAP, b.y + b.h + GAP])]
  if (place !== 'below') {
    for (let k = 1 + skip; k <= 4 + skip; k++) {
      const x = anchor.x + COLUMN * k
      for (const y of ys) spots.push({ x, y, cost: (k - 1 - skip) * COLUMN + Math.abs(y - anchor.y) + (place === 'after' && y !== anchor.y ? 200 : 0) })
    }
  }
  if (place !== 'right') for (const y of ys) if (y >= under) spots.push({ x: anchor.x, y, cost: 1 + y - under })
  spots.sort((a, b) => a.cost - b.cost)
  const free = spots.find((p) => !hits(p.x, p.y, size, boxes))
  return free ? { x: Math.round(free.x), y: Math.round(free.y) }
    : { x: anchor.x, y: Math.max(...boxes.map((b) => b.y + b.h)) + GAP }
}

/** How far down a set of new cards has to go to lie on none of `boxes`. */
export function dropFor(cards: Box[], boxes: Box[]) {
  let down = 0
  for (let i = 0; i < 500; i++) {
    let more = 0
    for (const c of cards) {
      for (const b of boxes) {
        if (c.x < b.x + b.w + GAP && c.x + c.w + GAP > b.x && c.y + down < b.y + b.h + GAP && c.y + down + c.h + GAP > b.y) {
          more = Math.max(more, b.y + b.h + GAP - c.y - down)
        }
      }
    }
    if (more <= 0) break
    down += more
  }
  return Math.ceil(down)
}

// --- making room ------------------------------------------------------------------------------

/** What a card or frame was moved down (`by`) or a frame made taller (`grew`) to make room; it holds while the
 *  card is still where it was put (x, y). */
interface Push { by: number; grew: number; x: number; y: number }
export type Pushes = Map<string, Push>

interface Item { id: string; box: Box; h: number; was: number | null; home: number; y: number }

/** Cards make room for those that grew: a card that was clear below another moves down when that one reaches it
 *  (and those below it with it), and back up again when there is room. `was`: the cards' heights before; one that
 *  is not in it was not drawn yet, and lies below every card that starts higher up. Inside a frame the frame
 *  grows with its cards, then makes room among its neighbours as a card does. Null when nothing moves. */
export function settle(nodes: EngineNode[], frames: Frames, was: Map<string, number>, pushes: Pushes) {
  const hidden = hiddenBy(frames)
  const cards = new Map(nodes.filter((n) => n.measured?.height && !hidden.has(n.id)).map((n) => [n.id, n]))
  // each card and frame belongs to the smallest open frame it is in
  const shownFrames = Object.keys(frames).filter((id) => !hidden.has(id))
  const area = (id: string) => frames[id].size[0] * frames[id].size[1]
  const parent = new Map<string, string>()
  for (const f of shownFrames.filter((id) => !frames[id].folded).sort((a, b) => area(a) - area(b))) {
    for (const id of inFrame(f, frames, nodes, hidden)) if (!parent.has(id)) parent.set(id, f)
  }
  const all = [...cards.keys(), ...shownFrames]
  const inside = new Map<string | undefined, string[]>()
  for (const id of all) inside.set(parent.get(id), [...(inside.get(parent.get(id)) ?? []), id])

  const boxOf = (id: string) => (frames[id] ? frameBox(frames[id]) : nodeBox(cards.get(id)!))
  const pushOf = (id: string, b: Box) => {
    const p = pushes.get(id)
    return p && Math.abs(p.x - b.x) < 1 && Math.abs(p.y - b.y) < 1 ? p : null
  }
  const laid = new Map<string | undefined, Item[]>()
  const lay = (container: string | undefined): number => {
    const items = (inside.get(container) ?? []).map((id): Item => {
      const box = boxOf(id), p = pushOf(id, box)
      const open = frames[id] && !frames[id].folded
      const h = open ? Math.max(box.h - (p?.grew ?? 0), lay(id) + FRAME_PAD - box.y) : box.h
      return { id, box, h, was: was.get(id) ?? null, home: box.y - (p?.by ?? 0), y: box.y }
    }).sort((a, b) => a.box.y - b.box.y || a.box.x - b.box.x)
    items.forEach((b, i) => {
      if (cards.get(b.id)?.dragging) return
      b.y = b.home
      for (const a of items.slice(0, i)) {
        if (a.box.x >= b.box.x + b.box.w || b.box.x >= a.box.x + a.box.w) continue
        const below = a.was === null || b.was === null || b.box.y >= a.box.y + a.was - 1
        if (below && b.y < a.y + a.h + CLOSE) b.y = Math.max(b.y, Math.round(a.y + a.h + GAP))
      }
    })
    laid.set(container, items)
    return Math.max(-Infinity, ...items.map((i) => i.y + i.h))
  }
  lay(undefined)

  const at = new Map<string, number>()   // new tops
  const sizes = new Map<string, number>()   // frames' new heights
  const put = (container: string | undefined, down: number) => {
    for (const i of laid.get(container) ?? []) {
      const y = i.y + down, d = y - i.box.y
      const grew = frames[i.id] && !frames[i.id].folded ? i.h - (i.box.h - (pushOf(i.id, i.box)?.grew ?? 0)) : 0
      if (i.y - i.home > 0.5 || grew > 0.5) pushes.set(i.id, { by: i.y - i.home, grew, x: i.box.x, y })
      else pushes.delete(i.id)
      if (Math.abs(d) > 0.5) at.set(i.id, y)
      if (Math.abs(i.h - i.box.h) > 0.5) sizes.set(i.id, i.h)
      const f = frames[i.id]
      if (f && !f.folded) put(i.id, d)
      else if (f && Math.abs(d) > 0.5) {
        for (const id of contents(i.id, frames, nodes)) {
          at.set(id, (frames[id]?.pos[1] ?? nodes.find((n) => n.id === id)?.position.y ?? 0) + d)
        }
      }
    }
  }
  put(undefined, 0)
  if (!at.size && !sizes.size) return null
  return {
    nodes: nodes.map((n) => (at.has(n.id) ? { ...n, position: { x: n.position.x, y: at.get(n.id)! } } : n)),
    frames: at.size || sizes.size ? Object.fromEntries(Object.entries(frames).map(([id, f]): [string, GraphFrame] => (
      at.has(id) || sizes.has(id) ? [id, { ...f, pos: [f.pos[0], at.get(id) ?? f.pos[1]], size: [f.size[0], sizes.get(id) ?? f.size[1]] }]
        : [id, f]))) : frames,
  }
}

/** The columns of a graph whose cards reach into (or up to) the next column moved apart, everything to their right with
 *  them. Null when none does. */
export function spread(nodes: EngineNode[], frames: Frames) {
  const cards = nodes.filter((n) => n.measured?.height).map(nodeBox).sort((a, b) => a.x - b.x)
  const steps: { from: number; by: number }[] = []   // everything from x = `from` on moves `by`
  let by = 0
  const done: Box[] = []
  for (let i = 0; i < cards.length;) {
    let j = i
    while (j < cards.length && cards[j].x < cards[i].x + SAME_COLUMN) j++
    const column = cards.slice(i, j)
    let more = 0
    for (const b of column) {
      for (const a of done) {   // (already moved)
        const over = a.x + a.w - (b.x + by)
        if (over > -CLOSE && a.y < b.y + b.h + 60 && b.y < a.y + a.h + 60) more = Math.max(more, over + COLUMN - CARD_W)   // (room for the wires)
      }
    }
    if (more) {
      by += more
      steps.push({ from: column[0].x, by })
    }
    done.push(...column.map((b) => ({ ...b, x: b.x + by })))
    i = j
  }
  if (!steps.length) return null
  const moved = (x: number) => steps.reduce((d, s) => (x >= s.from - 0.5 ? s.by : d), 0)
  return {
    nodes: nodes.map((n) => { const d = moved(n.position.x); return d ? { ...n, position: { x: n.position.x + d, y: n.position.y } } : n }),
    frames: Object.fromEntries(Object.entries(frames).map(([id, f]): [string, GraphFrame] => {
      const left = f.pos[0] + moved(f.pos[0]), right = f.pos[0] + f.size[0] + moved(f.pos[0] + f.size[0])
      return [id, { ...f, pos: [left, f.pos[1]], size: [right - left, f.size[1]] }]
    })),
  }
}
