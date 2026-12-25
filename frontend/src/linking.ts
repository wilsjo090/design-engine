import { create } from 'zustand'
import type { Edge } from '@xyflow/react'
import { GROUP_IN_ID, GROUP_OUT_ID, outputType } from './graphConvert'
import { useStore } from './store'
import { portApplies } from './types'
import type { NodeSpec, PortSpec } from './types'

/** The wire being pulled: the port it starts at. The cards read it to show where it can go. */
export interface LinkFrom { node: string; handle: string; side: 'source' | 'target'; type: string }
/** `over`: the card under the pointer meanwhile (NodeEditor follows it) */
export const useLink = create<{ from: LinkFrom | null; over: string | null }>(() => ({ from: null, over: null }))

const SETTINGS = ['number', 'int', 'text', 'path', 'faces']
/** An input that is there to be connected (a body, a field, supports), not a setting to type. */
export function isWirePort(spec: NodeSpec, p: PortSpec) {
  if (SETTINGS.includes(p.type) || p.choices) return false
  return p.type !== 'scalar' || p.default === undefined || p.default === null || spec.category === 'Math'
}

const empty = (v: unknown) => v === undefined || v === null || v === ''
/** What an input to be connected still lacks: it has no wire, and no value typed instead (a Multiply's B may be a number). */
export const isMissing = (p: PortSpec, linked: Record<string, string>, typed: unknown) =>
  !p.optional && !linked[p.name] && empty(typed) && empty(p.default)

/** True if adding source -> target would create a loop. */
export function createsCycle(edges: Edge[], source: string, target: string) {
  const stack = [target]
  const seen = new Set<string>()
  while (stack.length) {
    const id = stack.pop()!
    if (id === source) return true
    if (seen.has(id)) continue
    seen.add(id)
    edges.filter((e) => e.source === id).forEach((e) => stack.push(e.target))
  }
  return false
}

export function portType(nodeId: string, handle: string | null | undefined, side: 'source' | 'target') {
  const s = useStore.getState()
  if (s.editing && (nodeId === GROUP_IN_ID || nodeId === GROUP_OUT_ID)) {
    const def = s.groups[s.editing.name]
    return (nodeId === GROUP_IN_ID ? def?.inputs : def?.outputs)?.find((p) => p.name === handle)?.type
  }
  if (side === 'source') return outputType(s.nodes, s.edges, s.specs, nodeId, handle)
  const spec = s.specs[s.nodes.find((n) => n.id === nodeId)?.data.typeId ?? '']
  return spec?.inputs.find((p) => p.name === handle)?.type
}

/** The inputs of a node as they apply now (its other values decide), with what each is linked to. */
export function inputsOf(nodeId: string) {
  const s = useStore.getState()
  const node = s.nodes.find((n) => n.id === nodeId)
  const spec = s.specs[node?.data.typeId ?? '']
  if (!node || !spec) return null
  const linked = Object.fromEntries(s.edges.filter((e) => e.target === nodeId).map((e) => [e.targetHandle ?? '', e.source]))
  const valueOf = (name: string) => (linked[name] ? undefined : node.data.inputs[name] ?? spec.inputs.find((q) => q.name === name)?.default)
  return { node, spec, linked, valueOf, ports: spec.inputs.filter((p) => !p.hidden && (linked[p.name] || portApplies(p, valueOf))) }
}

/** The ports of `nodeId` the wire can go to: those made to be connected first, free ones before taken ones. */
export function fitting(nodeId: string, from: LinkFrom): PortSpec[] {
  const s = useStore.getState()
  const of = inputsOf(nodeId)
  if (!of || nodeId === from.node) return []
  const compat = s.catalog?.compatibility ?? {}
  const takes = (inp: string, out: string) => (compat[inp] ?? [inp]).includes(out)
  if (from.side === 'target') {
    if (createsCycle(s.edges, nodeId, from.node)) return []
    return of.spec.outputs.filter((o) => takes(from.type, portType(nodeId, o.name, 'source') ?? o.type))
  }
  if (createsCycle(s.edges, from.node, nodeId)) return []
  const rank = (p: PortSpec) => (isWirePort(of.spec, p) ? 0 : 2) + (of.linked[p.name] ? 1 : 0)
  return of.ports.filter((p) => takes(p.type, from.type)).sort((a, b) => rank(a) - rank(b))
}

/** One node between an output and a card that cannot take it as it is. */
const BETWEEN: Record<string, string> = { 'cad>implicit': 'implicit.from_cad', 'implicit>mesh': 'mesh.from_implicit' }
export function between(nodeId: string, from: LinkFrom): { type: string; title: string; into: PortSpec }[] {
  const s = useStore.getState()
  const of = inputsOf(nodeId)
  if (!of || from.side === 'target' || nodeId === from.node || createsCycle(s.edges, from.node, nodeId)) return []
  return of.ports.filter((p) => isWirePort(of.spec, p) && s.specs[BETWEEN[`${from.type}>${p.type}`]])
    .map((into) => ({ type: BETWEEN[`${from.type}>${into.type}`], title: s.specs[BETWEEN[`${from.type}>${into.type}`]].title, into }))
}

export function link(from: LinkFrom, nodeId: string, port: string) {
  useStore.getState().connect(from.side === 'source'
    ? { source: from.node, sourceHandle: from.handle, target: nodeId, targetHandle: port }
    : { source: nodeId, sourceHandle: port, target: from.node, targetHandle: from.handle })
}

/** Every card an input could be fed from, nearest first: [node, output port, its title]. */
export function sourcesFor(nodeId: string, port: PortSpec) {
  const s = useStore.getState()
  const from: LinkFrom = { node: nodeId, handle: port.name, side: 'target', type: port.type }
  const at = s.nodes.find((n) => n.id === nodeId)?.position ?? { x: 0, y: 0 }
  return s.nodes.filter((n) => n.type === 'engine').flatMap((n) => fitting(n.id, from).map((o) => ({
    node: n.id, port: o, title: s.specs[n.data.typeId]?.title ?? '', far: Math.hypot(n.position.x - at.x, n.position.y - at.y),
  }))).sort((a, b) => a.far - b.far)
}
