import { useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { LOAD_CASE, loadCases } from '../loadCases'
import { isFieldNode, useStore } from '../store'
import { isMissing, isWirePort, link, sourcesFor } from '../linking'
import { CATEGORY_COLORS, DISPLAYABLE, GROUP_PREFIX, TYPE_COLORS, changedFromDefault, portApplies, unitOf } from '../types'
import type { MenuEntry, PortSpec } from '../types'
import { NodeName, OPTIMIZERS, OptimizeBar, PlaceBar, PortEditor, fmtRange, ignoredByAuto } from './EngineNode'
import { PLACE_PORTS } from './Guides'
import { Icon } from './Icon'
import { BodyChip } from './PickLists'
import { ScrubLabel } from './PortInputs'
import { ViewportMenu } from './ViewportMenu'

const NUMERIC = ['number', 'scalar', 'int']
type Tab = 'settings' | 'links'

/** The selected node beside the 3D view: its settings on one tab, what it is connected to on the other, its action
 *  (Optimize, Place) and what it reports below. The cards in the graph stay small. Nothing while no card or several
 *  are selected (the graph's selection bar has what can be done with several). */
export function Inspector() {
  const id = useStore((s) => {
    const picked = s.nodes.filter((n) => n.selected && n.type === 'engine')
    return picked.length === 1 ? picked[0].id : null
  })
  return id ? <NodePanel key={id} id={id} /> : null
}

/** What the node reports, cut to two lines (a long result took the settings' room); a click shows all of it. */
function Said({ text, className }: { text: string; className: string }) {
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  const [cut, setCut] = useState(false)
  useLayoutEffect(() => { const el = box.current; if (el && !open) setCut(el.scrollHeight > el.clientHeight + 2) }, [text, open])
  return (
    <div className={`${className} said${open ? ' open' : ''}${cut ? ' cut' : ''}`} title={cut ? (open ? 'Show less' : 'Show all of it') : undefined}
      onClick={cut ? () => setOpen(!open) : undefined}><div className="said-text" ref={box}>{text}</div>{cut && <Icon name="chevron" size={14} />}</div>
  )
}

/** the tab stays as chosen from card to card */
let lastTab: Tab = 'settings'

function NodePanel({ id }: { id: string }) {
  const node = useStore((s) => s.nodes.find((n) => n.id === id))
  const spec = useStore((s) => (node ? s.specs[node.data.typeId] : undefined))
  const edges = useStore((s) => s.edges)
  const nodes = useStore((s) => s.nodes)
  const specs = useStore((s) => s.specs)
  const status = useStore((s) => s.status[id])
  const problems = useStore((s) => s.problems[id])
  const visible = useStore((s) => s.visible.includes(id))
  const editing = useStore((s) => !!s.editing)
  const inCase = useStore((s) => loadCases(s.nodes, s.edges).of[id])
  const [more, setMore] = useState(false)
  const [tab, setTab] = useState<Tab | null>(null)
  const [menu, setMenu] = useState<{ x: number; y: number; entries: MenuEntry[] } | null>(null)
  if (!node || !spec) return null
  const data = node.data

  const linked = Object.fromEntries(edges.filter((e) => e.target === id).map((e) => [e.targetHandle, e.source]))
  const valueOf = (name: string) => (linked[name] ? undefined : data.inputs[name] ?? spec.inputs.find((q) => q.name === name)?.default)
  const applying = spec.inputs.filter((p) => !p.hidden && (linked[p.name] || portApplies(p, valueOf)))
  const wires = applying.filter((p) => linked[p.name] || isWirePort(spec, p))
  // (a setting fed by a wire stays in its place among the settings too, saying where it comes from; a Math card's
  // inputs are both: a wire, or a number typed here)
  const settings = applying.filter((p) => !isWirePort(spec, p) || NUMERIC.includes(p.type))
  const feeds = edges.filter((e) => e.source === id)
  const missing = wires.filter((p) => isMissing(p, linked, data.inputs[p.name]))
  // a card that still needs a connection, or has no settings, opens on its connections
  const shown: Tab = tab ?? (missing.length || !settings.length ? 'links' : lastTab)
  const choose = (t: Tab) => { lastTab = t; setTab(t) }
  const tucked = (p: PortSpec) => !!p.advanced && !linked[p.name] && !changedFromDefault(p, data.inputs[p.name])

  /** the list of cards this input can be fed from, nearest first */
  const feedFrom = (p: PortSpec, at: HTMLElement) => {
    const r = at.getBoundingClientRect(), from = { node: id, handle: p.name, side: 'target' as const, type: p.type }
    const wire = edges.find((e) => e.target === id && e.targetHandle === p.name)
    const found = sourcesFor(id, p)
    setMenu({ x: r.left, y: r.bottom + 4, entries: [
      { kind: 'header', text: found.length ? `Feed ${p.label} from` : `No card here gives ${p.label} yet` },
      ...found.slice(0, 14).map((f): MenuEntry => ({ kind: 'item', label: f.title, hint: f.node,
        checked: linked[p.name] ? linked[p.name] === f.node : undefined, run: () => link(from, f.node, f.port.name) })),
      ...(wire ? [{ kind: 'separator' } as MenuEntry, { kind: 'item', label: 'Disconnect',
        run: () => useStore.getState().onEdgesChange([{ type: 'remove', id: wire.id }]) } as MenuEntry] : []),
    ] })
  }
  const source = (p: PortSpec) => (
    <>
      <button className="insp-link" title={`Go to ${linked[p.name]}`} onClick={() => useStore.getState().focusNode(linked[p.name])}>
        <i style={{ background: TYPE_COLORS[p.type] }} /><span>{linked[p.name]}</span></button>
      <button className="insp-change" title={`Feed ${p.label} from another card, or disconnect it`} onClick={(e) => feedFrom(p, e.currentTarget)}>
        <Icon name="chevron" size={14} /></button>
    </>
  )
  const set = (port: string, v: unknown) => useStore.getState().setInput(id, port, v)
  const row = (p: PortSpec) => {
    const ignored = ignoredByAuto(data, p.name)
    return (
      <div className={`insp-row${ignored ? ' ignored' : ''}`} key={p.name} title={ignored ? "Ignored: Auto takes this from X's range" : p.doc}>
        {NUMERIC.includes(p.type) && !p.choices && !p.switch && !linked[p.name] && !ignored
          ? <ScrubLabel label={p.label} value={data.inputs[p.name] ?? p.default} integer={p.type === 'int'} range={p.slider} onChange={(v) => set(p.name, v)} />
          : <span className="port-label">{p.label}</span>}
        {linked[p.name] ? source(p)
          : <>
              <PortEditor nodeId={id} typeId={data.typeId} port={p} value={data.inputs[p.name]} unit={unitOf(p, valueOf)} />
              {NUMERIC.includes(p.type) && !p.choices && !p.switch && p.name !== 'seed' && (
                <button className="insp-feed" title={`Feed ${p.label} from another card instead of typing it`}
                  onClick={(e) => feedFrom(p, e.currentTarget)}><Icon name="link" size={14} /></button>)}
            </>}
      </div>
    )
  }

  const group = data.typeId.startsWith(GROUP_PREFIX) ? data.typeId.slice(GROUP_PREFIX.length) : null
  const isField = isFieldNode(spec)
  const canShow = !editing && (isField || spec.outputs.some((o) => DISPLAYABLE.includes(o.type)))
  const error = status?.state === 'error' ? status.message : undefined
  const messages = [...(error ? [error] : []), ...(problems ?? []).filter((p) => p !== error)]
  const warnings = error ? [] : [...(status?.warnings ?? []), ...(status?.viewWarnings ?? [])]
  const deselect = () => useStore.getState().onNodesChange([{ type: 'select', id, selected: false }])
  return (
    <aside className="insp" style={{ ['--cat' as string]: CATEGORY_COLORS[spec.category] }}>
      <div className="insp-head" title={spec.doc}>
        <span className="enode-icon"><Icon name={spec.category} size={18} /></span>
        <div className="insp-names"><b>{group ?? spec.title}</b><NodeName id={id} /></div>
        {canShow && <button className={`eye ${visible ? 'shown' : ''}`} title={visible ? 'Hide in the 3D view' : isField
          ? 'Show this field in the 3D view (as a slice, or as colours on the bodies)' : 'Show in the 3D view'}
          onClick={() => useStore.getState().toggleVisible(id)}><Icon name="eye" /></button>}
        <button className="eye" title="Close (Esc over the graph, or click beside the cards)" onClick={deselect}><Icon name="close" /></button>
      </div>
      <div className="insp-tabs">
        <button className={shown === 'settings' ? 'on' : ''} disabled={!settings.length} onClick={() => choose('settings')}>Settings</button>
        <button className={shown === 'links' ? 'on' : ''} onClick={() => choose('links')}>Connections
          {missing.length > 0 ? <i className="needs" title={`Needs ${missing.map((p) => p.label).join(' and ')}`}>{missing.length} missing</i>
            : <i>{Object.keys(linked).length + feeds.length}</i>}</button>
      </div>
      <div className="insp-body">
        {messages.map((m, i) => <div className="enode-message" key={i}>{m}</div>)}
        {shown === 'settings' && (
          <>
            {settings.filter((p) => !tucked(p)).map(row)}
            {settings.some(tucked) && (
              <button className="insp-more" onClick={() => setMore((m) => !m)}>
                <Icon name="chevron" size={14} />{more ? 'Fewer settings' : `${settings.filter(tucked).length} more settings`}</button>
            )}
            {more && settings.filter(tucked).map(row)}
          </>
        )}
        {shown === 'links' && (
          <>
            {wires.length > 0 && <h4>Comes from</h4>}
            {wires.map((p) => (
              <div className="insp-row" key={p.name} title={p.doc}>
                <span className="port-label">{p.label}</span>
                {linked[p.name] ? source(p) : NUMERIC.includes(p.type) && !missing.includes(p)
                  ? <button className="insp-choose" onClick={(e) => feedFrom(p, e.currentTarget)}>{String(data.inputs[p.name] ?? p.default)} (typed)<Icon name="chevron" size={14} /></button>
                  : <button className={`insp-choose${missing.includes(p) ? ' needed' : ''}`} onClick={(e) => feedFrom(p, e.currentTarget)}>
                      {missing.includes(p) ? 'Choose a source' : 'Choose (optional)'}<Icon name="chevron" size={14} /></button>}
                {linked[p.name] && p.type === 'cad' && data.typeId !== 'input.pick_body' && <BodyChip nodeId={id} input={p.name} />}
              </div>
            ))}
            <h4>Goes to</h4>
            {!feeds.length && <span className="placeholder">Nothing yet. Pull a wire from the right side of its card.</span>}
            {feeds.length > 0 && (
              <div className="insp-feeds">{feeds.slice(0, 8).map((e) => (
                <button key={e.id} className="insp-link" title={`Go to ${e.target}`} onClick={() => useStore.getState().focusNode(e.target)}>
                  <span>{e.target}</span>
                  <em>{specs[nodes.find((n) => n.id === e.target)?.data.typeId ?? '']?.inputs.find((p) => p.name === e.targetHandle)?.label}</em></button>))}
                {feeds.length > 8 && <span className="placeholder">and {feeds.length - 8} more</span>}
              </div>
            )}
          </>
        )}
      </div>
      {(OPTIMIZERS[data.typeId] || PLACE_PORTS[data.typeId] || group || inCase || status?.note || status?.range || warnings.length > 0) && (
        <div className="insp-foot">
          {inCase && data.typeId !== LOAD_CASE && <div className="insp-case"><i style={{ background: inCase.color }} />In load case {inCase.name}</div>}
          {status?.range && <div className="insp-case" title="The values this output can take (Remap with Auto uses this)">Values {fmtRange(status.range)}</div>}
          {status?.note && status.state !== 'running' && <Said className="insp-note" text={status.note} />}
          {warnings.map(([text, level], i) => <Said className={`enode-warning ${level}`} key={i} text={text} />)}
          {OPTIMIZERS[data.typeId] && <OptimizeBar nodeId={id} typeId={data.typeId} />}
          {PLACE_PORTS[data.typeId] && <PlaceBar nodeId={id} typeId={data.typeId} />}
          {group && !editing && (
            <div className="enode-row optimize-row">
              <button className="optimize-btn" onClick={() => useStore.getState().editGroup(group)}>Open group</button>
              <button className="optimize-btn plain" onClick={() => useStore.getState().ungroup(id)}>Ungroup</button>
            </div>
          )}
        </div>
      )}
      {menu && createPortal(<ViewportMenu x={menu.x} y={menu.y} entries={menu.entries} onClose={() => setMenu(null)} />, document.body)}
    </aside>
  )
}
