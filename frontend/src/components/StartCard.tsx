import { useEffect, useState } from 'react'
import { api } from '../api'
import { useStore } from '../store'
import { Icon } from './Icon'
import { useBrowser } from './FileBrowser'
import { confirmDiscard, openRecipe } from './Toolbar'

const SHAPES: [string, string][] = [['implicit.box', 'Box'], ['implicit.ball', 'Ball'], ['implicit.bar', 'Bar'], ['implicit.pipe', 'Pipe']]

/** What an empty 3D view offers: a STEP file, a drawn shape or a saved recipe. Only while the graph has nothing to
 *  work on yet (a new recipe: its Import STEP has no file). */
export function StartCard() {
  const empty = useStore((s) => !s.editing && s.nodes.every((n) => n.type !== 'engine' || !n.data.typeId.match(/^(input\.import_step|implicit\.(box|ball|bar|pipe))$/)
    || (n.data.typeId === 'input.import_step' && !n.data.inputs.path)))
  const [recipes, setRecipes] = useState<{ name: string; path: string }[]>([])
  useEffect(() => { if (empty) api.recipes().then(setRecipes).catch(() => {}) }, [empty])
  if (!empty) return null

  const step = async () => {
    const path = await useBrowser.getState().open({ mode: 'open', exts: ['.step', '.stp'], title: 'Open the part (STEP)', initial: '' })
    if (!path) return
    const s = useStore.getState(), waiting = s.nodes.find((n) => n.data.typeId === 'input.import_step')
    if (waiting) s.setInput(waiting.id, 'path', path)
    else s.applyEdit({ add: [{ key: 'new', type: 'input.import_step', inputs: { path } }], select: ['new'], show: ['new'] }, 'Import STEP',
      { text: (ids) => `Added ${ids.new} reading ${path}` })
    useStore.getState().requestFit()
  }
  const shape = (type: string, name: string) => {
    // the shape takes the place of a new recipe's Import STEP, which would fail without a file, and of its Implicit Body
    const s = useStore.getState()
    const waiting = s.nodes.filter((n) => n.data.typeId === 'input.import_step' && !n.data.inputs.path).map((n) => n.id)
    const body = s.nodes.filter((n) => n.data.typeId === 'implicit.from_cad' && s.edges.some((e) => e.target === n.id && waiting.includes(e.source))).map((n) => n.id)
    const links = s.edges.filter((e) => body.includes(e.source)).map((e) => ({ from: 'new', port: 'out', to: e.target, input: e.targetHandle! }))
    const ids = s.applyEdit({ add: [{ key: 'new', type, inputs: {}, near: body[0], place: 'after' }], links, remove: [...waiting, ...body], select: ['new'], show: ['new'] },
      name, { text: (made) => `Added ${made.new}` })
    if (ids && links.length) useStore.getState().tidy([])
    useStore.getState().requestFit()
  }
  return (
    <div className="start-card">
      <b>Start with a part</b>
      <button className="start-main" onClick={step}><Icon name="open" />Open a STEP file</button>
      <div className="start-row"><span>Or draw</span>
        {SHAPES.map(([type, name]) => <button key={type} onClick={() => shape(type, name)}>{name}</button>)}</div>
      {recipes.length > 0 && (
        <label className="start-row"><span>Or open a recipe</span>
          <select value="" onChange={(e) => { if (e.target.value && confirmDiscard()) openRecipe(e.target.value) }}>
            <option value="">Choose…</option>
            {recipes.map((r) => <option key={r.path} value={r.path}>{r.name}</option>)}
          </select></label>
      )}
    </div>
  )
}
