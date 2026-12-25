import type { Recipe } from './types'

/** The editor's look, read once as the page loads. Stage: the part fills the window, the graph lies in a sheet over it
 *  with small cards, and the selected card's settings are in a panel (stage.css over styles.css). Classic: the graph and
 *  the 3D view side by side, every setting on its card (styles.css alone). The graph's View menu switches
 *  (Toolbar.switchLook); kept in localStorage `look`; ?look=classic or ?look=stage asks for one visit. */
const KEY = 'look', CARRY = 'carriedRecipe'
const kept = () => { try { return localStorage.getItem(KEY) } catch { return null } }
export const STAGE = (new URLSearchParams(location.search).get('look') ?? kept() ?? 'stage') !== 'classic'
if (STAGE) document.documentElement.dataset.stage = ''

/** What the 3D view and the graph's dots are drawn in (Stage's background is in stage.css). */
export const VIEW = STAGE
  ? { cell: '#2b3a48', section: '#3a4d5e', mesh: '#cfdae4', implicit: '#cfdae4', ground: '#27323d', ambient: 1.2, sun: 2.0, dots: '#ffffff1c' }
  : { cell: '#34373d', section: '#454951', mesh: '#c9ced6', implicit: '#86d6c9', ground: '#3a3d44', ambient: 1.2, sun: 1.8, dots: '#3a3d44' }

/** The recipe that was open when the look was switched, with whether it had unsaved changes (else null). */
export interface Carried { recipe: Recipe; path: string | null; dirty: boolean }
export const CARRIED: Carried | null = (() => {
  try {
    const text = sessionStorage.getItem(CARRY)
    sessionStorage.removeItem(CARRY)
    return text ? JSON.parse(text) as Carried : null
  } catch { return null }
})()

let switching = false
/** The page is loading again with the other look: nothing is lost, so leaving it needs no question. */
export const isSwitching = () => switching

/** Loads the page again with the other look and `open` in it; false when nothing can be kept over the reload. */
export function changeLook(open: Carried) {
  try {
    sessionStorage.setItem(CARRY, JSON.stringify(open))
    localStorage.setItem(KEY, STAGE ? 'classic' : 'stage')
  } catch { return false }
  switching = true
  location.replace(location.pathname)
  return true
}
