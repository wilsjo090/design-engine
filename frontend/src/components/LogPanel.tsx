import { useEffect, useState } from 'react'
import { useStore } from '../store'
import { STAGE } from '../look'
import { Icon } from './Icon'

/** With small cards the last line folds to a button after this long, unless it is a warning or an error: the
 *  toolbar says how the run went, and the line lay over the cards. */
const QUIET = 5000

export function LogPanel() {
  const log = useStore((s) => s.log)
  const [open, setOpen] = useState(false)
  const last = log[log.length - 1]
  const [seen, setSeen] = useState<unknown>(null)
  const quiet = STAGE && !open && !!last && !['warning', 'error'].includes(last.level)
  useEffect(() => {
    if (!quiet) return
    const t = setTimeout(() => setSeen(last), QUIET)
    return () => clearTimeout(t)
  }, [quiet, last])
  if (log.length === 0) return null
  if (quiet && seen === last) {
    return <button className="log-panel log-button" title={`Show the log. Last: ${last.text}`} onClick={() => setOpen(true)}><Icon name="log" size={15} /></button>
  }
  const shown = open ? log.slice(-60) : log.slice(-1)
  return (
    <div className={`log-panel ${open ? 'open' : ''}`} onClick={() => setOpen((o) => !o)}
      title={open ? 'Click to collapse' : 'Click to show the full log'}>
      {shown.map((e, i) => (
        <div key={i} className={`log-line ${e.level}`}>
          <span className="log-time">{new Date(e.time).toLocaleTimeString()}</span>
          <span className="log-text">{e.text}</span>
        </div>
      ))}
    </div>
  )
}
