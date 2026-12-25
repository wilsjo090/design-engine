import { STAGE } from '../look'
import type { ReactNode } from 'react'

/** One set of line icons, drawn on 24 x 24. */
const P: Record<string, ReactNode> = {
  // files and runs
  new: <><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z" /><path d="M14 3v5h5M12 12v6M9 15h6" /></>,
  open: <path d="M3 7a2 2 0 0 1 2-2h4l2 2.5h8a2 2 0 0 1 2 2V17a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />,
  save: <><path d="M5 3h11l5 5v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z" /><path d="M7 3v5h8V3M7 21v-7h10v7" /></>,
  saveas: <><path d="M5 3h11l5 5v4M3 5v14a2 2 0 0 0 2 2h5M7 3v5h8V3" /><path d="M14 21l.6-2.8L20 12.8l2 2-5.4 5.4z" /></>,
  plus: <path d="M12 5v14M5 12h14" />,
  play: <path d="M8 5.5v13l10.5-6.5z" fill="currentColor" />,
  stop: <rect x="7" y="7" width="10" height="10" rx="1.5" fill="currentColor" />,
  export: <><path d="M12 15V4M8 8l4-4 4 4" /><path d="M4 14v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4" /></>,
  link: <path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1M14 10a4 4 0 0 0-5.7 0l-3 3A4 4 0 0 0 11 18.700l1-1" />,
  log: <path d="M5 7h14M5 12h14M5 17h8" />,
  chevron: <path d="M7 10l5 5 5-5" />,
  chip: <><rect x="7" y="7" width="10" height="10" rx="1.5" /><path d="M10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4" /></>,
  find: <><circle cx="11" cy="11" r="6.5" /><path d="M16 16l4.5 4.5" /></>,
  tidy: <><rect x="3" y="4" width="6" height="5" rx="1" /><rect x="15" y="4" width="6" height="5" rx="1" /><rect x="15" y="15" width="6" height="5" rx="1" /><path d="M9 6.5h6M12 6.5v11h3" /></>,
  sliders: <><path d="M4 7h9M19 7h1M4 17h1M11 17h9" /><circle cx="16" cy="7" r="2.6" /><circle cx="8" cy="17" r="2.6" /></>,
  eye: <><path d="M2 12s3.6-6.5 10-6.5S22 12 22 12s-3.6 6.5-10 6.5S2 12 2 12z" /><circle cx="12" cy="12" r="3" /></>,
  close: <path d="M6 6l12 12M18 6L6 18" />,
  // 3D view
  fit: <><path d="M4 9V5a1 1 0 0 1 1-1h4M15 4h4a1 1 0 0 1 1 1v4M20 15v4a1 1 0 0 1-1 1h-4M9 20H5a1 1 0 0 1-1-1v-4" /><rect x="9" y="9" width="6" height="6" rx="1" /></>,
  wire: <><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z" /><path d="M12 3v18M4 7.5l16 9M20 7.5l-16 9" /></>,
  edges: <><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z" /><path d="M12 12v9M12 12l8-4.5M12 12L4 7.5" /></>,
  section: <><path d="M4 8l8-4.5L20 8v8l-8 4.5L4 16z" strokeDasharray="2.5 2.5" /><path d="M8 5.8v12.5L16 14V1.8z" fill="currentColor" fillOpacity=".25" /></>,
  keep: <><rect x="8" y="8" width="12" height="12" rx="2" /><path d="M4 15V6a2 2 0 0 1 2-2h9" /></>,
  check: <><path d="M12 3l7.5 3v5.5c0 4.5-3.2 7.8-7.5 9.5-4.300-1.700-7.500-5-7.500-9.500V6z" /><path d="M8.800 12l2.200 2.200 4.200-4.400" /></>,
  loads: <><path d="M12 3v11M8 10l4 4 4-4" /><path d="M4 18h16M6 18l-2 3M11 18l-2 3M16 18l-2 3M20 18l-1.500 3" /></>,
  bars: <><path d="M5 19L12 5l7 14zM8.500 12h7" /><circle cx="12" cy="5" r="1.600" fill="currentColor" /><circle cx="5" cy="19" r="1.600" fill="currentColor" /><circle cx="19" cy="19" r="1.600" fill="currentColor" /></>,
  measure: <><path d="M3.500 15.500l12-12 5 5-12 12z" /><path d="M7 12l2 2M10 9l2.500 2.500M13 6l2 2" /></>,
  texture: <><path d="M3 8c3-4 6 4 9 0s6 4 9 0M3 13c3-4 6 4 9 0s6 4 9 0M3 18c3-4 6 4 9 0s6 4 9 0" /></>,
  lattice: <><path d="M4 4h16v16H4zM4 12h16M12 4v16M4 4l16 16M20 4L4 20" /></>,
  analyse: <><path d="M4 17a8 8 0 1 1 16 0" /><path d="M12 17l4-6" /><circle cx="12" cy="17" r="1.500" fill="currentColor" /></>,
  help: <><circle cx="12" cy="12" r="9" /><path d="M9.500 9.500a2.500 2.500 0 1 1 3.500 2.300c-.700.300-1 .800-1 1.700M12 16.800v.100" /></>,
  // node categories
  All: <><rect x="4" y="4" width="6.500" height="6.500" rx="1.500" /><rect x="13.500" y="4" width="6.500" height="6.500" rx="1.500" /><rect x="4" y="13.500" width="6.500" height="6.500" rx="1.500" /><rect x="13.500" y="13.500" width="6.500" height="6.500" rx="1.500" /></>,
  Inputs: <><path d="M12 4v11M8 11l4 4 4-4" /><path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" /></>,
  Transform: <><path d="M12 3v18M3 12h18M12 3l-2.500 2.500M12 3l2.500 2.500M12 21l-2.500-2.500M12 21l2.500-2.500M3 12l2.500-2.500M3 12l2.500 2.500M21 12l-2.500-2.500M21 12l-2.500 2.500" /></>,
  Fields: <path d="M3 12c2.200-7 4.500-7 6.800 0s4.500 7 6.800 0c1-3 2-4.700 3.400-5.200" />,
  Patterns: <><circle cx="6" cy="6" r="2" /><circle cx="18" cy="6" r="2" /><circle cx="12" cy="12" r="2" /><circle cx="6" cy="18" r="2" /><circle cx="18" cy="18" r="2" /></>,
  Math: <path d="M18 6V4H6l7 8-7 8h12v-2" />,
  Implicit: <><circle cx="12" cy="12" r="8.500" /><path d="M12 3.500a8.500 8.500 0 0 1 0 17z" fill="currentColor" /></>,
  Lattice: <path d="M4 4h16v16H4zM4 12h16M12 4v16" />,
  Mesh: <><path d="M12 4L3.500 19h17z" /><path d="M7.700 11.500h8.600L12 19z" /></>,
  Simulation: <path d="M3 12h4l3-8 4 16 3-8h4" />,
  Output: <><path d="M12 15V4M8 8l4-4 4 4" /><path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" /></>,
  Groups: <><rect x="3.500" y="3.500" width="17" height="17" rx="2.500" strokeDasharray="3 2.500" /><rect x="8" y="8" width="8" height="8" rx="1.500" /></>,
  Presets: <path d="M12 3.500l2.600 5.400 5.900.8-4.300 4.100 1 5.900L12 16.900l-5.200 2.800 1-5.900L3.500 9.700l5.900-.800z" />,
}

export function Icon({ name, size = 16 }: { name: string; size?: number }) {
  return (
    <svg className="ico" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden>{P[name] ?? <circle cx="12" cy="12" r="4" />}</svg>
  )
}

/** A tool's button: its icon, and its name where the look shows names (CSS). */
export function ToolLabel({ icon, text }: { icon: string; text: string }) {
  if (!STAGE) return <>{text}</>
  return <><Icon name={icon} /><span className="tool-name">{text}</span></>
}
