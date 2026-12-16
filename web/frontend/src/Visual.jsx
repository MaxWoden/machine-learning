import React from 'react'

const shapes = {
  chat: <path d="M20 14a3 3 0 0 1-3 3H9l-5 4V6a3 3 0 0 1 3-3h10a3 3 0 0 1 3 3z"/>,
  wave: <path d="M3 10v4m4-8v12m5-16v20m5-16v12m4-8v4"/>,
  photo: <><rect x="3" y="3" width="18" height="18" rx="4"/><circle cx="8.5" cy="8.5" r="1"/><path d="m4 17 5-5 3 3 4-5 5 6"/></>,
  avatar: <><rect x="3" y="3" width="18" height="18" rx="6"/><path d="M8 16c1-3 7-3 8 0"/><circle cx="12" cy="9" r="2.5"/></>,
  mushroom: <path d="M3 12a9 9 0 0 1 18 0c0 3-18 3-18 0zm7 2-.8 4.5a1 1 0 0 0 1 1.5h3.6a1 1 0 0 0 1-1.5L14 14"/>,
  plus: <path d="M12 5v14M5 12h14"/>, send: <path d="M12 19V5m-6 6 6-6 6 6"/>,
  arrow: <path d="M6 17 17 6m-9 0h9v9"/>, chevron: <path d="m9 6 6 6-6 6"/>,
  stack: <><path d="m3 8 9-5 9 5-9 5zM3 12l9 5 9-5M3 16l9 5 9-5"/></>,
  book: <><path d="M12 6C9 4 5 4 2.5 5v14c3-1 6-1 9.5 1 3-2 6.5-2 9.5-1V5c-3-1-6-1-9.5 1zm0 0v14"/></>,
  branches: <><circle cx="6" cy="5" r="2"/><circle cx="18" cy="7" r="2"/><circle cx="6" cy="19" r="2"/><path d="M6 7v10m0-3c8 0 12-1 12-5"/></>,
  bulb: <><path d="M9 17c0-3-3.5-3.5-3.5-8A6.5 6.5 0 0 1 18.5 9c0 4.5-3.5 5-3.5 8zM9.5 20h5"/></>,
  mic: <><rect x="9" y="2" width="6" height="13" rx="3"/><path d="M5 10v2a7 7 0 0 0 14 0v-2m-7 9v3m-4 0h8"/></>,
  stop: <rect x="6" y="6" width="12" height="12" rx="2"/>,
  history: <><path d="M3 9a9 9 0 1 1 1 9M3 4v5h5m4-3v6l4 2"/></>,
  trash: <><path d="M4 6h16M9 6V3h6v3m-9 0 1 15h10l1-15"/></>,
  menu: <path d="M3 5h18M3 12h18M3 19h18"/>, close: <path d="m6 6 12 12M18 6 6 18"/>,
  device: <><rect x="3" y="4" width="18" height="13" rx="2"/><path d="M2 20h20"/></>,
  attach: <path d="M8 13.5 15 6a2.5 2.5 0 0 1 3.5 3.5l-8 8a4.5 4.5 0 0 1-6.3-6.4l9-9"/>,
  panel: <><rect x="3" y="4" width="18" height="16" rx="3"/><path d="M9 4v16"/></>,
}
export function Icon({name, size=18}) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.55" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{shapes[name]}</svg>
}

// A twisted ribbon drawn as continuous copper filaments.
function filament(offset) {
  const points = []
  for (let i=0; i<=240; i++) {
    const t=i*Math.PI/120, a=2.2+1.15*Math.sin(t-.36)
    const radius=1.02+.17*Math.cos(3*t-.6)+offset*.41*Math.cos(a)
    const x=radius*Math.cos(t), y=radius*Math.sin(t)
    const z=.31*Math.sin(2*t+.45)+offset*.50*Math.sin(a)
    points.push((i?'L':'M')+(116+76*(x+.12*y)).toFixed(2)+' '+(83+64*(.68*y+.96*z-.23*x)).toFixed(2))
  }
  return points.join(' ')+'Z'
}
const filaments=Array.from({length:31},(_,i)=>filament(i/15-1))
export function Ribbon() {
  return <svg className="ribbon" viewBox="0 0 232 166" aria-hidden="true"><g fill="none" stroke="#ad5133" strokeWidth=".60">{filaments.map((d,i)=><path key={i} d={d}/>)}</g></svg>
}
