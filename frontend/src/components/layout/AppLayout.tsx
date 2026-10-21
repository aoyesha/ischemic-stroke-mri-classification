import { NavLink, Outlet } from 'react-router-dom'
import logo from '../../assets/logo.png'

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', end: true },
  { to: '/mri-analysis', label: 'MRI Analysis' },
  { to: '/predictions', label: 'Predictions' },
  { to: '/gradcam', label: 'Grad-CAM' },
  { to: '/upload', label: 'Upload Case' },
  { to: '/model-performance', label: 'Model Performance' },
  { to: '/dataset', label: 'Dataset' },
  { to: '/settings', label: 'Settings' },
] as const

export function AppLayout() {
  return (
    <div className="flex min-h-screen bg-app-bg text-on-surface">
      <aside className="flex w-70 flex-none flex-col bg-navy text-white">
        <div className="flex items-center gap-2 p-6">
          <img src={logo} alt="NeuroStroke AI" className="h-8 w-8" />
          <span className="font-semibold">IschemicAI</span>
        </div>
        <nav className="flex flex-1 flex-col gap-1 px-3">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={'end' in item ? item.end : false}
              className={({ isActive }) =>
                `rounded px-3 py-2 text-sm font-medium ${
                  isActive
                    ? 'bg-navy-tint border-l-2 border-medical-blue text-white'
                    : 'text-slate-300 hover:bg-navy-tint hover:text-white'
                }`
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
        <div className="flex items-center gap-2 border-t border-navy-tint p-4 text-xs text-slate-400">
          <span className="h-2 w-2 rounded-full bg-teal" />
          Model Status: Ready
        </div>
      </aside>
      <div className="flex flex-1 flex-col">
        <main className="flex-1 p-6">
          <Outlet />
        </main>
        <footer className="border-t border-stroke bg-surface px-6 py-4 text-xs text-on-surface-variant">
          Research material for thesis evaluation only. Not intended for clinical diagnostic use.
        </footer>
      </div>
    </div>
  )
}
