import { useEffect, useLayoutEffect, useState } from 'react'
import { flushSync } from 'react-dom'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { MODEL_CHANGED_EVENT } from '../../hooks/usePreferredModel'
import type { ModelName } from '../../lib/api'

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: 'dashboard', end: true },
  { to: '/mri-analysis', label: 'MRI Analysis', icon: 'mri' },
  { to: '/predictions', label: 'Predictions', icon: 'predictions' },
  { to: '/gradcam', label: 'Grad-CAM', icon: 'gradcam' },
  { to: '/upload', label: 'Upload Case', icon: 'upload' },
  { to: '/model-performance', label: 'Model Performance', icon: 'performance' },
  { to: '/dataset', label: 'Dataset', icon: 'dataset' },
  { to: '/settings', label: 'Settings', icon: 'settings' },
] as const

const MODEL_LABELS: Record<ModelName, string> = {
  baseline: 'Baseline CNN',
  attention: 'Attention-Gated 2D CNN',
}

const ICON_PATHS: Record<(typeof NAV_ITEMS)[number]['icon'], string> = {
  dashboard: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  mri: 'M4 3h16a1 1 0 0 1 1 1v16a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1zM12 6v12M6 12h12M8 8l8 8M16 8l-8 8',
  predictions: 'M4 19h16M6 15l4-5 3 2 5-7M18 5h-4M18 5v4',
  gradcam: 'M2 12s3.6-6 10-6 10 6 10 6-3.6 6-10 6S2 12 2 12zM12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z',
  upload: 'M12 16V4M8 8l4-4 4 4M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4',
  performance: 'M4 20V4M4 20h16M7 15l4-4 3 2 5-7',
  dataset: 'M3 7l9-4 9 4-9 4-9-4zM3 12l9 4 9-4M3 17l9 4 9-4',
  settings: 'M4 7h16M4 12h16M4 17h16M9 5v4M15 10v4M8 15v4',
}

function NavIcon({ name }: { name: (typeof NAV_ITEMS)[number]['icon'] }) {
  return (
    <svg aria-hidden="true" className="h-[18px] w-[18px] shrink-0" fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.5" viewBox="0 0 24 24">
      <path d={ICON_PATHS[name]} />
    </svg>
  )
}

function NavItem({ item }: { item: (typeof NAV_ITEMS)[number] }) {
  return (
    <NavLink
      to={item.to}
      end={'end' in item ? item.end : false}
      className={({ isActive }) => `flex h-10 shrink-0 items-center gap-3 rounded-xl border px-3 text-sm transition-colors md:shrink ${isActive ? 'nav-item-active font-medium' : 'nav-item-inactive border-transparent text-on-surface-variant'}`}
    >
      <NavIcon name={item.icon} />
      <span>{item.label}</span>
    </NavLink>
  )
}

export function AppLayout() {
  const location = useLocation()
  const [classifierNotice, setClassifierNotice] = useState<{ label: string; sequence: number }>()
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    try {
      const saved = window.localStorage.getItem('ischemicai-theme')
      if (saved === 'light' || saved === 'dark') return saved
    } catch {
      // The theme still works when browser storage is unavailable.
    }
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
  })

  useLayoutEffect(() => {
    document.documentElement.dataset.theme = theme
    try {
      window.localStorage.setItem('ischemicai-theme', theme)
    } catch {
      // Keep the selected theme for this session.
    }
  }, [theme])

  useEffect(() => {
    const onModelChanged = (event: Event) => {
      const model = (event as CustomEvent<ModelName>).detail
      setClassifierNotice((current) => ({ label: MODEL_LABELS[model], sequence: (current?.sequence ?? 0) + 1 }))
    }
    window.addEventListener(MODEL_CHANGED_EVENT, onModelChanged)
    return () => window.removeEventListener(MODEL_CHANGED_EVENT, onModelChanged)
  }, [])

  useEffect(() => {
    if (!classifierNotice) return
    const timeout = window.setTimeout(() => setClassifierNotice(undefined), 2700)
    return () => window.clearTimeout(timeout)
  }, [classifierNotice])

  function toggleTheme() {
    const nextTheme = theme === 'dark' ? 'light' : 'dark'
    const updateTheme = () => flushSync(() => setTheme(nextTheme))

    if (document.startViewTransition && !window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
      document.startViewTransition(updateTheme)
    } else {
      updateTheme()
    }
  }

  return (
    <div className="app-shell min-h-screen text-on-surface md:flex">
      <aside className="app-sidebar relative border-b border-stroke text-on-surface md:sticky md:top-0 md:flex md:h-screen md:w-64 md:flex-none md:flex-col md:border-b-0 md:border-r">
        <div className="px-5 py-5 md:py-7">
          <div>
            <p className="text-base font-semibold leading-5 tracking-tight">IschemicAI</p>
            <p className="mt-1 hidden text-xs text-on-surface-variant md:block">DWI research workspace</p>
          </div>
        </div>
        <nav aria-label="Primary navigation" className="flex gap-1 overflow-x-auto px-3 pb-3 md:block md:flex-1 md:overflow-y-auto md:px-4 md:pb-6">
          <p className="mb-2 mt-2 hidden px-3 text-xs text-on-surface-variant md:block">Workspace</p>
          <div className="flex gap-1 md:flex-col">{NAV_ITEMS.slice(0, 5).map((item) => <NavItem key={item.to} item={item} />)}</div>
          <p className="mb-2 mt-7 hidden px-3 text-xs text-on-surface-variant md:block">Research</p>
          <div className="flex gap-1 md:flex-col">{NAV_ITEMS.slice(5).map((item) => <NavItem key={item.to} item={item} />)}</div>
        </nav>
        <div className="absolute right-4 top-4 md:static md:border-t md:border-stroke md:px-5 md:py-4">
          <div className="flex items-center justify-between gap-3">
            <span className="hidden text-sm text-on-surface-variant md:inline">Appearance</span>
            <button
              aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              aria-pressed={theme === 'dark'}
              className="theme-switch"
              onClick={toggleTheme}
              type="button"
            >
              <span className="theme-switch-thumb">
                {theme === 'dark' ? <svg aria-hidden="true" className="h-5 w-5" fill="currentColor" viewBox="0 0 24 24"><path d="M20.7 15.4A8.7 8.7 0 0 1 8.6 3.3 8.8 8.8 0 1 0 20.7 15.4Z" /></svg> : <svg aria-hidden="true" className="h-5 w-5" fill="none" stroke="currentColor" strokeLinecap="round" strokeWidth="1.8" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4" /><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41" /></svg>}
              </span>
            </button>
          </div>
        </div>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <main className="app-content page-enter w-full min-w-0 flex-1 px-4 py-6 sm:px-6 sm:py-8" key={location.pathname}>
          <Outlet />
        </main>
        <footer className="border-t border-stroke px-4 py-4 text-xs text-on-surface-variant sm:px-6">
          Research material for thesis evaluation only. Not intended for clinical diagnostic use.
        </footer>
      </div>
      {classifierNotice && <div className="pointer-events-none fixed bottom-5 left-4 right-4 z-[80] flex justify-center">
        <div className="classifier-toast w-full max-w-[420px] border px-4 py-3.5 text-center text-sm font-medium" key={classifierNotice.sequence} role="status">
          Successfully changed classifier to: <strong>{classifierNotice.label}</strong>
        </div>
      </div>}
    </div>
  )
}
