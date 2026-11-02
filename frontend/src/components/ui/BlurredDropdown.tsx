import { useEffect, useId, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

export type DropdownOption = {
  value: string
  label: string
  detail?: string
}

type BlurredDropdownProps = {
  ariaLabel: string
  value: string
  options: DropdownOption[]
  onChange: (value: string) => void
  disabled?: boolean
  searchable?: boolean
  placeholder?: string
  className?: string
  menuLabel?: string
}

type MenuPosition = {
  left: number
  top: number
  width: number
  maxHeight: number
}

export function BlurredDropdown({
  ariaLabel,
  value,
  options,
  onChange,
  disabled = false,
  searchable = false,
  placeholder = 'Select an option',
  className = '',
  menuLabel = `${ariaLabel} options`,
}: BlurredDropdownProps) {
  const id = useId()
  const controlRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const buttonRef = useRef<HTMLButtonElement>(null)
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [isFiltering, setIsFiltering] = useState(false)
  const [activeIndex, setActiveIndex] = useState(0)
  const [position, setPosition] = useState<MenuPosition>()
  const selected = options.find((option) => option.value === value)
  const selectedText = selected ? `${selected.label}${selected.detail ? ` · ${selected.detail}` : ''}` : ''
  const matches = searchable && isFiltering
    ? options.filter((option) => `${option.label} ${option.detail ?? ''}`.toLowerCase().includes(query.trim().toLowerCase()))
    : options

  useEffect(() => {
    if (!open) {
      setQuery(selectedText)
      setIsFiltering(false)
    }
  }, [open, selectedText])

  useEffect(() => {
    if (open && searchable && !isFiltering) inputRef.current?.select()
  }, [open, searchable, isFiltering])

  useEffect(() => {
    if (!open) return

    function updatePosition() {
      const rect = controlRef.current?.getBoundingClientRect()
      if (!rect) return
      const below = window.innerHeight - rect.bottom - 16
      const above = rect.top - 16
      const placeAbove = below < 220 && above > below
      const maxHeight = Math.min(288, Math.max(120, (placeAbove ? above : below) - 8))
      setPosition({
        left: Math.max(8, Math.min(rect.left, window.innerWidth - rect.width - 8)),
        top: placeAbove ? Math.max(8, rect.top - maxHeight - 8) : rect.bottom + 8,
        width: Math.min(rect.width, window.innerWidth - 16),
        maxHeight,
      })
    }

    updatePosition()
    window.addEventListener('resize', updatePosition)
    window.addEventListener('scroll', updatePosition, true)
    return () => {
      window.removeEventListener('resize', updatePosition)
      window.removeEventListener('scroll', updatePosition, true)
    }
  }, [open])

  function showAll() {
    if (disabled) return
    setQuery(selectedText)
    setIsFiltering(false)
    setActiveIndex(0)
    setOpen(true)
    if (searchable) inputRef.current?.focus()
  }

  function choose(option: DropdownOption) {
    onChange(option.value)
    setQuery(`${option.label}${option.detail ? ` · ${option.detail}` : ''}`)
    setIsFiltering(false)
    setOpen(false)
  }

  function onKeyDown(event: React.KeyboardEvent) {
    if (searchable && !isFiltering && event.key.length === 1 && !event.altKey && !event.ctrlKey && !event.metaKey) {
      event.preventDefault()
      setQuery(event.key)
      setIsFiltering(true)
      setActiveIndex(0)
      setOpen(true)
      return
    }
    if (searchable && !isFiltering && (event.key === 'Backspace' || event.key === 'Delete')) {
      event.preventDefault()
      setQuery('')
      setIsFiltering(true)
      setActiveIndex(0)
      return
    }
    if (event.key === 'Escape') {
      setOpen(false)
      return
    }
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault()
      if (!open) setOpen(true)
      if (matches.length) {
        const step = event.key === 'ArrowDown' ? 1 : -1
        setActiveIndex((index) => (index + step + matches.length) % matches.length)
      }
      return
    }
    if (event.key === 'Enter' && open && matches[activeIndex]) {
      event.preventDefault()
      choose(matches[activeIndex])
    }
  }

  return (
    <div className={`relative min-w-0 ${open ? 'z-[60]' : ''} ${className}`} ref={controlRef}>
      {searchable ? (
        <div className="flex h-11 items-center rounded-lg border border-outline-variant bg-surface transition focus-within:border-secondary focus-within:ring-2 focus-within:ring-secondary/15">
          <input
            aria-activedescendant={open && matches[activeIndex] ? `${id}-option-${activeIndex}` : undefined}
            aria-autocomplete="list"
            aria-controls={`${id}-listbox`}
            aria-expanded={open}
            aria-label={ariaLabel}
            autoComplete="off"
            className="blurred-dropdown-search min-w-0 flex-1 bg-transparent pl-3 pr-2 font-mono text-sm font-normal outline-none placeholder:font-sans"
            disabled={disabled}
            onChange={(event) => { setQuery(event.target.value); setIsFiltering(true); setActiveIndex(0); setOpen(true) }}
            onFocus={(event) => {
              if (!open) {
                setIsFiltering(false)
                setActiveIndex(0)
                event.target.select()
              }
              setOpen(true)
            }}
            onKeyDown={onKeyDown}
            placeholder={placeholder}
            ref={inputRef}
            role="combobox"
            type="text"
            value={query}
          />
          {query && <button aria-label="Clear search" className="flex h-8 w-8 flex-none items-center justify-center rounded-lg text-lg font-normal text-on-surface-variant hover:bg-row-hover hover:text-on-surface" onClick={() => { setQuery(''); setIsFiltering(true); setActiveIndex(0); setOpen(true); inputRef.current?.focus() }} type="button">×</button>}
          <button aria-label={open ? 'Close case list' : 'Show case list'} aria-expanded={open} className="flex h-8 w-8 flex-none items-center justify-center rounded-lg text-on-surface-variant hover:bg-row-hover hover:text-on-surface" disabled={disabled} onClick={() => open ? setOpen(false) : showAll()} type="button">
            <svg aria-hidden="true" className={`h-4 w-4 transition-transform ${open ? 'rotate-180' : ''}`} fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" viewBox="0 0 24 24"><path d="m6 9 6 6 6-6" /></svg>
          </button>
        </div>
      ) : (
        <button
          aria-controls={`${id}-listbox`}
          aria-expanded={open}
          aria-label={ariaLabel}
          className="flex h-11 w-full min-w-0 items-center justify-between gap-3 rounded-lg border border-outline-variant bg-surface px-3 text-left text-sm font-normal text-on-surface transition hover:bg-row-hover focus:outline-none focus:ring-2 focus:ring-secondary/15 disabled:opacity-50"
          disabled={disabled}
          onClick={() => open ? setOpen(false) : showAll()}
          onKeyDown={onKeyDown}
          ref={buttonRef}
          role="combobox"
          type="button"
        >
          <span className="min-w-0 truncate">{selected?.label ?? placeholder}</span>
          <svg aria-hidden="true" className={`h-4 w-4 flex-none text-on-surface-variant transition-transform ${open ? 'rotate-180' : ''}`} fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" viewBox="0 0 24 24"><path d="m6 9 6 6 6-6" /></svg>
        </button>
      )}
      {open && createPortal(
        <>
          <button aria-label="Dismiss dropdown" className="case-picker-backdrop fixed inset-0 z-[59] cursor-default" onClick={() => setOpen(false)} tabIndex={-1} type="button" />
          {position && <div aria-label={menuLabel} className="fixed z-[61] overflow-hidden rounded-xl border border-stroke bg-surface shadow-lg" id={`${id}-listbox`} role="listbox" style={{ left: position.left, top: position.top, width: position.width }}>
            {searchable && <div className="border-b border-stroke bg-table-header px-3 py-2 text-xs font-medium text-on-surface-variant">{matches.length} {matches.length === 1 ? 'case' : 'cases'} available</div>}
            <div className="case-list-scroll overflow-y-auto p-1.5" style={{ maxHeight: position.maxHeight }}>
              {matches.length ? matches.map((option, index) => (
                <button
                  aria-selected={option.value === value}
                  className={`flex w-full items-center justify-between gap-3 rounded-lg px-3 py-2.5 text-left text-sm transition-colors ${index === activeIndex ? 'bg-row-hover text-on-surface' : 'text-on-surface hover:bg-row-hover'}`}
                  id={`${id}-option-${index}`}
                  key={option.value}
                  onClick={() => choose(option)}
                  onMouseEnter={() => setActiveIndex(index)}
                  role="option"
                  type="button"
                >
                  <span className={`min-w-0 truncate ${searchable ? 'font-mono' : ''}`}>{option.label}</span>
                  {option.detail && <span className="flex-none text-xs text-on-surface-variant">{option.detail}{option.value === value ? ' · Current' : ''}</span>}
                </button>
              )) : <p className="px-3 py-4 text-sm text-on-surface-variant">No matching options.</p>}
            </div>
          </div>}
        </>,
        document.body,
      )}
    </div>
  )
}
