import { useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { BlurredDropdown } from '../components/ui/BlurredDropdown'
import type { ModelName } from '../lib/api'
import { useDatasetSummary } from '../hooks/useDatasetSummary'
import { useGradCam } from '../hooks/useGradCam'
import { usePredict } from '../hooks/usePredict'
import { useSubjects } from '../hooks/useSubjects'
import { useSubjectSlices } from '../hooks/useSubjectSlices'
import { usePreferredModel } from '../hooks/usePreferredModel'

const IMAGE_DATA_PREFIX = 'data:image/png;base64,'
type ViewerFrame = { key: string; subjectId: string; sliceIndex: number; src: string }

function SliceArrow({ direction }: { direction: 'previous' | 'next' }) {
  return <svg aria-hidden="true" className="h-5 w-5" fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" viewBox="0 0 24 24"><path d={direction === 'previous' ? 'm15 18-6-6 6-6' : 'm9 18 6-6-6-6'} /></svg>
}

export function MriAnalysis() {
  const [selectedSubjectId, setSelectedSubjectId] = useState<string>()
  const [searchValue, setSearchValue] = useState('')
  const [isCaseFiltering, setIsCaseFiltering] = useState(false)
  const [isCaseListOpen, setIsCaseListOpen] = useState(false)
  const [activeCaseIndex, setActiveCaseIndex] = useState(0)
  const [selectedSliceIndex, setSelectedSliceIndex] = useState<number>()
  const [model, setModel] = usePreferredModel()
  const [zoom, setZoom] = useState(1)
  const [offset, setOffset] = useState({ x: 0, y: 0 })
  const [visibleFrame, setVisibleFrame] = useState<ViewerFrame>()
  const [previousFrame, setPreviousFrame] = useState<ViewerFrame>()
  const dragStart = useRef<{ x: number; y: number } | undefined>(undefined)
  const caseSearchRef = useRef<HTMLInputElement>(null)
  const caseOptionRefs = useRef<Array<HTMLButtonElement | null>>([])

  const subjectsQuery = useSubjects()
  const slicesQuery = useSubjectSlices(selectedSubjectId)
  const predictionQuery = usePredict(selectedSubjectId, selectedSliceIndex, model)
  const gradCamQuery = useGradCam(selectedSubjectId, selectedSliceIndex, model)
  const summaryQuery = useDatasetSummary()
  const subjects = useMemo(() => subjectsQuery.data ?? [], [subjectsQuery.data])
  const filteredSubjects = useMemo(() => isCaseFiltering ? subjects.filter((subject) => subject.subject_id.toLowerCase().includes(searchValue.trim().toLowerCase())) : subjects, [isCaseFiltering, searchValue, subjects])
  const slices = useMemo(() => slicesQuery.data ?? [], [slicesQuery.data])
  const selectedSlicePosition = useMemo(() => slices.findIndex((slice) => slice.slice_index === selectedSliceIndex), [selectedSliceIndex, slices])
  const selectedSlice = selectedSlicePosition >= 0 ? slices[selectedSlicePosition] : undefined
  const sliceProgress = slices.length > 1 && selectedSlicePosition >= 0 ? (selectedSlicePosition / (slices.length - 1)) * 100 : 0
  const prediction = predictionQuery.data
  const activeThreshold = prediction?.f1_optimized_threshold
  const lesionPresent = prediction?.predicted_label_f1_optimized === 1
  const checkpoint = summaryQuery.data?.checkpoints[model]
  const isPredicting = predictionQuery.isLoading || predictionQuery.isFetching
  const frameKey = `${selectedSubjectId}:${selectedSliceIndex}:${model}`
  const currentFrame = visibleFrame?.subjectId === selectedSubjectId ? visibleFrame : undefined
  const fadingFrame = previousFrame?.subjectId === selectedSubjectId ? previousFrame : undefined
  const waitingForFrame = selectedSliceIndex !== undefined && currentFrame?.key !== frameKey

  useEffect(() => {
    const imageData = gradCamQuery.data?.original_image_png
    if (!imageData || !selectedSubjectId || selectedSliceIndex === undefined || visibleFrame?.key === frameKey) return

    let cancelled = false
    const nextFrame: ViewerFrame = {
      key: frameKey,
      subjectId: selectedSubjectId,
      sliceIndex: selectedSliceIndex,
      src: `${IMAGE_DATA_PREFIX}${imageData}`,
    }
    const image = new Image()
    image.src = nextFrame.src
    const showFrame = () => {
      if (cancelled) return
      setPreviousFrame(visibleFrame)
      setVisibleFrame(nextFrame)
    }
    if (image.decode) void image.decode().catch(() => {}).then(showFrame)
    else showFrame()
    return () => { cancelled = true }
  }, [frameKey, gradCamQuery.data?.original_image_png, selectedSliceIndex, selectedSubjectId, visibleFrame])

  useEffect(() => {
    const firstSubject = subjects[0]
    if (selectedSubjectId || !firstSubject) return
    setSelectedSubjectId(firstSubject.subject_id)
    setSearchValue(firstSubject.subject_id)
  }, [selectedSubjectId, subjects])

  useEffect(() => {
    const initialSlice = slices[Math.floor(slices.length / 2)]
    if (!initialSlice) { setSelectedSliceIndex(undefined); return }
    if (!slices.some((slice) => slice.slice_index === selectedSliceIndex)) setSelectedSliceIndex(initialSlice.slice_index)
  }, [selectedSliceIndex, slices])

  useEffect(() => { setZoom(1); setOffset({ x: 0, y: 0 }) }, [selectedSubjectId, selectedSliceIndex])

  useEffect(() => {
    if (isCaseListOpen) caseOptionRefs.current[activeCaseIndex]?.scrollIntoView?.({ block: 'nearest' })
  }, [activeCaseIndex, isCaseListOpen])

  const selectSubject = (subjectId: string) => {
    setSelectedSubjectId(subjectId)
    setSearchValue(subjectId)
    setIsCaseFiltering(false)
    setIsCaseListOpen(false)
  }
  const resetView = () => { setZoom(1); setOffset({ x: 0, y: 0 }) }
  const goToSlicePosition = (position: number) => {
    const slice = slices[position]
    if (slice) setSelectedSliceIndex(slice.slice_index)
  }
  const canGoPrevious = selectedSlicePosition > 0
  const canGoNext = selectedSlicePosition >= 0 && selectedSlicePosition < slices.length - 1

  return (
    <div className="mx-auto max-w-[1440px] space-y-6 pb-4">
      {isCaseListOpen && createPortal(<button aria-label="Dismiss case list" className="case-picker-backdrop fixed inset-0 z-20 cursor-default" onClick={() => setIsCaseListOpen(false)} tabIndex={-1} type="button" />, document.body)}
      <header className="border-b border-stroke pb-5">
        <div><p className="text-xs font-semibold normal-case tracking-normal text-secondary">Live case explorer</p><h1 className="mt-1 text-3xl font-semibold tracking-normal text-on-surface">MRI Analysis</h1><p className="mt-1 text-sm text-on-surface-variant">Review a DWI slice and its attention-model prediction.</p></div>
      </header>

      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_360px]">
        <div className="space-y-6">
          <section className="glass-panel rounded-md border border-stroke bg-surface p-5 shadow-sm">
            <div className="mb-5 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between"><div><h2 className="text-xl font-semibold tracking-normal">Case Selection</h2><p className="mt-1 text-sm text-on-surface-variant">Select a case from the available ISLES-2022 subjects.</p></div><span className="font-mono text-xs text-on-surface-variant">Model input: DWI</span></div>
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="min-w-0 text-sm font-semibold text-on-surface sm:col-span-2">
                <label className="block" htmlFor="case-search">Search case</label>
                <div className={`relative mt-2 ${isCaseListOpen ? 'z-30' : ''}`} onBlur={(event) => {
                  if (!event.currentTarget.contains(event.relatedTarget)) setIsCaseListOpen(false)
                }}>
                  <div className="flex h-11 items-center rounded border border-outline-variant bg-surface transition focus-within:border-secondary focus-within:ring-2 focus-within:ring-secondary/15">
                    <input
                      aria-activedescendant={isCaseListOpen && filteredSubjects.length ? `case-option-${activeCaseIndex}` : undefined}
                      aria-autocomplete="list"
                      aria-controls="case-options"
                      aria-expanded={isCaseListOpen}
                      aria-label="Select case"
                      autoComplete="off"
                      className="min-w-0 flex-1 bg-transparent pl-3 pr-2 font-mono text-sm font-normal outline-none placeholder:font-sans"
                      disabled={subjectsQuery.isLoading || subjectsQuery.isError}
                      id="case-search"
                      onChange={(event) => { setSearchValue(event.target.value); setIsCaseFiltering(true); setActiveCaseIndex(0); setIsCaseListOpen(true) }}
                      onFocus={(event) => { if (!isCaseListOpen) setIsCaseFiltering(false); event.target.select(); setIsCaseListOpen(true) }}
                      onKeyDown={(event) => {
                        if (!isCaseFiltering && event.key.length === 1 && !event.altKey && !event.ctrlKey && !event.metaKey) {
                          event.preventDefault()
                          setSearchValue(event.key)
                          setIsCaseFiltering(true)
                          setActiveCaseIndex(0)
                          return
                        }
                        if (!isCaseFiltering && (event.key === 'Backspace' || event.key === 'Delete')) {
                          event.preventDefault()
                          setSearchValue('')
                          setIsCaseFiltering(true)
                          setActiveCaseIndex(0)
                          return
                        }
                        if (event.key === 'Escape') { setIsCaseListOpen(false); return }
                        if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
                          event.preventDefault()
                          setIsCaseListOpen(true)
                          if (filteredSubjects.length) setActiveCaseIndex((index) => (index + (event.key === 'ArrowDown' ? 1 : -1) + filteredSubjects.length) % filteredSubjects.length)
                        }
                        if (event.key === 'Enter' && isCaseListOpen && filteredSubjects[activeCaseIndex]) {
                          event.preventDefault()
                          selectSubject(filteredSubjects[activeCaseIndex].subject_id)
                        }
                      }}
                      placeholder="Search subject ID"
                      ref={caseSearchRef}
                      role="combobox"
                      type="text"
                      value={searchValue}
                    />
                    {searchValue && <button aria-label="Clear search" className="flex h-8 w-8 flex-none items-center justify-center rounded-lg text-lg font-normal text-on-surface-variant hover:bg-row-hover hover:text-on-surface" onClick={() => { setSearchValue(''); setIsCaseFiltering(false); setActiveCaseIndex(0); setIsCaseListOpen(true); caseSearchRef.current?.focus() }} type="button">×</button>}
                    <button aria-label={isCaseListOpen ? 'Close case list' : 'Show case list'} aria-expanded={isCaseListOpen} className="flex h-8 w-8 flex-none items-center justify-center rounded-lg text-on-surface-variant hover:bg-row-hover hover:text-on-surface" disabled={subjectsQuery.isLoading || subjectsQuery.isError} onClick={() => { if (!isCaseListOpen) { setIsCaseFiltering(false); setActiveCaseIndex(Math.max(0, subjects.findIndex((subject) => subject.subject_id === selectedSubjectId))) } setIsCaseListOpen(!isCaseListOpen) }} type="button"><svg aria-hidden="true" className={`h-4 w-4 transition-transform ${isCaseListOpen ? 'rotate-180' : ''}`} fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" viewBox="0 0 24 24"><path d="m6 9 6 6 6-6" /></svg></button>
                  </div>
                  {isCaseListOpen && !subjectsQuery.isLoading && !subjectsQuery.isError && <div className="absolute left-0 right-0 top-full z-30 mt-2 overflow-hidden rounded-xl border border-stroke bg-surface shadow-lg" id="case-options" role="listbox" aria-label="Available cases">
                    <div className="border-b border-stroke bg-table-header px-3 py-2 text-xs font-medium text-on-surface-variant">{filteredSubjects.length} {filteredSubjects.length === 1 ? 'case' : 'cases'} available</div>
                    <div className="case-list-scroll max-h-60 overflow-y-auto p-1.5">
                      {filteredSubjects.length ? filteredSubjects.map((subject, index) => <button
                        aria-selected={subject.subject_id === selectedSubjectId}
                        className={`flex w-full items-center justify-between gap-3 rounded-lg px-3 py-2.5 text-left text-sm transition-colors ${index === activeCaseIndex ? 'bg-row-hover text-on-surface' : 'text-on-surface hover:bg-row-hover'}`}
                        id={`case-option-${index}`}
                        key={subject.subject_id}
                        onClick={() => selectSubject(subject.subject_id)}
                        onMouseEnter={() => setActiveCaseIndex(index)}
                        ref={(element) => { caseOptionRefs.current[index] = element }}
                        role="option"
                        type="button"
                      ><span className="min-w-0 truncate font-mono font-medium">{subject.subject_id}</span><span className="flex-none text-xs font-normal text-on-surface-variant">{subject.split}{subject.subject_id === selectedSubjectId ? ' · Current' : ''}</span></button>) : <p className="px-3 py-4 text-sm font-normal text-on-surface-variant">No matching cases.</p>}
                    </div>
                  </div>}
                </div>
                {selectedSubjectId && <p className="mt-2 truncate text-xs font-normal text-on-surface-variant">Viewing {selectedSubjectId}</p>}
              </div>
              <div className="grid gap-2 text-sm font-semibold text-on-surface">Modality<div className="flex h-11 items-center rounded border border-stroke bg-table-header px-3 text-sm font-medium text-on-surface-variant">DWI (fixed)</div></div>
              <div className="grid gap-2 text-sm font-semibold text-on-surface">
                <span>Model</span>
                <BlurredDropdown
                  ariaLabel="Model"
                  value={model}
                  options={[{ value: 'attention', label: 'Attention CNN' }, { value: 'baseline', label: 'Baseline CNN' }]}
                  onChange={(value) => setModel(value as ModelName)}
                />
              </div>
            </div>
            {subjectsQuery.isLoading && <div className="mt-4 h-4 w-56 animate-pulse rounded bg-stroke" role="status" />}
            {subjectsQuery.isError && <p className="mt-4 text-sm text-error" role="alert">Unable to load the available cases.</p>}
          </section>

          <section className="glass-panel overflow-hidden rounded-2xl border border-stroke bg-surface shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-stroke px-5 py-3.5">
              <div><p className="text-sm font-semibold text-on-surface">DWI viewer</p><p className="mt-0.5 text-xs text-on-surface-variant">{slices.length ? `Slice ${selectedSlicePosition + 1} of ${slices.length}` : 'No slice selected'}</p></div>
              <div className="flex items-center gap-1 rounded-xl border border-stroke bg-table-header p-1">
                <button aria-label="Zoom in" className="rounded-lg px-3 py-1.5 text-sm font-medium text-on-surface hover:bg-surface disabled:opacity-40" disabled={zoom >= 2.5} onClick={() => setZoom((value) => Math.min(2.5, value + 0.25))} type="button">+</button>
                <button aria-label="Zoom out" className="rounded-lg px-3 py-1.5 text-sm font-medium text-on-surface hover:bg-surface disabled:opacity-40" disabled={zoom <= 0.75} onClick={() => setZoom((value) => Math.max(0.75, value - 0.25))} type="button">−</button>
                <button className="rounded-lg px-3 py-1.5 text-xs font-medium text-on-surface-variant hover:bg-surface hover:text-on-surface" onClick={resetView} type="button">Reset view</button>
              </div>
            </div>
            <div className="border-b border-stroke px-4 py-4 sm:px-5">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                <div><h2 className="text-sm font-semibold text-on-surface">Browse slices</h2><p className="mt-1 text-xs text-on-surface-variant">{selectedSlice?.lesion_pixel_count ? `${selectedSlice.lesion_pixel_count.toLocaleString()} lesion pixels` : 'No lesion pixels'} in this slice</p></div>
                <span className="font-mono text-xs font-medium text-on-surface-variant">{selectedSlicePosition >= 0 ? `${selectedSlicePosition + 1} / ${slices.length}` : `0 / ${slices.length}`}</span>
              </div>
              <div className="flex items-center gap-4">
                <button aria-label="Previous slice" className="flex h-10 w-10 flex-none items-center justify-center rounded-xl border border-stroke bg-table-header text-on-surface hover:bg-row-hover disabled:opacity-35" disabled={!canGoPrevious} onClick={() => goToSlicePosition(selectedSlicePosition - 1)} type="button"><SliceArrow direction="previous" /></button>
                <input
                  aria-label="Slice selector"
                  className="slice-range min-w-0 flex-1"
                  disabled={slices.length === 0}
                  max={Math.max(0, slices.length - 1)}
                  min="0"
                  onChange={(event) => goToSlicePosition(Number(event.target.value))}
                  step="1"
                  style={{ background: `linear-gradient(to right, var(--color-on-surface) ${sliceProgress}%, var(--color-stroke) ${sliceProgress}%)` }}
                  type="range"
                  value={Math.max(0, selectedSlicePosition)}
                />
                <button aria-label="Next slice" className="flex h-10 w-10 flex-none items-center justify-center rounded-xl border border-stroke bg-table-header text-on-surface hover:bg-row-hover disabled:opacity-35" disabled={!canGoNext} onClick={() => goToSlicePosition(selectedSlicePosition + 1)} type="button"><SliceArrow direction="next" /></button>
              </div>
              <div className="ml-14 mr-14 mt-2 flex justify-between text-[11px] text-on-surface-variant"><span>First slice</span><span>Last slice</span></div>
              {slicesQuery.isLoading && <p className="mt-3 text-xs text-on-surface-variant" role="status">Loading available slices…</p>}
              {slicesQuery.isError && <p className="mt-3 text-xs text-error" role="alert">Unable to load slices for this case.</p>}
            </div>
            <div
              aria-label="MRI slice viewer. Use the left and right arrow keys to change slices."
              className="relative flex min-h-[420px] touch-none items-center justify-center overflow-hidden bg-black p-6 sm:min-h-[520px]"
              onKeyDown={(event) => {
                if (event.key === 'ArrowLeft' && canGoPrevious) { event.preventDefault(); goToSlicePosition(selectedSlicePosition - 1) }
                if (event.key === 'ArrowRight' && canGoNext) { event.preventDefault(); goToSlicePosition(selectedSlicePosition + 1) }
              }}
              onPointerDown={(event) => { dragStart.current = { x: event.clientX - offset.x, y: event.clientY - offset.y }; event.currentTarget.setPointerCapture(event.pointerId) }}
              onPointerMove={(event) => { if (dragStart.current) setOffset({ x: event.clientX - dragStart.current.x, y: event.clientY - dragStart.current.y }) }}
              onPointerUp={() => { dragStart.current = undefined }}
              role="region"
              tabIndex={0}
            >
              {fadingFrame && <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-6"><img alt="" aria-hidden="true" className="max-h-[520px] w-full max-w-[520px] select-none object-contain" draggable={false} src={fadingFrame.src} style={{ transform: `translate(${offset.x}px, ${offset.y}px) scale(${zoom})` }} /></div>}
              {currentFrame && <div className="slice-image-enter pointer-events-none absolute inset-0 flex items-center justify-center p-6" key={currentFrame.key} onAnimationEnd={() => setPreviousFrame(undefined)}><img alt={`DWI MRI for ${currentFrame.subjectId}, slice ${currentFrame.sliceIndex}`} className="max-h-[520px] w-full max-w-[520px] select-none object-contain transition-transform duration-200" draggable={false} src={currentFrame.src} style={{ transform: `translate(${offset.x}px, ${offset.y}px) scale(${zoom})` }} /></div>}
              {!currentFrame && <div className="max-w-sm text-center text-sm text-slate-300" role={waitingForFrame ? 'status' : undefined}><p className="font-semibold text-white">{gradCamQuery.isError ? 'Unable to load this slice.' : waitingForFrame ? 'Loading MRI slice…' : 'Select a case and slice to view the DWI image.'}</p><p className="mt-2 text-slate-400">{waitingForFrame ? 'The image will appear as soon as it is ready.' : 'Drag the image to pan once it has loaded.'}</p></div>}
              {currentFrame && waitingForFrame && <span className="absolute right-4 top-4 z-10 rounded-full border border-white/15 bg-black/65 px-3 py-1.5 text-xs text-white backdrop-blur-md" role="status">{gradCamQuery.isError ? 'Unable to load this slice' : 'Loading slice…'}</span>}
              <button aria-label="Previous slice" className="absolute left-4 top-1/2 flex h-11 w-11 -translate-y-1/2 items-center justify-center rounded-full border border-white/20 bg-black/50 text-white backdrop-blur-md hover:bg-white/20 disabled:opacity-30" disabled={!canGoPrevious} onClick={() => goToSlicePosition(selectedSlicePosition - 1)} onPointerDown={(event) => event.stopPropagation()} type="button"><SliceArrow direction="previous" /></button>
              <button aria-label="Next slice" className="absolute right-4 top-1/2 flex h-11 w-11 -translate-y-1/2 items-center justify-center rounded-full border border-white/20 bg-black/50 text-white backdrop-blur-md hover:bg-white/20 disabled:opacity-30" disabled={!canGoNext} onClick={() => goToSlicePosition(selectedSlicePosition + 1)} onPointerDown={(event) => event.stopPropagation()} type="button"><SliceArrow direction="next" /></button>
              <span className="absolute bottom-4 left-1/2 -translate-x-1/2 font-mono text-xs text-white [text-shadow:0_1px_4px_#000]">{selectedSliceIndex === undefined ? 'Slice —' : `S-${String(selectedSliceIndex).padStart(3, '0')}`}</span>
            </div>
          </section>
        </div>

        <aside className="glass-panel rounded-md border border-stroke bg-surface p-5 shadow-sm xl:sticky xl:top-6 xl:h-fit">
          <div className="flex items-center justify-between border-b border-stroke pb-4"><div><p className="text-xs font-semibold normal-case tracking-normal text-secondary">AI Analysis Results</p><h2 className="mt-1 text-xl font-semibold tracking-normal">Prediction</h2></div><span className={`h-2.5 w-2.5 rounded-full ${isPredicting ? 'animate-pulse bg-secondary' : 'bg-teal'}`} aria-label={isPredicting ? 'Inference loading' : 'Inference ready'} /></div>
          <div className="mt-5">
            {isPredicting ? <div className="space-y-3" role="status"><div className="h-3 w-28 animate-pulse rounded bg-on-surface/10" /><div className="h-9 w-44 animate-pulse rounded bg-on-surface/10" /><p className="text-sm text-on-surface-variant">Updating prediction for this slice…</p></div> : prediction ? <><p className={`text-xs font-bold normal-case tracking-normal ${lesionPresent ? 'text-error' : 'text-teal'}`}>Primary prediction</p><p className={`mt-2 text-3xl font-semibold tracking-normal ${lesionPresent ? 'text-error' : 'text-teal'}`}>{lesionPresent ? 'Lesion Present' : 'Lesion Absent'}</p><div className="mt-6 flex items-end justify-between gap-4"><span className="text-sm text-on-surface-variant">Probability</span><span className="font-mono text-4xl font-semibold tracking-normal">{(prediction.probability * 100).toFixed(1)}%</span></div><div className="relative mt-3 h-3 overflow-hidden rounded-full bg-stroke"><div className={`h-full rounded-full ${lesionPresent ? 'bg-error' : 'bg-teal'}`} style={{ width: `${prediction.probability * 100}%` }} /><span className="absolute -top-1 h-5 w-0.5 bg-navy" style={{ left: `${(activeThreshold ?? 0) * 100}%` }} title="Active threshold" /></div><div className="mt-2 flex justify-between font-mono text-xs text-on-surface-variant"><span>0%</span><span>Threshold: {(activeThreshold ?? 0).toFixed(2)}</span><span>100%</span></div></> : <p className="text-sm text-on-surface-variant">Choose a case and slice to run inference.</p>}
          </div>
          {predictionQuery.isError && <p className="mt-4 text-sm text-error" role="alert">Unable to generate a prediction for this slice.</p>}
          <div className="mt-7 border-t border-stroke pt-5"><p className="text-xs font-semibold normal-case tracking-normal text-on-surface-variant">Model metadata</p><div className="mt-3 grid gap-3 font-mono text-sm"><div className="flex justify-between gap-4"><span className="text-on-surface-variant">Model</span><span className="font-semibold">{model === 'attention' ? 'Attention CNN' : 'Baseline CNN'}</span></div><div className="flex justify-between gap-4"><span className="text-on-surface-variant">Epoch</span><span>{checkpoint?.epoch ?? '—'}</span></div><div className="flex justify-between gap-4"><span className="text-on-surface-variant">Validation loss</span><span>{checkpoint ? checkpoint.val_loss.toFixed(4) : '—'}</span></div></div>{summaryQuery.isError && <p className="mt-3 text-sm text-error">Checkpoint metadata is unavailable.</p>}</div>
          <p className="mt-7 border-t border-stroke pt-4 text-xs leading-relaxed text-on-surface-variant">For research and evaluation only. Not intended for clinical diagnosis.</p>
        </aside>
      </div>
    </div>
  )
}
