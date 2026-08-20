import { useEffect, useMemo, useRef, useState } from 'react'
import type { ModelName } from '../lib/api'
import { useDatasetSummary } from '../hooks/useDatasetSummary'
import { useGradCam } from '../hooks/useGradCam'
import { usePredict } from '../hooks/usePredict'
import { useSubjects } from '../hooks/useSubjects'
import { useSubjectSlices } from '../hooks/useSubjectSlices'
import { usePreferredModel } from '../hooks/usePreferredModel'

const IMAGE_DATA_PREFIX = 'data:image/png;base64,'

export function MriAnalysis() {
  const [selectedSubjectId, setSelectedSubjectId] = useState<string>()
  const [searchValue, setSearchValue] = useState('')
  const [selectedSliceIndex, setSelectedSliceIndex] = useState<number>()
  const [model, setModel] = usePreferredModel()
  const [zoom, setZoom] = useState(1)
  const [offset, setOffset] = useState({ x: 0, y: 0 })
  const dragStart = useRef<{ x: number; y: number } | undefined>(undefined)

  const subjectsQuery = useSubjects()
  const slicesQuery = useSubjectSlices(selectedSubjectId)
  const predictionQuery = usePredict(selectedSubjectId, selectedSliceIndex, model)
  const gradCamQuery = useGradCam(selectedSubjectId, selectedSliceIndex, model)
  const summaryQuery = useDatasetSummary()
  const subjects = useMemo(() => subjectsQuery.data ?? [], [subjectsQuery.data])
  const slices = useMemo(() => slicesQuery.data ?? [], [slicesQuery.data])
  const selectedSlicePosition = useMemo(() => slices.findIndex((slice) => slice.slice_index === selectedSliceIndex), [selectedSliceIndex, slices])
  const selectedSlice = selectedSlicePosition >= 0 ? slices[selectedSlicePosition] : undefined
  const prediction = predictionQuery.data
  const activeThreshold = prediction?.f1_optimized_threshold
  const lesionPresent = prediction?.predicted_label_f1_optimized === 1
  const checkpoint = summaryQuery.data?.checkpoints[model]
  const isPredicting = predictionQuery.isLoading || predictionQuery.isFetching

  useEffect(() => {
    const firstSubject = subjects[0]
    if (selectedSubjectId || !firstSubject) return
    setSelectedSubjectId(firstSubject.subject_id)
    setSearchValue(firstSubject.subject_id)
  }, [selectedSubjectId, subjects])

  useEffect(() => {
    const firstSlice = slices[0]
    if (!firstSlice) { setSelectedSliceIndex(undefined); return }
    if (!slices.some((slice) => slice.slice_index === selectedSliceIndex)) setSelectedSliceIndex(firstSlice.slice_index)
  }, [selectedSliceIndex, slices])

  useEffect(() => { setZoom(1); setOffset({ x: 0, y: 0 }) }, [selectedSubjectId, selectedSliceIndex])

  const selectSubject = (candidate: string) => {
    setSearchValue(candidate)
    if (subjects.some((subject) => subject.subject_id === candidate)) setSelectedSubjectId(candidate)
  }
  const resetView = () => { setZoom(1); setOffset({ x: 0, y: 0 }) }

  return (
    <div className="mx-auto max-w-[1440px] space-y-6 pb-4">
      <header className="flex flex-col gap-2 border-b border-stroke pb-5 sm:flex-row sm:items-end sm:justify-between">
        <div><p className="text-xs font-semibold uppercase tracking-[0.18em] text-secondary">Live case explorer</p><h1 className="mt-1 text-3xl font-semibold tracking-tight text-on-surface">MRI Analysis</h1><p className="mt-1 text-sm text-on-surface-variant">Review a DWI slice and its attention-model prediction.</p></div>
        <span className="inline-flex w-fit items-center rounded-full border border-teal/30 bg-teal/10 px-3 py-1 text-xs font-semibold text-teal">DWI research workflow</span>
      </header>

      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_360px]">
        <div className="space-y-6">
          <section className="rounded-md border border-stroke bg-surface p-5 shadow-sm">
            <div className="mb-5 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between"><div><h2 className="text-xl font-semibold tracking-tight">Case Selection</h2><p className="mt-1 text-sm text-on-surface-variant">Select a case from the available ISLES-2022 subjects.</p></div><span className="rounded bg-table-header px-3 py-1.5 font-mono text-xs text-on-surface-variant">Model input: DWI</span></div>
            <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_180px_150px]">
              <label className="grid gap-2 text-sm font-semibold text-on-surface">Search case
                <input aria-label="Select case" className="h-11 rounded border border-outline-variant bg-surface px-3 font-mono text-sm outline-none transition focus:border-secondary focus:ring-2 focus:ring-secondary/15" disabled={subjectsQuery.isLoading || subjectsQuery.isError} list="subject-options" onBlur={() => setSearchValue(selectedSubjectId ?? '')} onChange={(event) => selectSubject(event.target.value)} placeholder="Search subject ID" type="search" value={searchValue} />
                <datalist id="subject-options">{subjects.map((subject) => <option key={subject.subject_id} value={subject.subject_id}>{subject.subject_id} · {subject.split}</option>)}</datalist>
              </label>
              <div className="grid gap-2 text-sm font-semibold text-on-surface">Modality<div className="flex h-11 items-center rounded border border-stroke bg-table-header px-3 text-sm font-medium text-on-surface-variant">DWI (fixed)</div></div>
              <label className="grid gap-2 text-sm font-semibold text-on-surface">Model<select className="h-11 rounded border border-outline-variant bg-surface px-3 text-sm font-medium outline-none transition focus:border-secondary focus:ring-2 focus:ring-secondary/15" onChange={(event) => setModel(event.target.value as ModelName)} value={model}><option value="attention">Attention CNN</option><option value="baseline">Baseline CNN</option></select></label>
            </div>
            {subjectsQuery.isLoading && <div className="mt-4 h-4 w-56 animate-pulse rounded bg-stroke" role="status" />}
            {subjectsQuery.isError && <p className="mt-4 text-sm text-error" role="alert">Unable to load the available cases.</p>}
          </section>

          <section className="overflow-hidden rounded-md border border-navy bg-navy shadow-[0_18px_38px_-24px_rgba(15,23,42,0.75)]">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 bg-navy-tint px-4 py-3 text-white"><div className="flex items-center gap-2"><button className="rounded border border-white/20 px-3 py-1.5 text-xs font-semibold transition hover:bg-white/10 active:translate-y-px disabled:opacity-40" disabled={zoom >= 2.5} onClick={() => setZoom((value) => Math.min(2.5, value + 0.25))} type="button">Zoom in</button><button className="rounded border border-white/20 px-3 py-1.5 text-xs font-semibold transition hover:bg-white/10 active:translate-y-px disabled:opacity-40" disabled={zoom <= 0.75} onClick={() => setZoom((value) => Math.max(0.75, value - 0.25))} type="button">Zoom out</button><button className="rounded border border-white/20 px-3 py-1.5 text-xs font-semibold transition hover:bg-white/10 active:translate-y-px" onClick={resetView} type="button">Reset view</button></div><span className="rounded bg-white/10 px-3 py-1.5 font-mono text-xs">{selectedSliceIndex === undefined ? 'Slice —' : `Slice ${selectedSliceIndex}`}{slices.length > 0 && ` · ${selectedSlicePosition + 1}/${slices.length}`}</span></div>
            <div className="relative flex min-h-[420px] touch-none items-center justify-center overflow-hidden bg-[#070b14] p-6 sm:min-h-[560px]" onPointerDown={(event) => { dragStart.current = { x: event.clientX - offset.x, y: event.clientY - offset.y }; event.currentTarget.setPointerCapture(event.pointerId) }} onPointerMove={(event) => { if (dragStart.current) setOffset({ x: event.clientX - dragStart.current.x, y: event.clientY - dragStart.current.y }) }} onPointerUp={() => { dragStart.current = undefined }}>
              {gradCamQuery.isLoading || gradCamQuery.isFetching ? <div className="h-[310px] w-full max-w-[560px] animate-pulse rounded bg-white/10" role="status" /> : gradCamQuery.data ? <img alt={`DWI MRI for ${selectedSubjectId}, slice ${selectedSliceIndex}`} className="max-h-[540px] max-w-full select-none object-contain transition-transform duration-200" draggable={false} src={`${IMAGE_DATA_PREFIX}${gradCamQuery.data.original_image_png}`} style={{ transform: `translate(${offset.x}px, ${offset.y}px) scale(${zoom})` }} /> : <div className="max-w-sm text-center text-sm text-slate-300"><p className="font-semibold text-white">Select a case and slice to view the DWI image.</p><p className="mt-2 text-slate-400">Drag the image to pan once it has loaded.</p></div>}
            </div>
            <div className="border-t border-white/10 bg-navy-tint p-4 text-white"><div className="mb-2 flex items-center justify-between text-xs text-slate-300"><span>Slice selector</span><span className="font-mono">{selectedSlice?.lesion_pixel_count ? `${selectedSlice.lesion_pixel_count.toLocaleString()} lesion pixels` : 'No lesion pixels'}</span></div><input aria-label="Slice selector" className="w-full accent-secondary" disabled={slices.length === 0} max={Math.max(0, slices.length - 1)} min="0" onChange={(event) => setSelectedSliceIndex(slices[Number(event.target.value)]?.slice_index)} step="1" type="range" value={Math.max(0, selectedSlicePosition)} />{slicesQuery.isLoading && <p className="mt-3 text-xs text-slate-300" role="status">Loading available slices…</p>}{slicesQuery.isError && <p className="mt-3 text-xs text-red-300" role="alert">Unable to load slices for this case.</p>}</div>
          </section>
        </div>

        <aside className="rounded-md border border-stroke bg-surface p-5 shadow-sm xl:sticky xl:top-6 xl:h-fit">
          <div className="flex items-center justify-between border-b border-stroke pb-4"><div><p className="text-xs font-semibold uppercase tracking-[0.16em] text-secondary">AI Analysis Results</p><h2 className="mt-1 text-xl font-semibold tracking-tight">Prediction</h2></div><span className={`h-2.5 w-2.5 rounded-full ${isPredicting ? 'animate-pulse bg-secondary' : 'bg-teal'}`} aria-label={isPredicting ? 'Inference loading' : 'Inference ready'} /></div>
          <div className={`mt-5 rounded border p-5 ${lesionPresent ? 'border-error/25 bg-error-container/30' : 'border-teal/25 bg-teal/10'}`}>
            {isPredicting ? <div className="space-y-3" role="status"><div className="h-3 w-28 animate-pulse rounded bg-on-surface/10" /><div className="h-9 w-44 animate-pulse rounded bg-on-surface/10" /><p className="text-sm text-on-surface-variant">Updating prediction for this slice…</p></div> : prediction ? <><p className={`text-xs font-bold uppercase tracking-[0.16em] ${lesionPresent ? 'text-error' : 'text-teal'}`}>Primary prediction</p><p className={`mt-2 text-3xl font-semibold tracking-tight ${lesionPresent ? 'text-error' : 'text-teal'}`}>{lesionPresent ? 'Lesion Present' : 'Lesion Absent'}</p><div className="mt-6 flex items-end justify-between gap-4"><span className="text-sm text-on-surface-variant">Probability</span><span className="font-mono text-4xl font-semibold tracking-tighter">{(prediction.probability * 100).toFixed(1)}%</span></div><div className="relative mt-3 h-3 overflow-hidden rounded-full bg-stroke"><div className={`h-full rounded-full ${lesionPresent ? 'bg-error' : 'bg-teal'}`} style={{ width: `${prediction.probability * 100}%` }} /><span className="absolute -top-1 h-5 w-0.5 bg-navy" style={{ left: `${(activeThreshold ?? 0) * 100}%` }} title="Active threshold" /></div><div className="mt-2 flex justify-between font-mono text-xs text-on-surface-variant"><span>0%</span><span>Threshold: {(activeThreshold ?? 0).toFixed(2)}</span><span>100%</span></div></> : <p className="text-sm text-on-surface-variant">Choose a case and slice to run inference.</p>}
          </div>
          {predictionQuery.isError && <p className="mt-4 text-sm text-error" role="alert">Unable to generate a prediction for this slice.</p>}
          <div className="mt-7 border-t border-stroke pt-5"><p className="text-xs font-semibold uppercase tracking-[0.16em] text-on-surface-variant">Model metadata</p><div className="mt-3 grid gap-3 rounded border border-stroke bg-table-header p-4 font-mono text-sm"><div className="flex justify-between gap-4"><span className="text-on-surface-variant">Model</span><span className="font-semibold">{model === 'attention' ? 'Attention CNN' : 'Baseline CNN'}</span></div><div className="flex justify-between gap-4"><span className="text-on-surface-variant">Epoch</span><span>{checkpoint?.epoch ?? '—'}</span></div><div className="flex justify-between gap-4"><span className="text-on-surface-variant">Validation loss</span><span>{checkpoint ? checkpoint.val_loss.toFixed(4) : '—'}</span></div></div>{summaryQuery.isError && <p className="mt-3 text-sm text-error">Checkpoint metadata is unavailable.</p>}</div>
          <p className="mt-7 rounded border border-stroke bg-app-bg p-4 text-center text-xs font-semibold italic leading-relaxed text-on-surface-variant">For research and evaluation only. Not intended for clinical diagnosis.</p>
        </aside>
      </div>
    </div>
  )
}
