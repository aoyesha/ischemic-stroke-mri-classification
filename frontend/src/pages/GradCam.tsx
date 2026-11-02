import { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { useGradCam } from '../hooks/useGradCam'
import { useBestSlice } from '../hooks/useBestSlice'
import { useSubjects } from '../hooks/useSubjects'
import { useSubjectSlices } from '../hooks/useSubjectSlices'
import { usePreferredModel } from '../hooks/usePreferredModel'
import type { ModelName, SliceSummary, Subject } from '../lib/api'
import { ImagePanel } from '../components/gradcam/ImagePanel'
import { StatCard } from '../components/gradcam/StatCard'
import { BlurredDropdown } from '../components/ui/BlurredDropdown'
import { downloadRenderedResult } from '../lib/downloadRenderedResult'
import { MODEL_ARCHITECTURE, splitTargetLayer } from '../lib/gradcamPresentation'

const EMPTY_SUBJECTS: Subject[] = []
const EMPTY_SLICES: SliceSummary[] = []
type BestSliceNotice = { kind: 'loading' | 'success' | 'already' | 'error'; message: string; sequence: number }

function DownloadIcon() {
  return (
    <svg
      aria-hidden="true"
      className="h-4 w-4"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      viewBox="0 0 24 24"
    >
      <path d="M12 4v10" />
      <path d="m8.5 10.5 3.5 3.5 3.5-3.5" />
      <path d="M5 18h14" />
    </svg>
  )
}

function TargetIcon() {
  return (
    <svg
      aria-hidden="true"
      className="h-4 w-4"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      viewBox="0 0 24 24"
    >
      <circle cx="12" cy="12" r="8" />
      <circle cx="12" cy="12" r="4" />
      <circle cx="12" cy="12" r="0.5" fill="currentColor" />
    </svg>
  )
}

export function GradCam() {
  const [selectedSubjectId, setSelectedSubjectId] = useState<string>()
  const [selectedSliceIndex, setSelectedSliceIndex] = useState<number>()
  const [model, setModel] = usePreferredModel()
  const [isDownloading, setIsDownloading] = useState(false)
  const [bestSliceNotice, setBestSliceNotice] = useState<BestSliceNotice>()
  const subjectsQuery = useSubjects()
  const subjects = subjectsQuery.data ?? EMPTY_SUBJECTS
  const slicesQuery = useSubjectSlices(selectedSubjectId)
  const slices = slicesQuery.data ?? EMPTY_SLICES
  const gradCamQuery = useGradCam(selectedSubjectId, selectedSliceIndex, model)
  const bestSliceQuery = useBestSlice(selectedSubjectId)
  const selectedSlice = slices.find((slice) => slice.slice_index === selectedSliceIndex)
  const result = gradCamQuery.data
  const bestSlice = bestSliceQuery.data
  const isBestSliceSelected =
    bestSlice !== undefined &&
    bestSlice.subject_id === selectedSubjectId &&
    bestSlice.slice_index === selectedSliceIndex

  function showBestSliceNotice(kind: BestSliceNotice['kind'], message: string) {
    setBestSliceNotice((current) => ({ kind, message, sequence: (current?.sequence ?? 0) + 1 }))
  }

  useEffect(() => {
    if (!bestSliceNotice || bestSliceNotice.kind === 'loading') return
    const timeout = window.setTimeout(() => setBestSliceNotice(undefined), 2700)
    return () => window.clearTimeout(timeout)
  }, [bestSliceNotice])

  async function handleFindBestSlice() {
    if (!selectedSubjectId) return
    if (isBestSliceSelected) {
      showBestSliceNotice('already', 'Already viewing the best slice for this case.')
      return
    }
    showBestSliceNotice('loading', 'Finding the best slice for this case…')
    try {
      const { data } = await bestSliceQuery.refetch()
      if (data) {
        setSelectedSliceIndex(data.slice_index)
        showBestSliceNotice('success', `Best slice selected: Slice ${data.slice_index}.`)
      } else {
        showBestSliceNotice('error', 'Could not find the best slice. Please try again.')
      }
    } catch {
      showBestSliceNotice('error', 'Could not find the best slice. Please try again.')
    }
  }

  async function handleDownload() {
    if (!result) return
    setIsDownloading(true)
    try {
      await downloadRenderedResult({
        title: `Case ${result.subject_id} · Slice ${result.slice_index}${isBestSliceSelected ? ' · Best slice' : ''}`,
        filename: `${result.subject_id}_slice-${result.slice_index}_${model}${isBestSliceSelected ? '_best-slice' : ''}.png`,
        model,
        probability: result.probability,
        threshold: 0.5,
        groundTruth: result.ground_truth,
        diceScore: result.dice_score,
        originalImage: result.original_image_png,
        overlayImage: result.heatmap_overlay_png,
        outlineImage: result.heatmap_mask_outline_png,
      })
    } finally {
      setIsDownloading(false)
    }
  }

  useEffect(() => {
    const firstSubject = subjects[0]
    if (selectedSubjectId || !firstSubject) return
    setSelectedSubjectId(
      (subjects.find((subject) => subject.has_lesion) ?? firstSubject).subject_id,
    )
  }, [selectedSubjectId, subjects])

  useEffect(() => {
    const firstSlice = slices[0]
    if (!firstSlice) {
      setSelectedSliceIndex(undefined)
      return
    }
    if (!slices.some((slice) => slice.slice_index === selectedSliceIndex))
      setSelectedSliceIndex((slices.find((slice) => slice.label === 1) ?? firstSlice).slice_index)
  }, [selectedSliceIndex, slices])

  const imageContext = result
    ? `${result.subject_id}, slice ${result.slice_index}`
    : 'the selected case and slice'
  const [targetLayerPath, targetLayerDetail] = result
    ? splitTargetLayer(result.target_layer)
    : ['—', undefined]

  return (
    <div className="mx-auto max-w-[1440px] space-y-6 pb-4">
      <header className="border-b border-stroke pb-5">
        <div className="flex flex-col gap-6">
          <div>
            <p className="font-mono text-xs font-medium normal-case tracking-normal text-on-surface-variant">
              {selectedSubjectId ? `Case ${selectedSubjectId}` : 'Interpretability review'}
              {selectedSliceIndex !== undefined && ` · Slice ${selectedSliceIndex}`}
            </p>
            <h1 className="mt-2 text-3xl font-semibold tracking-normal text-on-surface">
              Grad-CAM Visualization
            </h1>
            <p className="mt-2 max-w-3xl text-sm leading-6 text-on-surface-variant">
              Compare the DWI slice with the continuous attention heatmap and the expert lesion-mask
              outline.
            </p>
          </div>
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-[minmax(280px,1.5fr)_minmax(150px,.7fr)_minmax(180px,.8fr)_minmax(150px,.7fr)]">
            <div className="grid min-w-0 gap-1.5 text-xs font-semibold text-on-surface">
              <span>Case</span>
              <BlurredDropdown
                ariaLabel="Grad-CAM case"
                disabled={subjectsQuery.isLoading || subjectsQuery.isError}
                menuLabel="Available cases"
                onChange={setSelectedSubjectId}
                options={subjects.map((subject) => ({ value: subject.subject_id, label: subject.subject_id, detail: subject.split }))}
                placeholder="Select a case"
                searchable
                value={selectedSubjectId ?? ''}
              />
            </div>
            <div className="grid min-w-0 gap-1.5 text-xs font-semibold text-on-surface">
              <span>Slice</span>
              <BlurredDropdown
                ariaLabel="Grad-CAM slice"
                disabled={slicesQuery.isLoading || slicesQuery.isError || slices.length === 0}
                onChange={(value) => setSelectedSliceIndex(Number(value))}
                options={slices.map((slice) => ({ value: String(slice.slice_index), label: `Slice ${slice.slice_index}` }))}
                placeholder="Select a slice"
                value={selectedSliceIndex === undefined ? '' : String(selectedSliceIndex)}
              />
            </div>
            <div className="grid min-w-0 gap-1.5 text-xs font-semibold text-on-surface">
              <span>Model</span>
              <BlurredDropdown
                ariaLabel="Model"
                onChange={(value) => setModel(value as ModelName)}
                options={[{ value: 'attention', label: 'Attention CNN' }, { value: 'baseline', label: 'Baseline CNN' }]}
                value={model}
              />
            </div>
            <div className="grid gap-1.5 text-xs font-semibold text-on-surface">
              <span>Presentation</span>
              <button
                aria-pressed={isBestSliceSelected}
                className="inline-flex h-10 items-center justify-center gap-1.5 rounded border border-outline-variant bg-surface px-3 text-sm font-medium text-on-surface-variant shadow-sm transition hover:bg-app-bg disabled:cursor-not-allowed disabled:opacity-50 aria-pressed:border-secondary aria-pressed:text-secondary"
                disabled={!selectedSubjectId || bestSliceQuery.isFetching}
                onClick={handleFindBestSlice}
                type="button"
              >
                <TargetIcon />
                {bestSliceQuery.isFetching
                  ? 'Finding…'
                  : isBestSliceSelected
                    ? 'Best slice ✓'
                    : 'Best slice'}
              </button>
            </div>
          </div>
        </div>
        {subjectsQuery.isError && (
          <p className="mt-4 text-sm text-error" role="alert">
            Unable to load available cases.
          </p>
        )}
        {slicesQuery.isError && (
          <p className="mt-4 text-sm text-error" role="alert">
            Unable to load slices for this case.
          </p>
        )}
        {bestSliceQuery.isError && (
          <p className="mt-4 text-sm text-error" role="alert">
            Unable to find the best-representative slice for this case.
          </p>
        )}
      </header>
      {gradCamQuery.isError ? (
        <section
          className="rounded-md border border-error/30 bg-error-container/30 p-5 text-sm text-on-error-container"
          role="alert"
        >
          Unable to generate the Grad-CAM visualisation for this slice. Select another case or slice
          and try again.
        </section>
      ) : (
        <>
          <section className="grid gap-px overflow-hidden rounded-xl border border-stroke bg-stroke sm:grid-cols-3">
            <StatCard
              detail={
                result?.probability === undefined
                  ? undefined
                  : result.probability >= 0.5
                    ? 'ischemic'
                    : 'non-ischemic'
              }
              label="Prediction probability"
              value={result ? `${(result.probability * 100).toFixed(1)}%` : '—'}
            />
            <StatCard
              label="Ground truth"
              value={
                result
                  ? result.ground_truth === 1
                    ? 'Ischemic Stroke'
                    : 'No Ischemic Stroke'
                  : '—'
              }
            />
            <StatCard
              detail="per-slice overlap"
              label="Dice coefficient"
              value={result ? result.dice_score.toFixed(3) : '—'}
            />
          </section>
          <section className="glass-panel rounded-md border border-stroke bg-surface p-5 shadow-sm">
            <div className="mb-5 flex flex-col gap-1 border-b border-stroke pb-4 sm:flex-row sm:items-end sm:justify-between">
              <div>
                <p className="text-xs font-semibold normal-case tracking-normal text-secondary">
                  Visual comparison
                </p>
                <p className="mt-1 text-sm text-on-surface-variant">
                  All panels are generated from the current API response.
                </p>
              </div>
              <div className="flex items-center gap-3">
                {selectedSlice && (
                  <span className="font-mono text-xs text-on-surface-variant">
                    {selectedSlice.lesion_pixel_count.toLocaleString()} expert-mask pixels
                  </span>
                )}
                <button
                  className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded border border-stroke bg-surface px-3 py-1.5 text-xs font-medium text-on-surface-variant shadow-sm transition hover:bg-app-bg disabled:cursor-not-allowed disabled:opacity-50"
                  disabled={!result || isDownloading}
                  onClick={handleDownload}
                  type="button"
                >
                  <DownloadIcon />
                  {isDownloading ? 'Preparing…' : 'Download'}
                </button>
              </div>
            </div>
            <div className="grid gap-5 md:grid-cols-3">
              <ImagePanel
                alt={`Original DWI slice for ${imageContext}`}
                image={result?.original_image_png}
                title="Original DWI slice"
              />
              <ImagePanel
                alt={`Grad-CAM heatmap overlay for ${imageContext}`}
                image={result?.heatmap_overlay_png}
                title="Grad-CAM heatmap"
              />
              <ImagePanel
                alt={`Grad-CAM heatmap with expert mask outline for ${imageContext}`}
                image={result?.heatmap_mask_outline_png}
                title="Heatmap + expert mask outline"
              />
            </div>
            {!result && !gradCamQuery.isLoading && !gradCamQuery.isFetching && (
              <p className="mt-5 text-sm text-on-surface-variant">
                Select a case and slice to generate the visual comparison.
              </p>
            )}
          </section>
          <section className="glass-panel rounded-md border border-stroke bg-surface px-5 py-4 shadow-sm">
            <p className="border-b border-stroke pb-3 text-xs font-semibold normal-case tracking-normal text-on-surface-variant">
              Analysis parameters
            </p>
            <dl className="mt-4 grid gap-5 text-sm md:grid-cols-3">
              <div>
                <dt className="text-on-surface-variant">Model architecture</dt>
                <dd className="mt-1 font-medium text-on-surface">{MODEL_ARCHITECTURE[model]}</dd>
              </div>
              <div>
                <dt className="text-on-surface-variant">Target layer</dt>
                <dd className="mt-1 font-mono text-xs font-medium text-on-surface">
                  {targetLayerPath}
                </dd>
                {targetLayerDetail && (
                  <dd className="mt-1 text-xs text-on-surface-variant">{targetLayerDetail}</dd>
                )}
              </div>
              <div>
                <dt className="text-on-surface-variant">Colormap</dt>
                <dd className="mt-1 font-medium text-on-surface">Jet</dd>
                <dd className="mt-1 text-xs text-on-surface-variant">Continuous visual overlay</dd>
              </div>
            </dl>
          </section>
        </>
      )}
      {bestSliceNotice && createPortal(
        <div className="pointer-events-none fixed bottom-5 left-4 right-4 z-[80] flex justify-center">
          <div className="best-slice-toast flex w-full max-w-[420px] items-center justify-center gap-3 border px-4 py-3.5 text-center text-sm font-medium" data-state={bestSliceNotice.kind} key={bestSliceNotice.sequence} role={bestSliceNotice.kind === 'error' ? 'alert' : 'status'}>
            {bestSliceNotice.kind === 'loading' && <span aria-hidden="true" className="best-slice-spinner" />}
            <span>{bestSliceNotice.message}</span>
          </div>
        </div>,
        document.body,
      )}
    </div>
  )
}
