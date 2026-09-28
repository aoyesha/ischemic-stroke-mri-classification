import { useEffect, useState } from 'react'
import { useGradCam } from '../hooks/useGradCam'
import { useBestSlice } from '../hooks/useBestSlice'
import { useSubjects } from '../hooks/useSubjects'
import { useSubjectSlices } from '../hooks/useSubjectSlices'
import { usePreferredModel } from '../hooks/usePreferredModel'
import type { GradCamResponse, ModelName, SliceSummary, Subject } from '../lib/api'

const IMAGE_DATA_PREFIX = 'data:image/png;base64,'
const EMPTY_SUBJECTS: Subject[] = []
const EMPTY_SLICES: SliceSummary[] = []

const MODEL_ARCHITECTURE: Record<ModelName, string> = {
  attention: 'Attention-Gated 2D CNN',
  baseline: 'Baseline 2D CNN',
}

const DOWNLOAD_PANEL_SIZE = 420
const DOWNLOAD_GAP = 24
const DOWNLOAD_HEADER_HEIGHT = 64
const DOWNLOAD_LABEL_HEIGHT = 28

function splitTargetLayer(value: string): [path: string, detail?: string] {
  const match = /^(.+?)\s*\(([^)]+)\)$/.exec(value)
  return match ? [match[1] ?? value, match[2]] : [value, undefined]
}

function loadImage(base64: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error('Failed to load rendered slice image'))
    img.src = `${IMAGE_DATA_PREFIX}${base64}`
  })
}

/** Stitches the three currently rendered panels plus their key stats into a
 * single presentation-ready PNG so it can be dropped straight into slides. */
async function downloadRenderedResult(
  result: GradCamResponse,
  model: ModelName,
  isBestSlice: boolean,
) {
  const [original, overlay, outline] = await Promise.all([
    loadImage(result.original_image_png),
    loadImage(result.heatmap_overlay_png),
    loadImage(result.heatmap_mask_outline_png),
  ])

  const canvas = document.createElement('canvas')
  canvas.width = DOWNLOAD_GAP * 4 + DOWNLOAD_PANEL_SIZE * 3
  canvas.height =
    DOWNLOAD_HEADER_HEIGHT + DOWNLOAD_LABEL_HEIGHT + DOWNLOAD_PANEL_SIZE + DOWNLOAD_GAP
  const ctx = canvas.getContext('2d')
  if (!ctx) return

  ctx.fillStyle = '#0b1220'
  ctx.fillRect(0, 0, canvas.width, canvas.height)

  ctx.fillStyle = '#f8fafc'
  ctx.font = '600 20px Inter, sans-serif'
  ctx.fillText(`Case ${result.subject_id} · Slice ${result.slice_index}${isBestSlice ? ' · Best slice' : ''}`, DOWNLOAD_GAP, 30)

  ctx.font = '400 13px "JetBrains Mono", monospace'
  ctx.fillStyle = '#cbd5e1'
  const probabilityLabel = `Probability ${(result.probability * 100).toFixed(1)}% (${result.probability >= 0.5 ? 'ischemic' : 'non-ischemic'})`
  const groundTruthLabel = `Ground truth: ${result.ground_truth === 1 ? 'Ischemic Stroke' : 'No Ischemic Stroke'}`
  const diceLabel = `Dice: ${result.dice_score.toFixed(3)}`
  const modelLabel = MODEL_ARCHITECTURE[model]
  ctx.fillText(`${probabilityLabel}  ·  ${groundTruthLabel}  ·  ${diceLabel}  ·  ${modelLabel}`, DOWNLOAD_GAP, 52)

  const panels: [HTMLImageElement, string][] = [
    [original, 'Original DWI slice'],
    [overlay, 'Grad-CAM heatmap'],
    [outline, 'Heatmap + expert mask outline'],
  ]

  panels.forEach(([img, label], index) => {
    const x = DOWNLOAD_GAP + index * (DOWNLOAD_PANEL_SIZE + DOWNLOAD_GAP)
    const y = DOWNLOAD_HEADER_HEIGHT + DOWNLOAD_LABEL_HEIGHT
    ctx.fillStyle = '#e2e8f0'
    ctx.font = '600 13px Inter, sans-serif'
    ctx.fillText(label, x, y - 8)
    ctx.drawImage(img, x, y, DOWNLOAD_PANEL_SIZE, DOWNLOAD_PANEL_SIZE)
  })

  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'))
  if (!blob) return

  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  const suffix = isBestSlice ? '_best-slice' : ''
  link.download = `${result.subject_id}_slice-${result.slice_index}_${model}${suffix}.png`
  document.body.appendChild(link)
  link.click()
  link.remove()
  URL.revokeObjectURL(url)
}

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

function StatCard({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return (
    <section className="rounded-md border border-stroke bg-surface px-5 py-4 shadow-sm">
      <p className="text-xs font-semibold uppercase tracking-[0.16em] text-on-surface-variant">
        {label}
      </p>
      <div className="mt-3 flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <p className="font-mono text-3xl font-semibold tracking-tighter text-on-surface">{value}</p>
        {detail && <p className="text-sm font-medium text-on-surface-variant">{detail}</p>}
      </div>
    </section>
  )
}

function ImagePanel({ title, alt, image }: { title: string; alt: string; image?: string }) {
  return (
    <section className="min-w-0">
      <h2 className="mb-3 text-base font-semibold tracking-tight text-on-surface">{title}</h2>
      <div className="aspect-square overflow-hidden rounded border border-outline-variant bg-[#0b1220]">
        {image ? (
          <img
            alt={alt}
            className="h-full w-full object-contain"
            src={`${IMAGE_DATA_PREFIX}${image}`}
          />
        ) : (
          <div className="h-full w-full animate-pulse bg-white/10" role="status" />
        )}
      </div>
    </section>
  )
}

export function GradCam() {
  const [selectedSubjectId, setSelectedSubjectId] = useState<string>()
  const [selectedSliceIndex, setSelectedSliceIndex] = useState<number>()
  const [model, setModel] = usePreferredModel()
  const [isDownloading, setIsDownloading] = useState(false)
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

  async function handleFindBestSlice() {
    if (!selectedSubjectId) return
    const { data } = await bestSliceQuery.refetch()
    if (data) setSelectedSliceIndex(data.slice_index)
  }

  async function handleDownload() {
    if (!result) return
    setIsDownloading(true)
    try {
      await downloadRenderedResult(result, model, isBestSliceSelected)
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
        <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
          <div>
            <p className="font-mono text-xs font-medium uppercase tracking-[0.16em] text-on-surface-variant">
              {selectedSubjectId ? `Case ${selectedSubjectId}` : 'Interpretability review'}
              {selectedSliceIndex !== undefined && ` · Slice ${selectedSliceIndex}`}
            </p>
            <h1 className="mt-2 text-3xl font-semibold tracking-tight text-on-surface">
              Grad-CAM Visualization
            </h1>
            <p className="mt-2 max-w-3xl text-sm leading-6 text-on-surface-variant">
              Compare the DWI slice with the continuous attention heatmap and the expert lesion-mask
              outline.
            </p>
          </div>
          <div className="grid gap-3 sm:grid-cols-4">
            <label className="grid gap-1.5 text-xs font-semibold text-on-surface">
              Case
              <select
                aria-label="Grad-CAM case"
                className="h-10 min-w-48 rounded border border-outline-variant bg-surface px-3 font-mono text-sm font-normal outline-none transition focus:border-secondary focus:ring-2 focus:ring-secondary/15"
                disabled={subjectsQuery.isLoading || subjectsQuery.isError}
                onChange={(event) => setSelectedSubjectId(event.target.value)}
                value={selectedSubjectId ?? ''}
              >
                <option value="" disabled>
                  Select a case
                </option>
                {subjects.map((subject) => (
                  <option key={subject.subject_id} value={subject.subject_id}>
                    {subject.subject_id} · {subject.split}
                  </option>
                ))}
              </select>
            </label>
            <label className="grid gap-1.5 text-xs font-semibold text-on-surface">
              Slice
              <select
                aria-label="Grad-CAM slice"
                className="h-10 rounded border border-outline-variant bg-surface px-3 font-mono text-sm font-normal outline-none transition focus:border-secondary focus:ring-2 focus:ring-secondary/15"
                disabled={slicesQuery.isLoading || slicesQuery.isError || slices.length === 0}
                onChange={(event) => setSelectedSliceIndex(Number(event.target.value))}
                value={selectedSliceIndex ?? ''}
              >
                <option value="" disabled>
                  Select a slice
                </option>
                {slices.map((slice) => (
                  <option key={slice.slice_index} value={slice.slice_index}>
                    Slice {slice.slice_index}
                  </option>
                ))}
              </select>
            </label>
            <label className="grid gap-1.5 text-xs font-semibold text-on-surface">
              Model
              <select
                className="h-10 rounded border border-outline-variant bg-surface px-3 text-sm font-normal outline-none transition focus:border-secondary focus:ring-2 focus:ring-secondary/15"
                onChange={(event) => setModel(event.target.value as ModelName)}
                value={model}
              >
                <option value="attention">Attention CNN</option>
                <option value="baseline">Baseline CNN</option>
              </select>
            </label>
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
          <section className="grid gap-4 lg:grid-cols-[1.15fr_1fr_0.9fr]">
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
          <section className="rounded-md border border-stroke bg-surface p-5 shadow-sm">
            <div className="mb-5 flex flex-col gap-1 border-b border-stroke pb-4 sm:flex-row sm:items-end sm:justify-between">
              <div>
                <p className="text-xs font-semibold uppercase tracking-[0.16em] text-secondary">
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
          <section className="rounded-md border border-stroke bg-surface px-5 py-4 shadow-sm">
            <p className="border-b border-stroke pb-3 text-xs font-semibold uppercase tracking-[0.16em] text-on-surface-variant">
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
    </div>
  )
}
