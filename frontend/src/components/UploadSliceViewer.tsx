import { useEffect, useRef, useState } from 'react'
import { useUploadGradCam } from '../hooks/useUploadGradCam'
import { ApiError, type ModelName } from '../lib/api'
import { downloadRenderedResult } from '../lib/downloadRenderedResult'
import { MODEL_ARCHITECTURE, splitTargetLayer } from '../lib/gradcamPresentation'
import { ImagePanel } from './gradcam/ImagePanel'

type UploadSliceViewerProps = {
  uploadId: string
  sliceIndex: number
  model: ModelName
  hasMask: boolean
  threshold: number
  onExpired: () => void
}

function SliceMetric({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return (
    <div className="min-w-0 border-t border-stroke pt-4">
      <dt className="text-sm text-on-surface-variant">{label}</dt>
      <dd className="mt-2 break-words text-xl font-semibold text-on-surface">{value}</dd>
      {detail && <dd className="mt-1 text-xs text-on-surface-variant">{detail}</dd>}
    </div>
  )
}

export function UploadSliceViewer({
  uploadId,
  sliceIndex,
  model,
  hasMask,
  threshold,
  onExpired,
}: UploadSliceViewerProps) {
  const query = useUploadGradCam(uploadId, sliceIndex, model)
  const [isDownloading, setIsDownloading] = useState(false)
  const [downloadError, setDownloadError] = useState<string>()
  const reportedExpiry = useRef<string | undefined>(undefined)
  const expired = query.error instanceof ApiError && query.error.status === 404

  useEffect(() => {
    const key = `${uploadId}:${sliceIndex}:${model}`
    if (expired && reportedExpiry.current !== key) {
      reportedExpiry.current = key
      onExpired()
    }
  }, [expired, model, onExpired, sliceIndex, uploadId])

  if (expired) return null
  if (query.isError) {
    return (
      <p
        className="rounded-md border border-error/30 bg-error-container/30 p-5 text-sm text-on-error-container"
        role="alert"
      >
        {query.error instanceof ApiError
          ? query.error.message
          : 'Unable to generate the Grad-CAM visualisation for this slice.'}
      </p>
    )
  }

  const result = query.data
  const loading = query.isPending
  const imageContext = `uploaded case, slice ${sliceIndex}`
  const [targetLayerPath, targetLayerDetail] = result
    ? splitTargetLayer(result.target_layer)
    : ['—', undefined]

  async function handleDownload() {
    if (!result) return
    setIsDownloading(true)
    setDownloadError(undefined)
    try {
      await downloadRenderedResult({
        title: `Uploaded case · Slice ${result.slice_index}`,
        filename: `uploaded-case_slice-${result.slice_index}_${model}.png`,
        model,
        probability: result.probability,
        threshold,
        groundTruth: hasMask ? result.ground_truth : null,
        diceScore: hasMask ? result.dice_score : null,
        originalImage: result.original_image_png,
        overlayImage: result.heatmap_overlay_png,
        outlineImage: hasMask ? result.heatmap_mask_outline_png : null,
      })
    } catch {
      setDownloadError('Unable to prepare the image download. Try again.')
    } finally {
      setIsDownloading(false)
    }
  }

  return (
    <div className="mt-6 space-y-5">
      {loading ? (
        <div className="grid gap-x-8 gap-y-4 sm:grid-cols-2">
          {Array.from({ length: hasMask ? 4 : 2 }, (_, index) => (
            <div
              className="h-24 animate-pulse border-t border-stroke bg-app-bg/40"
              role="status"
              aria-label="Loading slice statistics"
              key={index}
            />
          ))}
        </div>
      ) : (
        <dl className="grid gap-x-8 gap-y-4 sm:grid-cols-2">
          <SliceMetric
            label="Prediction probability"
            value={`${(result!.probability * 100).toFixed(1)}%`}
          />
          <SliceMetric
            label="Predicted label"
            value={result!.probability >= threshold ? 'Ischemic Stroke' : 'No Ischemic Stroke'}
            detail={`at ${threshold.toFixed(2)} threshold`}
          />
          {hasMask && (
            <>
              <SliceMetric
                label="Ground truth"
                value={
                  result!.ground_truth === null
                    ? '—'
                    : result!.ground_truth === 1
                      ? 'Ischemic Stroke'
                      : 'No Ischemic Stroke'
                }
              />
              <SliceMetric
                label="Dice coefficient"
                value={result!.dice_score === null ? '—' : result!.dice_score.toFixed(3)}
                detail={`Top ${result!.binarization_top_percent}% heatmap pixels`}
              />
            </>
          )}
        </dl>
      )}

      <section className="border-t border-stroke pt-6">
        <div className="mb-5 flex flex-wrap items-end justify-between gap-3 border-b border-stroke pb-4">
          <div>
            <p className="text-xs font-semibold normal-case tracking-normal text-secondary">
              Visual comparison
            </p>
            <p className="mt-1 text-sm text-on-surface-variant">
              All panels are generated from the current API response.
            </p>
          </div>
          <button
            className="inline-flex shrink-0 items-center justify-center rounded border border-stroke bg-surface px-3 py-1.5 text-xs font-medium text-on-surface-variant shadow-sm transition hover:bg-app-bg disabled:cursor-not-allowed disabled:opacity-50"
            disabled={!result || isDownloading}
            onClick={handleDownload}
            type="button"
          >
            {isDownloading ? 'Preparing…' : 'Download'}
          </button>
        </div>
        <div className={`grid gap-5 ${hasMask ? 'md:grid-cols-3' : 'md:grid-cols-2'}`}>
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
          {hasMask && (
            <ImagePanel
              alt={`Grad-CAM heatmap with expert mask outline for ${imageContext}`}
              image={result?.heatmap_mask_outline_png}
              title="Heatmap + expert mask outline"
            />
          )}
        </div>
        {downloadError && (
          <p className="mt-4 text-sm text-error" role="alert">
            {downloadError}
          </p>
        )}
      </section>

      <section className="border-t border-stroke pt-6">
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
    </div>
  )
}
