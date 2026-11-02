import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import type { ModelName, UploadCaseResponse, UploadSliceSummary } from '../lib/api'
import { BlurredDropdown } from './ui/BlurredDropdown'
import { Badge } from './ui/Badge'
import { TableBody, TableCell, TableHead, TableHeader, TableRow } from './ui/Table'
import { ThresholdSlider, type ThresholdMode } from './ui/ThresholdSlider'
import { UploadSliceViewer } from './UploadSliceViewer'

const MODEL_LABELS: Record<ModelName, string> = {
  attention: 'Attention-Gated 2D CNN',
  baseline: 'Baseline 2D CNN',
}

function probabilityOf(slice: UploadSliceSummary, model: ModelName): number {
  return model === 'attention' ? slice.attention_probability : slice.baseline_probability
}

function highestProbabilitySlice(
  slices: UploadSliceSummary[],
  model: ModelName,
): number | undefined {
  if (slices.length === 0) return undefined
  return slices.reduce((best, slice) =>
    probabilityOf(slice, model) > probabilityOf(best, model) ? slice : best,
  ).slice_index
}

function labelText(value: number) {
  return value === 1 ? 'PRESENT' : 'ABSENT'
}

function ProbabilityBar({ probability, predicted }: { probability: number; predicted: number }) {
  return (
    <div className="flex min-w-32 items-center gap-2">
      <span className="w-10 font-mono text-xs font-semibold text-on-surface">
        {probability.toFixed(2)}
      </span>
      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-stroke">
        <div
          className={`h-full rounded-full ${predicted === 1 ? 'bg-error' : 'bg-on-surface-variant'}`}
          style={{ width: `${Math.max(3, probability * 100)}%` }}
        />
      </div>
    </div>
  )
}

type UploadCaseResultsProps = {
  result: UploadCaseResponse
  onExpired: () => void
  onDelete: () => void
  onUploadAnother: () => void
  isDeleting: boolean
  deleteError?: string
}

function inactivityPeriod(seconds: number): string {
  if (seconds % 60 === 0) {
    const minutes = seconds / 60
    return `${minutes} ${minutes === 1 ? 'minute' : 'minutes'}`
  }
  return `${seconds} ${seconds === 1 ? 'second' : 'seconds'}`
}

type ConfirmationAction = 'delete' | 'replace'

function ConfirmUploadActionDialog({
  action,
  onCancel,
  onConfirm,
}: {
  action: ConfirmationAction
  onCancel: () => void
  onConfirm: () => void
}) {
  const cancelRef = useRef<HTMLButtonElement>(null)
  const confirmRef = useRef<HTMLButtonElement>(null)
  const replacing = action === 'replace'

  useEffect(() => {
    const previousFocus =
      document.activeElement instanceof HTMLElement ? document.activeElement : null
    cancelRef.current?.focus()

    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        event.preventDefault()
        onCancel()
      }
      if (event.key === 'Tab') {
        if (event.shiftKey && document.activeElement === cancelRef.current) {
          event.preventDefault()
          confirmRef.current?.focus()
        } else if (!event.shiftKey && document.activeElement === confirmRef.current) {
          event.preventDefault()
          cancelRef.current?.focus()
        }
      }
    }

    document.addEventListener('keydown', handleKeyDown)
    return () => {
      document.removeEventListener('keydown', handleKeyDown)
      previousFocus?.focus()
    }
  }, [onCancel])

  return createPortal(
    <div className="fixed inset-0 z-[80] flex items-center justify-center p-4">
      <button
        aria-label="Dismiss confirmation"
        className="absolute inset-0 bg-black/40 backdrop-blur-sm"
        onClick={onCancel}
        tabIndex={-1}
        type="button"
      />
      <section
        aria-describedby="confirm-upload-action-description"
        aria-labelledby="confirm-upload-action-title"
        aria-modal="true"
        className="relative w-full max-w-sm rounded-xl border border-stroke bg-surface p-6 shadow-2xl"
        role="alertdialog"
      >
        <h2 className="text-xl font-semibold text-on-surface" id="confirm-upload-action-title">
          {replacing ? 'Upload another case?' : 'Delete upload?'}
        </h2>
        <p
          className="mt-3 text-sm leading-6 text-on-surface-variant"
          id="confirm-upload-action-description"
        >
          {replacing
            ? 'The current upload and its generated results will be removed before you choose new files.'
            : 'This removes the uploaded case and its generated results. Upload the files again to analyze this case later.'}
        </p>
        <div className="mt-6 flex justify-end gap-2">
          <button
            className="rounded border border-stroke bg-surface px-4 py-2 text-sm font-medium text-on-surface transition hover:bg-row-hover"
            onClick={onCancel}
            ref={cancelRef}
            type="button"
          >
            Cancel
          </button>
          <button
            className={`rounded px-4 py-2 text-sm font-medium transition hover:brightness-90 ${replacing ? 'bg-secondary text-on-secondary' : 'bg-error text-white'}`}
            onClick={onConfirm}
            ref={confirmRef}
            type="button"
          >
            {replacing ? 'Continue to upload' : 'Confirm delete'}
          </button>
        </div>
      </section>
    </div>,
    document.body,
  )
}

export function UploadCaseResults({
  result,
  onExpired,
  onDelete,
  onUploadAnother,
  isDeleting,
  deleteError,
}: UploadCaseResultsProps) {
  const { has_mask: hasMask, slices } = result
  const [model, setModel] = useState<ModelName>('attention')
  const [thresholdMode, setThresholdMode] = useState<ThresholdMode>('default')
  const [threshold, setThreshold] = useState(result.default_threshold)
  const [selectedSliceIndex, setSelectedSliceIndex] = useState(() =>
    highestProbabilitySlice(slices, model),
  )
  const [confirmationAction, setConfirmationAction] = useState<ConfirmationAction | null>(null)

  const f1Threshold = result.f1_optimized_thresholds[model]
  const selectedSlice = slices.find((slice) => slice.slice_index === selectedSliceIndex)
  const lesionSliceCount = slices.filter((slice) => slice.label === 1).length

  function changeThreshold(value: number) {
    setThreshold(value)
    if (Math.abs(value - result.default_threshold) < 0.001) setThresholdMode('default')
    else if (Math.abs(value - f1Threshold) < 0.001) setThresholdMode('f1')
    else setThresholdMode('custom')
  }

  function changeThresholdMode(mode: ThresholdMode) {
    if (mode === 'custom') return
    setThresholdMode(mode)
    setThreshold(mode === 'f1' ? f1Threshold : result.default_threshold)
  }

  function changeModel(nextModel: ModelName) {
    setModel(nextModel)
    // The F1-optimized threshold is per model, so follow it when the model changes.
    if (thresholdMode === 'f1') setThreshold(result.f1_optimized_thresholds[nextModel])
  }

  return (
    <div className="space-y-9">
      {confirmationAction && (
        <ConfirmUploadActionDialog
          action={confirmationAction}
          onCancel={() => setConfirmationAction(null)}
          onConfirm={() => {
            const action = confirmationAction
            setConfirmationAction(null)
            if (action === 'delete') onDelete()
            else onUploadAnother()
          }}
        />
      )}
      <p
        className="max-w-3xl border-l-2 border-outline-variant py-1 pl-4 text-sm leading-6 text-on-surface-variant"
        role="note"
      >
        {result.notice}
      </p>

      <div className="flex flex-wrap items-center gap-3">
        <button
          className="rounded border border-stroke bg-surface px-4 py-2 text-sm font-medium text-on-surface transition hover:bg-app-bg disabled:opacity-50"
          disabled={isDeleting}
          onClick={() => setConfirmationAction('replace')}
          type="button"
        >
          Upload another case
        </button>
        <span className="text-xs text-on-surface-variant">
          Kept in memory for up to {inactivityPeriod(result.expires_in_seconds)} of inactivity
        </span>
        <button
          className="ml-auto rounded border border-error/40 bg-surface px-4 py-2 text-sm font-medium text-error transition hover:bg-error-container disabled:opacity-50"
          disabled={isDeleting}
          onClick={() => setConfirmationAction('delete')}
          type="button"
        >
          Delete upload
        </button>
      </div>
      {deleteError && (
        <p role="alert" className="text-sm text-error">
          {deleteError}
        </p>
      )}

      {result.warnings.length > 0 && (
        <section
          aria-label="Upload warnings"
          className="space-y-2 border-l-2 border-error py-1 pl-4 text-sm leading-6 text-on-error-container"
        >
          <h2 className="font-semibold">Check these before relying on the result</h2>
          <ul className="list-disc space-y-1 pl-5">
            {result.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </section>
      )}

      <dl
        className={`grid gap-y-5 border-y border-stroke py-6 sm:grid-cols-2 ${hasMask ? 'lg:grid-cols-3' : ''}`}
      >
        <div className="min-w-0 sm:pr-6">
          <dt className="text-sm text-on-surface-variant">
            Usable brain-tissue slices of {result.n_total_slices}
          </dt>
          <dd className="mt-2 font-mono text-2xl font-semibold text-on-surface">
            {result.n_usable_slices}
          </dd>
        </div>
        <div className="min-w-0 border-t border-stroke pt-5 sm:border-l sm:border-t-0 sm:py-0 sm:pl-6 lg:pr-6">
          <dt className="text-sm text-on-surface-variant">Expert lesion mask</dt>
          <dd className="mt-2 text-2xl font-semibold text-on-surface">
            {hasMask ? 'Provided' : 'Not provided'}
          </dd>
        </div>
        {hasMask && (
          <div className="min-w-0 border-t border-stroke pt-5 sm:col-span-2 lg:col-span-1 lg:border-l lg:border-t-0 lg:py-0 lg:pl-6">
            <dt className="text-sm text-on-surface-variant">
              Lesion-positive slices (expert mask)
            </dt>
            <dd className="mt-2 font-mono text-2xl font-semibold text-on-surface">
              {lesionSliceCount}
            </dd>
          </div>
        )}
      </dl>

      <section className="grid gap-7 border-b border-stroke pb-8 lg:grid-cols-2 lg:gap-0">
        <div className="space-y-3">
          <p className="text-sm font-medium text-on-surface">Classifier</p>
          <div
            aria-label="Classifier model"
            className="grid grid-cols-2 rounded border border-stroke bg-app-bg p-1"
            role="radiogroup"
          >
            {(['attention', 'baseline'] as const).map((value) => (
              <button
                aria-checked={model === value}
                className={`classifier-mode-button rounded px-3 py-2.5 text-sm font-semibold ${
                  model === value
                    ? 'classifier-mode-active bg-secondary text-on-secondary shadow-sm'
                    : 'classifier-mode-inactive text-on-surface-variant'
                }`}
                key={value}
                onClick={() => changeModel(value)}
                role="radio"
                type="button"
              >
                {MODEL_LABELS[value]}
              </button>
            ))}
          </div>
        </div>
        <div className="border-t border-stroke pt-7 lg:border-l lg:border-t-0 lg:py-0 lg:pl-8">
          <ThresholdSlider
            label="Decision threshold"
            mode={thresholdMode}
            onChange={changeThreshold}
            onModeChange={changeThresholdMode}
            value={threshold}
          />
          <p className="mt-2 text-xs text-on-surface-variant">
            F1-optimized for this model:{' '}
            <span className="font-mono font-semibold text-on-surface">
              {f1Threshold.toFixed(2)}
            </span>
          </p>
        </div>
      </section>

      {selectedSlice && (
        <section aria-label="Selected slice" className="border-b border-stroke pb-8">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <p className="font-mono text-xs font-medium normal-case tracking-normal text-on-surface-variant">
                Slice {selectedSlice.slice_index} · {MODEL_LABELS[model]}
              </p>
              <h2 className="mt-1 text-xl font-semibold tracking-normal text-on-surface">
                Selected slice
              </h2>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <BlurredDropdown
                ariaLabel="Select slice"
                className="w-36"
                onChange={(value) => setSelectedSliceIndex(Number(value))}
                options={slices.map((slice) => ({
                  value: String(slice.slice_index),
                  label: `Slice ${slice.slice_index}`,
                }))}
                value={String(selectedSlice.slice_index)}
              />
              <button
                className="inline-flex h-11 items-center justify-center rounded border border-outline-variant bg-surface px-3 text-sm font-medium text-on-surface-variant shadow-sm transition hover:bg-app-bg"
                onClick={() => setSelectedSliceIndex(highestProbabilitySlice(slices, model))}
                type="button"
              >
                Highest probability
              </button>
            </div>
          </div>
          <UploadSliceViewer
            uploadId={result.upload_id}
            sliceIndex={selectedSlice.slice_index}
            model={model}
            hasMask={hasMask}
            threshold={threshold}
            onExpired={onExpired}
          />
        </section>
      )}

      <section aria-label="Usable slices" className="space-y-3">
        <h2 className="text-lg font-semibold tracking-normal text-on-surface">Usable slices</h2>
        <div className="max-h-[28rem] overflow-auto border-y border-stroke">
          <table className="w-full border-collapse text-sm">
            <TableHeader className="z-10">
              <tr>
                <TableHead>Slice</TableHead>
                <TableHead>Probability</TableHead>
                <TableHead>Prediction</TableHead>
                {hasMask && (
                  <>
                    <TableHead>Ground truth</TableHead>
                    <TableHead className="text-right">Lesion pixels</TableHead>
                    <TableHead>Result</TableHead>
                  </>
                )}
              </tr>
            </TableHeader>
            <TableBody>
              {slices.map((slice) => {
                const probability = probabilityOf(slice, model)
                const predicted = probability >= threshold ? 1 : 0
                const isSelected = slice.slice_index === selectedSliceIndex
                return (
                  <TableRow
                    className={`cursor-pointer ${isSelected ? 'bg-table-header' : ''}`}
                    key={slice.slice_index}
                    onClick={() => setSelectedSliceIndex(slice.slice_index)}
                  >
                    <TableCell>
                      <button
                        aria-pressed={isSelected}
                        className="font-mono text-xs font-semibold text-on-surface aria-pressed:text-secondary"
                        type="button"
                      >
                        Slice {slice.slice_index}
                      </button>
                    </TableCell>
                    <TableCell>
                      <ProbabilityBar predicted={predicted} probability={probability} />
                    </TableCell>
                    <TableCell>
                      <Badge variant={predicted === 1 ? 'error' : 'neutral'}>
                        {labelText(predicted)}
                      </Badge>
                    </TableCell>
                    {hasMask && slice.label !== null && (
                      <>
                        <TableCell>
                          <Badge variant={slice.label === 1 ? 'error' : 'neutral'}>
                            {labelText(slice.label)}
                          </Badge>
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">
                          {slice.lesion_pixel_count}
                        </TableCell>
                        <TableCell>
                          <Badge variant={predicted === slice.label ? 'success' : 'error'}>
                            {predicted === slice.label ? 'Correct' : 'Incorrect'}
                          </Badge>
                        </TableCell>
                      </>
                    )}
                  </TableRow>
                )
              })}
            </TableBody>
          </table>
        </div>
      </section>
    </div>
  )
}
