import { useState } from 'react'
import type { ModelName, UploadCaseResponse, UploadSliceSummary } from '../lib/api'
import { Badge } from './ui/Badge'
import { StatTile } from './ui/StatTile'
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

export function UploadCaseResults({ result, onExpired, onDelete, onUploadAnother, isDeleting, deleteError }: UploadCaseResultsProps) {
  const { has_mask: hasMask, slices } = result
  const [model, setModel] = useState<ModelName>('attention')
  const [thresholdMode, setThresholdMode] = useState<ThresholdMode>('default')
  const [threshold, setThreshold] = useState(result.default_threshold)
  const [selectedSliceIndex, setSelectedSliceIndex] = useState(() =>
    highestProbabilitySlice(slices, model),
  )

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
    <div className="space-y-6">
      <p
        className="rounded-md border border-stroke bg-app-bg px-4 py-3 text-sm leading-6 text-on-surface-variant"
        role="note"
      >
        {result.notice}
      </p>

      <div className="flex flex-wrap items-center gap-3">
        <button
          className="rounded border border-error/40 bg-surface px-4 py-2 text-sm font-medium text-error transition hover:bg-error-container disabled:opacity-50"
          disabled={isDeleting}
          onClick={onDelete}
          type="button"
        >
          Delete upload
        </button>
        <span className="text-xs text-on-surface-variant">
          Kept in memory for up to {inactivityPeriod(result.expires_in_seconds)} of inactivity
        </span>
        <button
          className="rounded border border-stroke bg-surface px-4 py-2 text-sm font-medium text-on-surface transition hover:bg-app-bg disabled:opacity-50"
          disabled={isDeleting}
          onClick={onUploadAnother}
          type="button"
        >
          Upload another case
        </button>
      </div>
      {deleteError && <p role="alert" className="text-sm text-error">{deleteError}</p>}

      {result.warnings.length > 0 && (
        <section
          aria-label="Upload warnings"
          className="space-y-2 rounded-md border border-error/30 bg-error-container px-4 py-3 text-sm leading-6 text-on-error-container"
        >
          <h2 className="font-semibold">Check these before relying on the result</h2>
          <ul className="list-disc space-y-1 pl-5">
            {result.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </section>
      )}

      <div className={`grid gap-4 sm:grid-cols-2 ${hasMask ? 'lg:grid-cols-3' : ''}`}>
        <StatTile
          label={`Usable brain-tissue slices of ${result.n_total_slices}`}
          value={<span className="font-mono">{result.n_usable_slices}</span>}
        />
        <StatTile label="Expert lesion mask" value={hasMask ? 'Provided' : 'Not provided'} />
        {hasMask && (
          <StatTile
            label="Lesion-positive slices (expert mask)"
            value={<span className="font-mono">{lesionSliceCount}</span>}
          />
        )}
      </div>

      <section className="glass-panel grid gap-6 rounded-md border border-stroke bg-surface p-5 shadow-sm lg:grid-cols-2">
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
                className={`rounded px-3 py-2.5 text-sm font-semibold transition active:translate-y-px ${
                  model === value
                    ? 'bg-secondary text-on-secondary shadow-sm'
                    : 'text-on-surface-variant hover:text-on-surface'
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
        <div>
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
        <section
          aria-label="Selected slice"
          className="glass-panel rounded-md border border-stroke bg-surface p-5 shadow-sm"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <p className="font-mono text-xs font-medium normal-case tracking-normal text-on-surface-variant">
                Slice {selectedSlice.slice_index} · {MODEL_LABELS[model]}
              </p>
              <h2 className="mt-1 text-xl font-semibold tracking-normal text-on-surface">
                Selected slice
              </h2>
            </div>
            <button
              className="inline-flex h-10 items-center justify-center rounded border border-outline-variant bg-surface px-3 text-sm font-medium text-on-surface-variant shadow-sm transition hover:bg-app-bg"
              onClick={() => setSelectedSliceIndex(highestProbabilitySlice(slices, model))}
              type="button"
            >
              Highest probability
            </button>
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
        <div className="max-h-[28rem] overflow-auto rounded border border-stroke bg-surface">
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
