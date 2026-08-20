import { Link } from 'react-router-dom'

import { Badge } from '../components/ui/Badge'
import { Card } from '../components/ui/Card'
import { StatTile } from '../components/ui/StatTile'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '../components/ui/Table'
import { useDatasetSummary, useMetrics, usePredictions } from '../hooks'
import type { PredictionRecord } from '../lib/api'

const MODEL = 'attention' as const
const SAMPLE_POOL_SIZE = 50
const SAMPLE_DISPLAY_SIZE = 5

function formatPercent(value: number) {
  return `${(value * 100).toFixed(1)}%`
}

function formatScore(value: number) {
  return value.toFixed(3)
}

function labelText(value: number) {
  return value === 1 ? 'PRESENT' : 'ABSENT'
}

function formatSlice(sliceIndex: number) {
  return `S-${String(sliceIndex).padStart(3, '0')}`
}

/**
 * The predictions API returns rows ordered by case/slice, so a plain first
 * page tends to be one long run of the same ground truth. Pick a mix of
 * present/absent examples (still real records, not fabricated) so the
 * dashboard sample actually represents the model's range.
 */
function pickRepresentativeSample(
  records: PredictionRecord[],
  size: number,
): PredictionRecord[] {
  const present = records.filter((record) => record.ground_truth === 1)
  const absent = records.filter((record) => record.ground_truth === 0)

  const presentCount = Math.min(Math.floor(size / 2), present.length)
  const absentCount = Math.min(size - presentCount, absent.length)

  const picked = new Set([...present.slice(0, presentCount), ...absent.slice(0, absentCount)])

  return records.filter((record) => picked.has(record))
}

function DatasetIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" className="h-5 w-5" aria-hidden="true">
      <path d="M4 6.5A1.5 1.5 0 0 1 5.5 5h4l2 2.5h7A1.5 1.5 0 0 1 20 9v8.5A1.5 1.5 0 0 1 18.5 19h-13A1.5 1.5 0 0 1 4 17.5z" />
    </svg>
  )
}

function SliceExtractIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" className="h-5 w-5" aria-hidden="true">
      <path d="m12 4 8 4-8 4-8-4z" />
      <path d="m4 12 8 4 8-4" />
      <path d="m4 16 8 4 8-4" />
    </svg>
  )
}

function PreprocessIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" className="h-5 w-5" aria-hidden="true">
      <path d="M4 7h10" />
      <path d="M18 7h2" />
      <circle cx="16" cy="7" r="2" />
      <path d="M4 12h2" />
      <path d="M10 12h10" />
      <circle cx="8" cy="12" r="2" />
      <path d="M4 17h8" />
      <path d="M16 17h4" />
      <circle cx="14" cy="17" r="2" />
    </svg>
  )
}

function ModelIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" className="h-5 w-5" aria-hidden="true">
      <rect x="7" y="7" width="10" height="10" rx="1" />
      <path d="M9 3v3M12 3v3M15 3v3M9 18v3M12 18v3M15 18v3M3 9h3M3 12h3M3 15h3M18 9h3M18 12h3M18 15h3" />
    </svg>
  )
}

function PredictionIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" className="h-5 w-5" aria-hidden="true">
      <rect x="6" y="4" width="12" height="16" rx="1.5" />
      <path d="M9 4h6v2H9z" />
      <path d="m9 13 2 2 4-4" />
    </svg>
  )
}

function GradCamStepIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" className="h-5 w-5" aria-hidden="true">
      <path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7-10-7-10-7z" />
      <circle cx="12" cy="12" r="3" />
    </svg>
  )
}

function ChevronIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" className="h-4 w-4 shrink-0 text-outline-variant" aria-hidden="true">
      <path d="m9 6 6 6-6 6" />
    </svg>
  )
}

const PIPELINE_STEPS = [
  { Icon: DatasetIcon, title: 'ISLES 2022', detail: 'Dataset Source' },
  { Icon: SliceExtractIcon, title: '3D to 2D', detail: 'Axial Slice Extract' },
  { Icon: PreprocessIcon, title: 'Preprocess', detail: 'Normalization' },
  { Icon: ModelIcon, title: 'AG-2D CNN', detail: 'Core Model' },
  { Icon: PredictionIcon, title: 'Prediction', detail: 'Binary Label' },
  { Icon: GradCamStepIcon, title: 'Grad-CAM', detail: 'Interpretability' },
] as const

export function Dashboard() {
  const summaryQuery = useDatasetSummary()
  const metricsQuery = useMetrics(MODEL)
  const predictionsQuery = usePredictions(MODEL, 1, SAMPLE_POOL_SIZE)

  const isLoading =
    summaryQuery.isLoading || metricsQuery.isLoading || predictionsQuery.isLoading

  if (isLoading) {
    return (
      <div className="p-container-padding">
        <Card className="p-container-padding">
          <p className="font-medium text-on-surface">Loading dashboard…</p>

          <p className="mt-stack-sm text-sm text-on-surface-variant">
            Retrieving dataset, model, and prediction summaries.
          </p>
        </Card>
      </div>
    )
  }

  const error = summaryQuery.error || metricsQuery.error || predictionsQuery.error

  if (error || !summaryQuery.data || !metricsQuery.data || !predictionsQuery.data) {
    return (
      <div className="p-container-padding">
        <Card className="!border-error p-container-padding">
          <p className="font-medium text-error">Unable to load the dashboard</p>

          <p className="mt-stack-sm text-sm text-on-surface-variant">
            {error instanceof Error
              ? error.message
              : 'The dataset, metrics, or predictions API did not return the expected data.'}
          </p>
        </Card>
      </div>
    )
  }

  const summary = summaryQuery.data
  const metrics = metricsQuery.data.default_threshold_metrics
  const samples = pickRepresentativeSample(predictionsQuery.data.items, SAMPLE_DISPLAY_SIZE)

  const lesionPositive = metrics.tp + metrics.fn
  const lesionNegative = metrics.tn + metrics.fp

  return (
    <div className="space-y-stack-lg p-container-padding">
      <div>
        <h1 className="text-3xl font-semibold text-on-surface">
          Ischemic Stroke Lesion Classification
        </h1>

        <p className="mt-stack-sm text-on-surface-variant">
          Attention-Gated 2D CNN with Grad-CAM for anomaly detection in DWI MRI scans.
        </p>

        <p className="mt-stack-sm text-sm text-on-surface-variant">
          Figures below are computed live from the Attention-Gated 2D CNN's held-out
          ISLES-2022 test-split evaluation ({metricsQuery.data.n_test_slices.toLocaleString()}{' '}
          slices).
        </p>
      </div>

      <div className="grid grid-cols-2 gap-stack-md sm:grid-cols-3 lg:grid-cols-6">
        <StatTile value={summary.n_cases} label="Total Cases" />
        <StatTile value={metricsQuery.data.n_test_slices.toLocaleString()} label="Test Slices" />
        <StatTile value={lesionPositive.toLocaleString()} label="Lesion-Positive" />
        <StatTile value={lesionNegative.toLocaleString()} label="Lesion-Negative" />
        <StatTile value={formatPercent(metrics.accuracy)} label="Accuracy" />
        <StatTile value={formatScore(metrics.roc_auc)} label="Model AUC" />
      </div>

      <Card className="overflow-hidden p-0">
        <div className="flex items-center justify-between border-b border-stroke px-container-padding py-stack-md">
          <div>
            <h2 className="text-lg font-semibold text-on-surface">
              Sample Test-Set Predictions
            </h2>

            <p className="mt-stack-sm text-sm text-on-surface-variant">
              A representative slice of the held-out test set, not a persisted analysis log.
            </p>
          </div>

          <Link
            to="/predictions"
            className="shrink-0 text-sm font-medium text-medical-blue hover:underline"
          >
            View All →
          </Link>
        </div>

        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Case ID</TableHead>
              <TableHead>Slice</TableHead>
              <TableHead>Prediction</TableHead>
              <TableHead>Prob.</TableHead>
              <TableHead>Ground Truth</TableHead>
            </TableRow>
          </TableHeader>

          <TableBody>
            {samples.map((record) => (
              <TableRow key={`${record.case_id}-${record.slice_index}`}>
                <TableCell className="whitespace-nowrap font-mono text-xs">
                  {record.case_id}
                </TableCell>

                <TableCell className="whitespace-nowrap font-mono text-xs">
                  {formatSlice(record.slice_index)}
                </TableCell>

                <TableCell>
                  <Badge variant={record.predicted_label_default === 1 ? 'error' : 'neutral'}>
                    {labelText(record.predicted_label_default)}
                  </Badge>
                </TableCell>

                <TableCell className="font-mono text-xs">
                  {(record.probability * 100).toFixed(1)}%
                </TableCell>

                <TableCell>
                  <Badge variant={record.ground_truth === 1 ? 'error' : 'neutral'}>
                    {labelText(record.ground_truth)}
                  </Badge>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </Card>

      <Card className="p-container-padding">
        <h2 className="text-lg font-semibold text-on-surface">Inference Pipeline Architecture</h2>

        <div className="mt-stack-lg flex items-center gap-stack-sm overflow-x-auto pb-stack-sm">
          {PIPELINE_STEPS.map((step, index) => (
            <div className="flex items-center gap-stack-sm" key={step.title}>
              <div className="flex w-28 flex-none flex-col items-center gap-stack-sm text-center">
                <span className="flex h-12 w-12 items-center justify-center rounded-full border border-stroke text-medical-blue">
                  <step.Icon />
                </span>

                <div>
                  <p className="text-sm font-semibold text-on-surface">{step.title}</p>
                  <p className="text-xs text-on-surface-variant">{step.detail}</p>
                </div>
              </div>

              {index < PIPELINE_STEPS.length - 1 && <ChevronIcon />}
            </div>
          ))}
        </div>
      </Card>
    </div>
  )
}
