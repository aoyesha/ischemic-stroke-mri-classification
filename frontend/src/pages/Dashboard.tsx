import { Link } from 'react-router-dom'
import dwiPreview from '../assets/dataset-dwi.png'

import { Badge } from '../components/ui/Badge'
import { Card } from '../components/ui/Card'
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
  return value === 1 ? 'Present' : 'Absent'
}

function formatSlice(sliceIndex: number) {
  return `S-${String(sliceIndex).padStart(3, '0')}`
}

function DatasetOverview({ counts }: { counts: { label: string; value: string }[] }) {
  return (
    <section aria-label="Evaluation summary" className="border-t border-stroke px-1 pt-6 sm:px-2">
      <h2 className="text-lg font-medium text-on-surface">Dataset overview</h2>
      <dl className="mt-4 divide-y divide-stroke border-t border-stroke">
        {counts.map((item) => (
          <div className="flex items-center justify-between gap-4 py-3.5" key={item.label}>
            <dt className="text-sm text-on-surface-variant">{item.label}</dt>
            <dd className="font-mono text-base font-semibold tabular-nums text-on-surface">{item.value}</dd>
          </div>
        ))}
      </dl>
    </section>
  )
}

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

  const counts = [
    { label: 'Dataset cases', value: summary.n_cases.toLocaleString() },
    { label: 'Test slices', value: metricsQuery.data.n_test_slices.toLocaleString() },
    { label: 'Lesion present', value: lesionPositive.toLocaleString() },
    { label: 'Lesion absent', value: lesionNegative.toLocaleString() },
  ]

  return (
    <div className="mx-auto max-w-[1480px] space-y-6 pb-8">
      <section aria-label="Dashboard feature" className="glass-panel grid overflow-hidden rounded-2xl border border-stroke shadow-sm lg:grid-cols-[minmax(0,1.2fr)_minmax(320px,0.8fr)]">
        <div className="flex flex-col justify-center p-6 sm:p-8 lg:p-10">
          <p className="text-xs font-medium text-on-surface-variant">ISLES 2022 / DWI</p>
          <h1 className="mt-3 max-w-2xl text-3xl font-semibold leading-tight tracking-tight text-on-surface sm:text-4xl">
            Ischemic stroke lesion classification
          </h1>
          <p className="mt-3 max-w-2xl text-sm leading-6 text-on-surface-variant">
            Explore DWI slices, model predictions, and Grad-CAM evidence from the thesis evaluation.
          </p>
          <p className="mt-6 max-w-xl border-t border-stroke pt-4 text-xs leading-5 text-on-surface-variant">
            Metrics below use {metricsQuery.data.n_test_slices.toLocaleString()} held-out test slices from the Attention-Gated 2D CNN.
          </p>
        </div>
        <div className="dashboard-mri-stage relative flex min-h-[240px] items-center justify-center px-6 py-8 sm:min-h-[280px] lg:min-h-[320px]">
          <img src={dwiPreview} alt="Axial DWI MRI slice from the ISLES 2022 dataset" className="h-56 max-w-full object-contain sm:h-64 lg:h-72" />
        </div>
      </section>

      <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_320px]">
        <div className="min-w-0 space-y-6">
          <section className="px-1 pb-1 pt-4 sm:px-2">
            <h2 className="text-lg font-medium text-on-surface">Model performance</h2>
            <p className="mt-1 text-sm text-on-surface-variant">Attention-Gated 2D CNN · held-out test set</p>
            <dl className="mt-6 grid grid-cols-2 border-t border-stroke">
              <div className="border-r border-stroke py-5 pr-4 sm:py-6">
                <dt className="text-sm text-on-surface-variant">Accuracy</dt>
                <dd className="mt-2 text-3xl font-semibold leading-none tracking-tight tabular-nums text-on-surface sm:text-4xl">{formatPercent(metrics.accuracy)}</dd>
                <div role="progressbar" aria-label="Accuracy" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Number((metrics.accuracy * 100).toFixed(1))} className="mt-5 h-1 overflow-hidden rounded-full bg-outline-variant/50">
                  <div className="h-full rounded-full bg-on-surface" style={{ width: `${metrics.accuracy * 100}%` }} />
                </div>
              </div>
              <div className="py-5 pl-4 sm:py-6 sm:pl-6">
                <dt className="text-sm text-on-surface-variant">ROC AUC</dt>
                <dd className="mt-2 text-3xl font-semibold leading-none tracking-tight tabular-nums text-on-surface sm:text-4xl">{formatScore(metrics.roc_auc)}</dd>
                <div role="progressbar" aria-label="ROC AUC" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Number((metrics.roc_auc * 100).toFixed(1))} className="mt-5 h-1 overflow-hidden rounded-full bg-outline-variant/50">
                  <div className="h-full rounded-full bg-on-surface" style={{ width: `${metrics.roc_auc * 100}%` }} />
                </div>
              </div>
            </dl>
          </section>

          <section>
            <div className="mb-4 flex flex-wrap items-end justify-between gap-4">
              <div>
                <h2 className="text-xl font-medium text-on-surface">Sample test predictions</h2>
                <p className="mt-1 text-sm text-on-surface-variant">Five slices sampled from the first 50 held-out test records</p>
              </div>
              <Link to="/predictions" className="inline-flex min-h-10 items-center justify-center rounded-lg border border-outline-variant bg-surface px-4 text-sm font-medium text-on-surface shadow-sm hover:bg-row-hover">View all predictions →</Link>
            </div>
            <Table className="min-w-[680px]">
              <TableHeader><TableRow><TableHead>Case ID</TableHead><TableHead>Slice</TableHead><TableHead>Prediction</TableHead><TableHead>Probability</TableHead><TableHead>Ground truth</TableHead></TableRow></TableHeader>
              <TableBody>
                {samples.map((record) => (
                  <TableRow key={`${record.case_id}-${record.slice_index}`}>
                    <TableCell className="whitespace-nowrap font-mono text-xs">{record.case_id}</TableCell>
                    <TableCell className="whitespace-nowrap font-mono text-xs">{formatSlice(record.slice_index)}</TableCell>
                    <TableCell><Badge variant={record.predicted_label_default === 1 ? 'error' : 'neutral'}>{labelText(record.predicted_label_default)}</Badge></TableCell>
                    <TableCell className="font-mono text-xs tabular-nums">{(record.probability * 100).toFixed(1)}%</TableCell>
                    <TableCell><Badge variant={record.ground_truth === 1 ? 'error' : 'neutral'}>{labelText(record.ground_truth)}</Badge></TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </section>
        </div>

        <aside className="min-w-0 space-y-5">
          <section className="px-1 pt-4 sm:px-2">
            <h2 className="text-lg font-medium text-on-surface">Inference pipeline</h2>
            <p className="mt-1 text-sm text-on-surface-variant">From source volume to interpretable prediction</p>
            <ol className="mt-5 divide-y divide-stroke border-t border-stroke">
              {PIPELINE_STEPS.map((step) => (
                <li className="flex items-center gap-3 py-3" key={step.title}>
                  <span className="flex h-8 w-8 flex-none items-center justify-center text-on-surface-variant"><step.Icon /></span>
                  <div className="min-w-0">
                    <p className="text-sm font-medium text-on-surface">{step.title}</p>
                    <p className="mt-0.5 text-xs text-on-surface-variant">{step.detail}</p>
                  </div>
                </li>
              ))}
            </ol>
          </section>

          <DatasetOverview counts={counts} />
        </aside>
      </div>
    </div>
  )
}
