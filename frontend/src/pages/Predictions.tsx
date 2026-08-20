import { useMemo, useState } from 'react'
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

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
import { ThresholdSlider } from '../components/ui/ThresholdSlider'
import type { ThresholdMode } from '../components/ui/ThresholdSlider'
import { useAllPredictions, useMetrics } from '../hooks'
import { usePreferredModel } from '../hooks/usePreferredModel'
import type { PredictionRecord } from '../lib/api'

type PredictedFilter = 'all' | 'present' | 'absent'
type StatusFilter = 'all' | 'correct' | 'incorrect'

type DistributionPoint = {
  probability: number
  absent: number
  present: number
}

const MODEL_LABELS = {
  attention: 'Attention-Gated 2D CNN',
  baseline: 'Baseline 2D CNN',
} as const

const DEFAULT_THRESHOLD = 0.5
const TABLE_PAGE_SIZE = 5

const KDE_POINT_COUNT = 50
const KDE_BANDWIDTH = 0.065

/*
 * Produces a KDE-like probability-density shape from the real test
 * probabilities. No prediction values are fabricated.
 */
function buildDistribution(
  records: PredictionRecord[],
): DistributionPoint[] {
  const absentProbabilities = records
    .filter((record) => record.ground_truth === 0)
    .map((record) => record.probability)

  const presentProbabilities = records
    .filter((record) => record.ground_truth === 1)
    .map((record) => record.probability)

  function gaussian(distance: number) {
    const scaled = distance / KDE_BANDWIDTH
    return Math.exp(-0.5 * scaled * scaled)
  }

  const points = Array.from(
    { length: KDE_POINT_COUNT },
    (_, index) => {
      const probability = index / (KDE_POINT_COUNT - 1)

      const absent =
        absentProbabilities.length > 0
          ? absentProbabilities.reduce(
              (sum, item) => sum + gaussian(probability - item),
              0,
            ) / absentProbabilities.length
          : 0

      const present =
        presentProbabilities.length > 0
          ? presentProbabilities.reduce(
              (sum, item) => sum + gaussian(probability - item),
              0,
            ) / presentProbabilities.length
          : 0

      return {
        probability,
        absent,
        present,
      }
    },
  )

  const maxValue = Math.max(
    0.000001,
    ...points.flatMap((point) => [point.absent, point.present]),
  )

  return points.map((point) => ({
    probability: point.probability,
    absent: point.absent / maxValue,
    present: point.present / maxValue,
  }))
}

function labelText(value: number) {
  return value === 1 ? 'PRESENT' : 'ABSENT'
}

function ThresholdIcon() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      className="h-4 w-4"
      aria-hidden="true"
    >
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

function FilterIcon() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      className="h-4 w-4"
      aria-hidden="true"
    >
      <path d="M4 6h16" />
      <path d="M7 11h10" />
      <path d="M10 16h4" />
    </svg>
  )
}

function CorrectIcon() {
  return (
    <span
      title="Correct prediction"
      className="inline-flex h-5 w-5 items-center justify-center rounded-full border border-teal text-teal"
    >
      <svg
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2.4"
        className="h-3 w-3"
      >
        <path d="m6.5 12.5 3 3 8-8" />
      </svg>
    </span>
  )
}

function IncorrectIcon() {
  return (
    <span
      title="Incorrect prediction"
      className="inline-flex h-5 w-5 items-center justify-center rounded-full border border-error text-error"
    >
      <svg
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2.2"
        className="h-3 w-3"
      >
        <path d="m8 8 8 8" />
        <path d="m16 8-8 8" />
      </svg>
    </span>
  )
}

function ActionIcon() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      className="h-4 w-4"
      aria-hidden="true"
    >
      <path d="M5 4h10l4 4v12H5z" />
      <path d="M15 4v5h5" />
      <path d="m8 16 3-3 2 2 2-3 2 3" />
      <circle cx="9" cy="9.5" r="1" />
    </svg>
  )
}

const selectClassName =
  'h-8 rounded border border-stroke bg-surface px-2.5 text-xs font-medium text-on-surface-variant outline-none transition hover:bg-app-bg focus:border-medical-blue'

export function Predictions() {
  const [model] = usePreferredModel()

  const [threshold, setThreshold] = useState(DEFAULT_THRESHOLD)
  const [thresholdMode, setThresholdMode] =
    useState<ThresholdMode>('default')

  const [caseFilter, setCaseFilter] = useState('all')

  const [predictedFilter, setPredictedFilter] =
    useState<PredictedFilter>('all')

  const [statusFilter, setStatusFilter] =
    useState<StatusFilter>('all')

  const [page, setPage] = useState(1)

  const predictionsQuery = useAllPredictions(model)
  const metricsQuery = useMetrics(model)

  const records = useMemo(
    () => predictionsQuery.data?.items ?? [],
    [predictionsQuery.data],
  )

  const f1Threshold =
    metricsQuery.data?.f1_optimized_threshold_metrics.threshold ??
    predictionsQuery.data?.f1OptimizedThreshold ??
    DEFAULT_THRESHOLD

  const caseIds = useMemo(() => {
    return Array.from(
      new Set(records.map((record) => record.case_id)),
    ).sort()
  }, [records])

  const distribution = useMemo(
    () => buildDistribution(records),
    [records],
  )

  const filteredRecords = useMemo(() => {
    return records.filter((record) => {
      const predicted =
        record.probability >= threshold ? 1 : 0

      const correct =
        predicted === record.ground_truth

      if (
        caseFilter !== 'all' &&
        record.case_id !== caseFilter
      ) {
        return false
      }

      if (
        predictedFilter === 'present' &&
        predicted !== 1
      ) {
        return false
      }

      if (
        predictedFilter === 'absent' &&
        predicted !== 0
      ) {
        return false
      }

      if (
        statusFilter === 'correct' &&
        !correct
      ) {
        return false
      }

      if (
        statusFilter === 'incorrect' &&
        correct
      ) {
        return false
      }

      return true
    })
  }, [
    records,
    threshold,
    caseFilter,
    predictedFilter,
    statusFilter,
  ])

  const pageCount = Math.max(
    1,
    Math.ceil(filteredRecords.length / TABLE_PAGE_SIZE),
  )

  const safePage = Math.min(page, pageCount)

  const pageRecords = filteredRecords.slice(
    (safePage - 1) * TABLE_PAGE_SIZE,
    safePage * TABLE_PAGE_SIZE,
  )

  const firstVisible =
    filteredRecords.length === 0
      ? 0
      : (safePage - 1) * TABLE_PAGE_SIZE + 1

  const lastVisible = Math.min(
    safePage * TABLE_PAGE_SIZE,
    filteredRecords.length,
  )

  const thresholdPercent =
    Math.max(0, Math.min(1, threshold)) * 100

  function applyDefaultThreshold() {
    setThresholdMode('default')
    setThreshold(DEFAULT_THRESHOLD)
    setPage(1)
  }

  function applyF1Threshold() {
    setThresholdMode('f1')
    setThreshold(f1Threshold)
    setPage(1)
  }

  function changeThreshold(value: number) {
    setThreshold(value)

    if (Math.abs(value - DEFAULT_THRESHOLD) < 0.001) {
      setThresholdMode('default')
    } else if (Math.abs(value - f1Threshold) < 0.001) {
      setThresholdMode('f1')
    } else {
      setThresholdMode('custom')
    }

    setPage(1)
  }

  function handleModeChange(mode: ThresholdMode) {
    if (mode === 'default') {
      applyDefaultThreshold()
    } else if (mode === 'f1') {
      applyF1Threshold()
    }
  }

  function resetPage() {
    setPage(1)
  }

  if (
    predictionsQuery.isLoading ||
    metricsQuery.isLoading
  ) {
    return (
      <div className="p-container-padding">
        <Card className="p-container-padding">
          <p className="font-medium text-on-surface">
            Loading prediction details…
          </p>

          <p className="mt-stack-sm text-sm text-on-surface-variant">
            Retrieving test-slice probabilities and threshold
            configuration.
          </p>
        </Card>
      </div>
    )
  }

  const error =
    predictionsQuery.error ||
    metricsQuery.error

  if (
    error ||
    !predictionsQuery.data
  ) {
    return (
      <div className="p-container-padding">
        <Card className="!border-error p-container-padding">
          <p className="font-medium text-error">
            Unable to load predictions
          </p>

          <p className="mt-stack-sm text-sm text-on-surface-variant">
            {error instanceof Error
              ? error.message
              : 'The predictions API did not return the expected data.'}
          </p>
        </Card>
      </div>
    )
  }

  return (
    <div className="space-y-stack-lg p-container-padding">
      <div>
        <p className="text-sm font-medium text-medical-blue">
          Threshold Analysis
        </p>

        <div className="mt-stack-sm flex flex-wrap items-center gap-stack-sm">
          <h1 className="text-3xl font-semibold text-on-surface">
            Predictions Details
          </h1>

          <Badge variant="info">{MODEL_LABELS[model]}</Badge>
        </div>

        <p className="mt-stack-sm text-on-surface-variant">
          Detailed slice-level analysis and threshold configuration. Change the active
          classifier on the Settings page.
        </p>
      </div>

      <div className="grid items-start gap-stack-md lg:grid-cols-[260px_minmax(0,1fr)]">
        {/* LEFT COLUMN */}
        <div className="space-y-stack-md">
          {/* THRESHOLD CARD */}
          <Card className="p-container-padding">
            <div className="flex items-center gap-stack-sm">
              <span className="text-on-surface-variant">
                <ThresholdIcon />
              </span>

              <h2 className="text-lg font-semibold text-on-surface">
                Decision Threshold
              </h2>
            </div>

            <div className="mt-stack-md">
              <ThresholdSlider
                value={threshold}
                onChange={changeThreshold}
                mode={thresholdMode}
                onModeChange={handleModeChange}
                label="Current Threshold"
              />
            </div>

            <div className="mt-stack-sm flex justify-between text-xs text-on-surface-variant">
              <span>0.0 (High Recall)</span>
              <span>1.0 (High Precision)</span>
            </div>

            <div className="mt-stack-md flex items-center justify-between text-xs text-on-surface-variant">
              <span>F1-optimized</span>

              <span className="font-mono font-semibold text-on-surface">
                {f1Threshold.toFixed(2)}
              </span>
            </div>

            {thresholdMode === 'custom' && (
              <p className="mt-stack-sm rounded bg-table-header p-stack-sm text-center text-xs font-medium text-on-surface-variant">
                Custom threshold selected
              </p>
            )}
          </Card>

          {/* DISTRIBUTION CARD */}
          <Card className="p-container-padding">
            <h2 className="text-lg font-semibold text-on-surface">
              Prediction Distribution
            </h2>

            <p className="mt-stack-sm text-xs font-semibold uppercase tracking-wide text-on-surface-variant">
              Probability Density
            </p>

            <div className="relative mt-stack-md">
              <div
                className="pointer-events-none absolute top-0 z-10 -translate-x-1/2 rounded-sm bg-surface px-1.5 py-0.5 text-xs font-semibold leading-none text-error"
                style={{
                  left: `calc(8% + ${thresholdPercent * 0.84}%)`,
                }}
              >
                {threshold.toFixed(2)}
              </div>

              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart
                    data={distribution}
                    margin={{ top: 20, right: 8, bottom: 2, left: -20 }}
                  >
                    <defs>
                      <linearGradient
                        id="absentProbabilityFill"
                        x1="0"
                        y1="0"
                        x2="0"
                        y2="1"
                      >
                        <stop
                          offset="0%"
                          stopColor="var(--color-medical-blue)"
                          stopOpacity={0.45}
                        />

                        <stop
                          offset="100%"
                          stopColor="var(--color-medical-blue)"
                          stopOpacity={0.1}
                        />
                      </linearGradient>

                      <linearGradient
                        id="presentProbabilityFill"
                        x1="0"
                        y1="0"
                        x2="0"
                        y2="1"
                      >
                        <stop
                          offset="0%"
                          stopColor="var(--color-teal)"
                          stopOpacity={0.55}
                        />

                        <stop
                          offset="100%"
                          stopColor="var(--color-teal)"
                          stopOpacity={0.12}
                        />
                      </linearGradient>
                    </defs>

                    <CartesianGrid
                      vertical={false}
                      stroke="var(--color-outline-variant)"
                      strokeDasharray="3 3"
                    />

                    <XAxis
                      dataKey="probability"
                      type="number"
                      domain={[0, 1]}
                      ticks={[0, 0.5, 1]}
                      tickLine={false}
                      axisLine={{ stroke: 'var(--color-outline)' }}
                      tick={{ fontSize: 11, fill: 'var(--color-on-surface-variant)' }}
                      tickFormatter={(value) => Number(value).toFixed(1)}
                    />

                    <YAxis
                      domain={[0, 1]}
                      ticks={[0, 0.5, 1]}
                      tickLine={false}
                      axisLine={false}
                      tick={{ fontSize: 11, fill: 'var(--color-on-surface-variant)' }}
                    />

                    <Tooltip
                      contentStyle={{
                        border: '1px solid var(--color-stroke)',
                        borderRadius: '6px',
                        backgroundColor: 'var(--color-surface)',
                        fontSize: '11px',
                      }}
                      formatter={(value, name) => [
                        `${(Number(value) * 100).toFixed(1)}%`,
                        name === 'present' ? 'Present (GT)' : 'Absent (GT)',
                      ]}
                      labelFormatter={(value) =>
                        `Probability ${Number(value).toFixed(2)}`
                      }
                    />

                    <ReferenceLine
                      x={threshold}
                      stroke="var(--color-error)"
                      strokeWidth={1.25}
                      strokeDasharray="4 3"
                    />

                    <Area
                      type="monotone"
                      dataKey="absent"
                      stroke="var(--color-medical-blue)"
                      strokeWidth={1.5}
                      fill="url(#absentProbabilityFill)"
                      fillOpacity={1}
                      isAnimationActive={false}
                    />

                    <Area
                      type="monotone"
                      dataKey="present"
                      stroke="var(--color-teal)"
                      strokeWidth={1.5}
                      fill="url(#presentProbabilityFill)"
                      fillOpacity={1}
                      isAnimationActive={false}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="mt-stack-sm flex items-center justify-center gap-stack-md text-xs font-medium text-on-surface-variant">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-medical-blue" />
                Absent (GT)
              </span>

              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-teal" />
                Present (GT)
              </span>
            </div>
          </Card>
        </div>

        {/* SLICE DETAILS TABLE */}
        <Card className="flex flex-col overflow-hidden p-0 lg:h-[465px]">
          {/* TABLE TOP BAR */}
          <div className="flex flex-col gap-stack-sm border-b border-stroke px-container-padding py-stack-md lg:flex-row lg:items-center lg:justify-between">
            <div className="flex items-center gap-stack-sm">
              <span className="text-on-surface-variant">
                <FilterIcon />
              </span>

              <h2 className="text-lg font-semibold text-on-surface">
                Slice Details
              </h2>
            </div>

            <div className="flex flex-wrap items-center gap-stack-sm">
              <select
                value={caseFilter}
                onChange={(event) => {
                  setCaseFilter(event.target.value)
                  resetPage()
                }}
                className={selectClassName}
              >
                <option value="all">All Cases</option>

                {caseIds.map((caseId) => (
                  <option key={caseId} value={caseId}>
                    {caseId}
                  </option>
                ))}
              </select>

              <select
                value={predictedFilter}
                onChange={(event) => {
                  setPredictedFilter(
                    event.target.value as PredictedFilter,
                  )
                  resetPage()
                }}
                className={selectClassName}
              >
                <option value="all">Predicted: All</option>
                <option value="present">Predicted: Present</option>
                <option value="absent">Predicted: Absent</option>
              </select>

              <select
                value={statusFilter}
                onChange={(event) => {
                  setStatusFilter(
                    event.target.value as StatusFilter,
                  )
                  resetPage()
                }}
                className={selectClassName}
              >
                <option value="all">Status: All</option>
                <option value="correct">Status: Correct</option>
                <option value="incorrect">Status: Incorrect</option>
              </select>
            </div>
          </div>

          {/* TABLE */}
          <div className="flex-1 overflow-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Case ID</TableHead>
                  <TableHead>Slice</TableHead>
                  <TableHead>Model Prob.</TableHead>
                  <TableHead>Predicted</TableHead>
                  <TableHead>Ground Truth</TableHead>
                  <TableHead className="text-center">Status</TableHead>
                  <TableHead className="text-center">Action</TableHead>
                </TableRow>
              </TableHeader>

              <TableBody>
                {pageRecords.map((record) => {
                  const predicted =
                    record.probability >= threshold ? 1 : 0

                  const correct =
                    predicted === record.ground_truth

                  const belowThreshold =
                    predicted === 0 &&
                    record.ground_truth === 1

                  return (
                    <TableRow
                      key={`${record.case_id}-${record.slice_index}`}
                    >
                      <TableCell className="whitespace-nowrap font-mono text-xs">
                        {record.case_id}
                      </TableCell>

                      <TableCell className="whitespace-nowrap font-mono text-xs">
                        S-
                        {String(record.slice_index).padStart(3, '0')}
                      </TableCell>

                      {/* Probability */}
                      <TableCell>
                        <div className="flex min-w-28 items-center gap-stack-sm">
                          <span className="w-8 font-mono text-xs font-semibold text-on-surface">
                            {record.probability.toFixed(2)}
                          </span>

                          <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-stroke">
                            <div
                              className={`h-full rounded-full transition-all duration-150 ${
                                predicted === 1
                                  ? 'bg-error'
                                  : 'bg-medical-blue'
                              }`}
                              style={{
                                width: `${Math.max(3, record.probability * 100)}%`,
                              }}
                            />
                          </div>
                        </div>
                      </TableCell>

                      {/* Predicted */}
                      <TableCell>
                        <div className="inline-flex min-w-14 flex-col items-center gap-0.5">
                          <Badge variant={predicted === 1 ? 'error' : 'neutral'}>
                            {labelText(predicted)}
                          </Badge>

                          {belowThreshold && (
                            <span className="text-xs font-medium leading-none text-error">
                              (Below Thr)
                            </span>
                          )}
                        </div>
                      </TableCell>

                      {/* Ground truth */}
                      <TableCell>
                        <Badge
                          variant={
                            record.ground_truth === 1 ? 'error' : 'neutral'
                          }
                        >
                          {labelText(record.ground_truth)}
                        </Badge>
                      </TableCell>

                      {/* Status */}
                      <TableCell className="text-center">
                        {correct ? <CorrectIcon /> : <IncorrectIcon />}
                      </TableCell>

                      {/* Action */}
                      <TableCell className="text-center">
                        <a
                          href={`/mri-analysis?subject_id=${encodeURIComponent(
                            record.case_id,
                          )}&slice_index=${record.slice_index}&model=${model}`}
                          title="Open slice analysis"
                          aria-label={`Open ${record.case_id} slice ${record.slice_index}`}
                          className="inline-flex h-7 w-7 items-center justify-center rounded text-medical-blue transition hover:bg-table-header"
                        >
                          <ActionIcon />
                        </a>
                      </TableCell>
                    </TableRow>
                  )
                })}

                {pageRecords.length === 0 && (
                  <TableRow>
                    <TableCell
                      colSpan={7}
                      className="py-stack-lg text-center text-xs text-on-surface-variant"
                    >
                      No slices match the selected filters.
                    </TableCell>
                  </TableRow>
                )}
              </TableBody>
            </Table>
          </div>

          {/* PAGINATION */}
          <div className="mt-auto flex min-h-12 flex-col gap-stack-sm border-t border-stroke bg-table-header px-container-padding py-stack-sm text-xs sm:flex-row sm:items-center sm:justify-between">
            <p className="text-on-surface-variant">
              Showing{' '}
              <span className="font-medium text-on-surface">
                {firstVisible}-{lastVisible}
              </span>{' '}
              of{' '}
              <span className="font-medium text-on-surface">
                {filteredRecords.length.toLocaleString()}
              </span>{' '}
              slices
              {filteredRecords.length !== predictionsQuery.data.total && (
                <span className="text-on-surface-variant">
                  {' '}
                  ({predictionsQuery.data.total.toLocaleString()} total)
                </span>
              )}
            </p>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={safePage <= 1}
                onClick={() =>
                  setPage((current) => Math.max(1, current - 1))
                }
                className="rounded px-2.5 py-1.5 text-xs font-medium text-on-surface-variant transition hover:bg-surface disabled:cursor-not-allowed disabled:opacity-40"
              >
                &lt; Prev
              </button>

              <span className="min-w-12 text-center text-xs font-medium text-on-surface">
                {safePage} / {pageCount}
              </span>

              <button
                type="button"
                disabled={safePage >= pageCount}
                onClick={() =>
                  setPage((current) => Math.min(pageCount, current + 1))
                }
                className="rounded px-2.5 py-1.5 text-xs font-medium text-on-surface transition hover:bg-surface disabled:cursor-not-allowed disabled:opacity-40"
              >
                Next &gt;
              </button>
            </div>
          </div>
        </Card>
      </div>
    </div>
  )
}
