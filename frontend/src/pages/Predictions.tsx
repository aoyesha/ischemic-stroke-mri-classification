import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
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

import { Card } from '../components/ui/Card'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '../components/ui/Table'

type ThresholdMode = 'default' | 'f1' | 'custom'

type PredictionRecord = {
  case_id: string
  slice_index: number
  probability: number
  ground_truth: number
  predicted_label_default: number
  predicted_label_f1_optimized: number
}

type PaginatedPredictions = {
  model: 'baseline' | 'attention'
  f1_optimized_threshold: number
  total: number
  page: number
  page_size: number
  items: PredictionRecord[]
}

type MetricValues = {
  threshold: number
}

type MetricsResponse = {
  f1_optimized_threshold_metrics?: MetricValues
}

type PredictedFilter = 'all' | 'present' | 'absent'
type StatusFilter = 'all' | 'correct' | 'incorrect'

type DistributionPoint = {
  probability: number
  absent: number
  present: number
}

const MODEL = 'attention' as const

const DEFAULT_THRESHOLD = 0.5
const API_PAGE_SIZE = 500
const TABLE_PAGE_SIZE = 5

const KDE_POINT_COUNT = 50
const KDE_BANDWIDTH = 0.065

const COLORS = {
  blue: '#3478f6',
  blueLight: '#a9c2ff',
  blueVeryLight: '#eaf1ff',

  red: '#e5484d',
  redLight: '#fde8e8',

  teal: '#14b8a6',
  tealLight: '#84dfd4',

  neutralBadge: '#edf0f3',
  neutralText: '#59616c',

  border: '#d8dee8',
  borderLight: '#e1e6ed',

  tableHeader: '#edf2f7',
  background: '#ffffff',

  text: '#252c37',
  secondaryText: '#606977',
}

async function fetchJson<T>(url: string): Promise<T> {
  const response = await fetch(url, {
    headers: {
      Accept: 'application/json',
    },
  })

  if (!response.ok) {
    throw new Error(`Request failed (${response.status})`)
  }

  return (await response.json()) as T
}

async function fetchAllPredictions(): Promise<{
  items: PredictionRecord[]
  total: number
  apiF1Threshold: number
}> {
  const firstPage = await fetchJson<PaginatedPredictions>(
    `/api/predictions/${MODEL}?page=1&page_size=${API_PAGE_SIZE}`,
  )

  const pageCount = Math.ceil(firstPage.total / API_PAGE_SIZE)

  if (pageCount <= 1) {
    return {
      items: firstPage.items,
      total: firstPage.total,
      apiF1Threshold: firstPage.f1_optimized_threshold,
    }
  }

  const otherPages = await Promise.all(
    Array.from({ length: pageCount - 1 }, (_, index) => {
      const page = index + 2

      return fetchJson<PaginatedPredictions>(
        `/api/predictions/${MODEL}?page=${page}&page_size=${API_PAGE_SIZE}`,
      )
    }),
  )

  return {
    items: [
      ...firstPage.items,
      ...otherPages.flatMap((result) => result.items),
    ],
    total: firstPage.total,
    apiF1Threshold: firstPage.f1_optimized_threshold,
  }
}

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
      className="inline-flex h-5 w-5 items-center justify-center rounded-full border"
      style={{
        color: COLORS.teal,
        borderColor: COLORS.teal,
      }}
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
      className="inline-flex h-5 w-5 items-center justify-center rounded-full border"
      style={{
        color: COLORS.red,
        borderColor: COLORS.red,
      }}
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

export function Predictions() {
  const [threshold, setThreshold] = useState(DEFAULT_THRESHOLD)
  const [thresholdMode, setThresholdMode] =
    useState<ThresholdMode>('default')

  const [caseFilter, setCaseFilter] = useState('all')

  const [predictedFilter, setPredictedFilter] =
    useState<PredictedFilter>('all')

  const [statusFilter, setStatusFilter] =
    useState<StatusFilter>('all')

  const [page, setPage] = useState(1)

  const predictionsQuery = useQuery({
    queryKey: ['predictions', MODEL],
    queryFn: fetchAllPredictions,
  })

  const metricsQuery = useQuery({
    queryKey: ['metrics', MODEL],
    queryFn: () =>
      fetchJson<MetricsResponse>(`/api/metrics/${MODEL}`),
  })

  const records = predictionsQuery.data?.items ?? []

  const f1Threshold =
    metricsQuery.data?.f1_optimized_threshold_metrics?.threshold ??
    predictionsQuery.data?.apiF1Threshold ??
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

  function useDefaultThreshold() {
    setThresholdMode('default')
    setThreshold(DEFAULT_THRESHOLD)
    setPage(1)
  }

  function useF1Threshold() {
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
        <Card className="border-error p-container-padding">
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
    <div className="px-6 py-6 lg:px-8 lg:py-7">
      <div className="mx-auto w-full max-w-[1160px]">
        {/* PAGE TITLE */}
        <div className="mb-5">
          <h1 className="text-[27px] font-semibold tracking-[-0.02em] text-[#222936]">
            Predictions Details
          </h1>

          <p className="mt-1 text-[14px] text-[#59616d]">
            Detailed slice-level analysis and threshold configuration.
          </p>
        </div>

        {/* MAIN LAYOUT */}
        <div className="grid items-start gap-[14px] lg:grid-cols-[250px_minmax(0,1fr)]">
          {/* LEFT COLUMN */}
          <div className="space-y-[14px]">
            {/* THRESHOLD CARD */}
            <Card className="border border-[#d6dde7] bg-white p-0 shadow-[0_1px_3px_rgba(15,23,42,0.055)]">
              <div className="p-4">
                <div className="flex items-center gap-2">
                  <span className="text-[#374151]">
                    <ThresholdIcon />
                  </span>

                  <h2 className="text-[15px] font-semibold text-[#252c37]">
                    Decision Threshold
                  </h2>
                </div>

                <div className="mt-4 flex items-center justify-between">
                  <span className="text-[10px] font-semibold uppercase tracking-[0.055em] text-[#66707c]">
                    Current Threshold
                  </span>

                  <span
                    className="font-mono text-[14px] font-semibold"
                    style={{ color: COLORS.blue }}
                  >
                    {threshold.toFixed(2)}
                  </span>
                </div>

                <div className="mt-3">
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.01}
                    value={threshold}
                    onChange={(event) =>
                      changeThreshold(
                        Number(event.target.value),
                      )
                    }
                    aria-label="Decision threshold"
                    className="h-[6px] w-full cursor-pointer appearance-none rounded-full"
                    style={{
                      accentColor: COLORS.blue,
                      background: `linear-gradient(
                        to right,
                        ${COLORS.blue} 0%,
                        ${COLORS.blue} ${thresholdPercent}%,
                        #e1e5eb ${thresholdPercent}%,
                        #e1e5eb 100%
                      )`,
                    }}
                  />
                </div>

                <div className="mt-2 flex justify-between text-[10px] font-medium text-[#737b87]">
                  <span>
                    0.0 (High Recall)
                  </span>

                  <span>
                    1.0 (High Precision)
                  </span>
                </div>

                <div className="mt-4 grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={useDefaultThreshold}
                    className={`rounded-[5px] border px-2 py-2 text-[11px] font-medium transition ${
                      thresholdMode === 'default'
                        ? 'border-[#5f8ff7] bg-[#edf3ff] text-[#316de6]'
                        : 'border-[#d5dce6] bg-white text-[#424b58] hover:bg-[#f8fafc]'
                    }`}
                  >
                    Default (0.50)
                  </button>

                  <button
                    type="button"
                    onClick={useF1Threshold}
                    className={`rounded-[5px] border px-2 py-2 text-[11px] font-medium transition ${
                      thresholdMode === 'f1'
                        ? 'border-[#5f8ff7] bg-[#edf3ff] text-[#316de6]'
                        : 'border-[#d5dce6] bg-white text-[#424b58] hover:bg-[#f8fafc]'
                    }`}
                  >
                    F1 Optimized
                  </button>
                </div>

                <div className="mt-3 flex items-center justify-between text-[10px]">
                  <span className="text-[#7a8390]">
                    F1-optimized
                  </span>

                  <span className="font-mono font-semibold text-[#4f5966]">
                    {f1Threshold.toFixed(2)}
                  </span>
                </div>

                {thresholdMode === 'custom' && (
                  <div className="mt-2 rounded bg-[#f7f8fa] px-2 py-1.5 text-center text-[9px] font-medium text-[#69727e]">
                    Custom threshold selected
                  </div>
                )}
              </div>
            </Card>

            {/* DISTRIBUTION CARD */}
            <Card className="border border-[#d6dde7] bg-white p-0 shadow-[0_1px_3px_rgba(15,23,42,0.055)]">
              <div className="px-4 pb-1 pt-4">
                <h2 className="text-[15px] font-semibold text-[#252c37]">
                  Prediction Distribution
                </h2>

                <p className="mt-1 text-[10px] font-semibold uppercase tracking-[0.055em] text-[#66707c]">
                  Probability Density
                </p>
              </div>

              <div className="relative px-2">
                {/* Threshold label outside SVG clipping */}
                <div
                  className="pointer-events-none absolute top-[5px] z-10 -translate-x-1/2 rounded-sm bg-white px-1.5 py-0.5 text-[9px] font-semibold leading-none"
                  style={{
                    left: `calc(8% + ${thresholdPercent * 0.84}%)`,
                    color: COLORS.red,
                  }}
                >
                  {threshold.toFixed(2)}
                </div>

                <div className="h-[220px]">
                  <ResponsiveContainer
                    width="100%"
                    height="100%"
                  >
                    <AreaChart
                      data={distribution}
                      margin={{
                        top: 20,
                        right: 8,
                        bottom: 2,
                        left: -20,
                      }}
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
                            stopColor={COLORS.blueLight}
                            stopOpacity={0.9}
                          />

                          <stop
                            offset="100%"
                            stopColor={COLORS.blueLight}
                            stopOpacity={0.48}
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
                            stopColor={COLORS.tealLight}
                            stopOpacity={0.95}
                          />

                          <stop
                            offset="100%"
                            stopColor={COLORS.tealLight}
                            stopOpacity={0.5}
                          />
                        </linearGradient>
                      </defs>

                      <CartesianGrid
                        vertical={false}
                        stroke="#d9dee8"
                        strokeDasharray="3 3"
                      />

                      <XAxis
                        dataKey="probability"
                        type="number"
                        domain={[0, 1]}
                        ticks={[0, 0.5, 1]}
                        tickLine={false}
                        axisLine={{
                          stroke: '#aeb6c2',
                        }}
                        tick={{
                          fontSize: 9,
                          fill: '#737b87',
                        }}
                        tickFormatter={(value) =>
                          Number(value).toFixed(1)
                        }
                      />

                      <YAxis
                        domain={[0, 1]}
                        ticks={[0, 0.5, 1]}
                        tickLine={false}
                        axisLine={false}
                        tick={{
                          fontSize: 9,
                          fill: '#87909d',
                        }}
                      />

                      <Tooltip
                        contentStyle={{
                          border: '1px solid #d7dde6',
                          borderRadius: '6px',
                          backgroundColor: '#ffffff',
                          boxShadow:
                            '0 4px 14px rgba(15,23,42,0.08)',
                          fontSize: '10px',
                        }}
                        formatter={(value, name) => [
                          `${(
                            Number(value) * 100
                          ).toFixed(1)}%`,
                          name === 'present'
                            ? 'Present (GT)'
                            : 'Absent (GT)',
                        ]}
                        labelFormatter={(value) =>
                          `Probability ${Number(value).toFixed(2)}`
                        }
                      />

                      <ReferenceLine
                        x={threshold}
                        stroke={COLORS.red}
                        strokeWidth={1.25}
                        strokeDasharray="4 3"
                      />

                      <Area
                        type="monotone"
                        dataKey="absent"
                        stroke="#7da2ff"
                        strokeWidth={1.5}
                        fill="url(#absentProbabilityFill)"
                        fillOpacity={1}
                        isAnimationActive={false}
                      />

                      <Area
                        type="monotone"
                        dataKey="present"
                        stroke={COLORS.teal}
                        strokeWidth={1.5}
                        fill="url(#presentProbabilityFill)"
                        fillOpacity={1}
                        isAnimationActive={false}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="flex items-center justify-center gap-5 px-4 pb-4 pt-2 text-[10px] font-medium text-[#404854]">
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="h-2.5 w-2.5 rounded-[2px]"
                    style={{
                      backgroundColor: COLORS.blueLight,
                    }}
                  />

                  Absent (GT)
                </span>

                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="h-2.5 w-2.5 rounded-[2px]"
                    style={{
                      backgroundColor: COLORS.teal,
                    }}
                  />

                  Present (GT)
                </span>
              </div>
            </Card>
          </div>

          {/* SLICE DETAILS TABLE */}
          <Card className="flex flex-col overflow-hidden border border-[#d6dde7] bg-white p-0 shadow-[0_1px_3px_rgba(15,23,42,0.055)] lg:h-[465px]">
            {/* TABLE TOP BAR */}
            <div className="flex flex-col gap-3 border-b border-[#d9e0e9] px-4 py-3 lg:flex-row lg:items-center lg:justify-between">
              <div className="flex items-center gap-2">
                <span className="text-[#3d4653]">
                  <FilterIcon />
                </span>

                <h2 className="text-[15px] font-semibold text-[#252c37]">
                  Slice Details
                </h2>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <select
                  value={caseFilter}
                  onChange={(event) => {
                    setCaseFilter(event.target.value)
                    resetPage()
                  }}
                  className="h-[30px] rounded-[5px] border border-[#d5dce6] bg-[#fbfcfe] px-2.5 text-[10px] font-medium text-[#444d59] outline-none transition hover:bg-white focus:border-[#7ea4f9]"
                >
                  <option value="all">
                    All Cases
                  </option>

                  {caseIds.map((caseId) => (
                    <option
                      key={caseId}
                      value={caseId}
                    >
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
                  className="h-[30px] rounded-[5px] border border-[#d5dce6] bg-[#fbfcfe] px-2.5 text-[10px] font-medium text-[#444d59] outline-none transition hover:bg-white focus:border-[#7ea4f9]"
                >
                  <option value="all">
                    Predicted: All
                  </option>

                  <option value="present">
                    Predicted: Present
                  </option>

                  <option value="absent">
                    Predicted: Absent
                  </option>
                </select>

                <select
                  value={statusFilter}
                  onChange={(event) => {
                    setStatusFilter(
                      event.target.value as StatusFilter,
                    )
                    resetPage()
                  }}
                  className="h-[30px] rounded-[5px] border border-[#d5dce6] bg-[#fbfcfe] px-2.5 text-[10px] font-medium text-[#444d59] outline-none transition hover:bg-white focus:border-[#7ea4f9]"
                >
                  <option value="all">
                    Status: All
                  </option>

                  <option value="correct">
                    Status: Correct
                  </option>

                  <option value="incorrect">
                    Status: Incorrect
                  </option>
                </select>
              </div>
            </div>

            {/* TABLE */}
            <div className="flex-1 overflow-hidden">
              <Table>
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead className="bg-[#edf2f7] px-3 py-2 text-[10px] font-semibold text-[#505966]">
                      Case ID
                    </TableHead>

                    <TableHead className="bg-[#edf2f7] px-3 py-2 text-[10px] font-semibold text-[#505966]">
                      Slice
                    </TableHead>

                    <TableHead className="bg-[#edf2f7] px-3 py-2 text-[10px] font-semibold text-[#505966]">
                      Model Prob.
                    </TableHead>

                    <TableHead className="bg-[#edf2f7] px-3 py-2 text-[10px] font-semibold text-[#505966]">
                      Predicted
                    </TableHead>

                    <TableHead className="bg-[#edf2f7] px-3 py-2 text-[10px] font-semibold text-[#505966]">
                      Ground Truth
                    </TableHead>

                    <TableHead className="bg-[#edf2f7] px-3 py-2 text-center text-[10px] font-semibold text-[#505966]">
                      Status
                    </TableHead>

                    <TableHead className="bg-[#edf2f7] px-3 py-2 text-center text-[10px] font-semibold text-[#505966]">
                      Action
                    </TableHead>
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
                        className="h-[45px] border-b border-[#e1e6ed] hover:bg-[#f9fbfd]"
                      >
                        <TableCell className="whitespace-nowrap px-3 py-2 font-mono text-[11px] text-[#404854]">
                          {record.case_id}
                        </TableCell>

                        <TableCell className="whitespace-nowrap px-3 py-2 font-mono text-[11px] text-[#5c6470]">
                          S-
                          {String(record.slice_index).padStart(
                            3,
                            '0',
                          )}
                        </TableCell>

                        {/* Probability */}
                        <TableCell className="px-3 py-2">
                          <div className="flex min-w-[108px] items-center gap-2">
                            <span className="w-8 font-mono text-[11px] font-semibold text-[#3f4753]">
                              {record.probability.toFixed(2)}
                            </span>

                            <div className="h-[6px] flex-1 overflow-hidden rounded-full bg-[#e7ebf0]">
                              <div
                                className="h-full rounded-full transition-all duration-150"
                                style={{
                                  width: `${Math.max(
                                    3,
                                    record.probability * 100,
                                  )}%`,
                                  backgroundColor:
                                    predicted === 1
                                      ? COLORS.red
                                      : '#9cbdfd',
                                }}
                              />
                            </div>
                          </div>
                        </TableCell>

                        {/* Predicted */}
                        <TableCell className="px-3 py-2">
                          <div className="inline-flex min-w-[58px] flex-col items-center">
                            <span
                              className={`inline-flex rounded-[4px] px-2 py-[3px] text-[9px] font-semibold tracking-[0.02em] ${
                                predicted === 1
                                  ? 'bg-[#fde7e7] text-[#d43f44]'
                                  : 'bg-[#edf0f3] text-[#59616c]'
                              }`}
                            >
                              {labelText(predicted)}
                            </span>

                            {belowThreshold && (
                              <span className="mt-0.5 text-[8px] font-medium leading-none text-[#e5484d]">
                                (Below Thr)
                              </span>
                            )}
                          </div>
                        </TableCell>

                        {/* Ground truth */}
                        <TableCell className="px-3 py-2">
                          <span
                            className={`inline-flex rounded-[4px] px-2 py-[3px] text-[9px] font-semibold tracking-[0.02em] ${
                              record.ground_truth === 1
                                ? 'bg-[#fde7e7] text-[#d43f44]'
                                : 'bg-[#edf0f3] text-[#59616c]'
                            }`}
                          >
                            {labelText(record.ground_truth)}
                          </span>
                        </TableCell>

                        {/* Status */}
                        <TableCell className="px-3 py-2 text-center">
                          {correct ? (
                            <CorrectIcon />
                          ) : (
                            <IncorrectIcon />
                          )}
                        </TableCell>

                        {/* Action */}
                        <TableCell className="px-3 py-2 text-center">
                          <a
                            href={`/mri-analysis?subject_id=${encodeURIComponent(
                              record.case_id,
                            )}&slice_index=${
                              record.slice_index
                            }&model=${MODEL}`}
                            title="Open slice analysis"
                            aria-label={`Open ${record.case_id} slice ${record.slice_index}`}
                            className="inline-flex h-7 w-7 items-center justify-center rounded-md text-[#3478f6] transition hover:bg-[#edf3ff]"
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
                        className="py-14 text-center text-[11px] text-[#7a8390]"
                      >
                        No slices match the selected filters.
                      </TableCell>
                    </TableRow>
                  )}
                </TableBody>
              </Table>
            </div>

            {/* PAGINATION */}
            <div className="mt-auto flex min-h-[48px] flex-col gap-2 border-t border-[#dce2ea] bg-[#fbfcfd] px-4 py-2.5 text-[11px] sm:flex-row sm:items-center sm:justify-between">
              <p className="text-[#59616d]">
                Showing{' '}
                <span className="font-medium text-[#3a424d]">
                  {firstVisible}-{lastVisible}
                </span>{' '}
                of{' '}
                <span className="font-medium text-[#3a424d]">
                  {filteredRecords.length.toLocaleString()}
                </span>{' '}
                slices

                {filteredRecords.length !==
                  predictionsQuery.data.total && (
                  <span className="text-[#8b939d]">
                    {' '}
                    (
                    {predictionsQuery.data.total.toLocaleString()}{' '}
                    total)
                  </span>
                )}
              </p>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={safePage <= 1}
                  onClick={() =>
                    setPage((current) =>
                      Math.max(1, current - 1),
                    )
                  }
                  className="rounded-md px-2.5 py-1.5 text-[10px] font-medium text-[#59616d] transition hover:bg-white disabled:cursor-not-allowed disabled:opacity-35"
                >
                  &lt; Prev
                </button>

                <span className="min-w-[48px] text-center text-[10px] font-medium text-[#4d5662]">
                  {safePage} / {pageCount}
                </span>

                <button
                  type="button"
                  disabled={safePage >= pageCount}
                  onClick={() =>
                    setPage((current) =>
                      Math.min(pageCount, current + 1),
                    )
                  }
                  className="rounded-md px-2.5 py-1.5 text-[10px] font-medium text-[#374151] transition hover:bg-white disabled:cursor-not-allowed disabled:opacity-35"
                >
                  Next &gt;
                </button>
              </div>
            </div>
          </Card>
        </div>
      </div>
    </div>
  )
}