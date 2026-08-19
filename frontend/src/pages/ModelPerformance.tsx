import { useQuery } from '@tanstack/react-query'
import { Card } from '../components/ui/Card'
import { Badge } from '../components/ui/Badge'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '../components/ui/Table'

type RocPoint = {
  fpr: number
  tpr: number
}

type Metrics = {
  threshold: number
  accuracy: number
  precision: number
  sensitivity: number
  specificity: number
  f1_score: number
  roc_auc: number
  roc_curve?: RocPoint[]
  tn: number
  fp: number
  fn: number
  tp: number
}

type MetricsResponse = {
  model?: string
  n_test_slices?: number
  default_threshold_metrics?: Metrics
  f1_optimized_threshold_metrics?: Metrics
} & Partial<Metrics>

async function fetchMetrics(model: 'baseline' | 'attention') {
  const url = new URL(`/api/metrics/${model}`, window.location.origin)

  const response = await fetch(url.toString(), {
    headers: {
      Accept: 'application/json',
    },
  })

  if (!response.ok) {
    throw new Error(
      `Failed to load ${model} metrics (${response.status})`,
    )
  }

  return (await response.json()) as MetricsResponse
}

function getDefaultMetrics(data: MetricsResponse): Metrics {
  if (data.default_threshold_metrics) {
    return data.default_threshold_metrics
  }

  return data as Metrics
}

function formatPercent(value: number) {
  return `${(value * 100).toFixed(1)}%`
}

function formatScore(value: number) {
  return value.toFixed(3)
}

type RocCurveProps = {
  baseline?: RocPoint[]
  attention?: RocPoint[]
}

function RocCurve({ baseline, attention }: RocCurveProps) {
  const hasBaseline = Boolean(baseline && baseline.length > 0)
  const hasAttention = Boolean(attention && attention.length > 0)

  if (!hasBaseline && !hasAttention) {
    return (
      <div className="flex min-h-64 items-center justify-center text-center">
        <div>
          <p className="font-medium text-on-surface">
            ROC curve data unavailable
          </p>

          <p className="mt-stack-sm text-sm text-on-surface-variant">
            The metrics API currently provides ROC-AUC values but does not
            expose FPR/TPR points for plotting.
          </p>
        </div>
      </div>
    )
  }

  const width = 500
  const height = 280
  const padding = 32
  const plotWidth = width - padding * 2
  const plotHeight = height - padding * 2

  function pointsToPath(points: RocPoint[]) {
    return points
      .map((point, index) => {
        const x = padding + point.fpr * plotWidth
        const y = height - padding - point.tpr * plotHeight

        return `${index === 0 ? 'M' : 'L'} ${x} ${y}`
      })
      .join(' ')
  }

  return (
    <div className="overflow-x-auto">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full"
        role="img"
        aria-label="ROC curve comparing baseline and attention models"
      >
        <line
          x1={padding}
          y1={height - padding}
          x2={width - padding}
          y2={padding}
          className="stroke-outline-variant"
          strokeDasharray="6 6"
        />

        <line
          x1={padding}
          y1={padding}
          x2={padding}
          y2={height - padding}
          className="stroke-outline"
        />

        <line
          x1={padding}
          y1={height - padding}
          x2={width - padding}
          y2={height - padding}
          className="stroke-outline"
        />

        {hasBaseline && baseline && (
          <path
            d={pointsToPath(baseline)}
            fill="none"
            className="stroke-outline"
            strokeWidth="3"
          />
        )}

        {hasAttention && attention && (
          <path
            d={pointsToPath(attention)}
            fill="none"
            className="stroke-medical-blue"
            strokeWidth="3"
          />
        )}
      </svg>

      <div className="mt-stack-md flex flex-wrap gap-stack-md text-sm">
        {hasBaseline && (
          <span className="text-on-surface-variant">
            ● Baseline CNN
          </span>
        )}

        {hasAttention && (
          <span className="font-medium text-medical-blue">
            ● Attention-Gated CNN
          </span>
        )}
      </div>
    </div>
  )
}

export function ModelPerformance() {
  const baselineQuery = useQuery({
    queryKey: ['metrics', 'baseline'],
    queryFn: () => fetchMetrics('baseline'),
  })

  const attentionQuery = useQuery({
    queryKey: ['metrics', 'attention'],
    queryFn: () => fetchMetrics('attention'),
  })

  const isLoading =
    baselineQuery.isLoading || attentionQuery.isLoading

  const error =
    baselineQuery.error || attentionQuery.error

  if (isLoading) {
    return (
      <div className="p-container-padding">
        <Card className="p-container-padding">
          <div className="space-y-stack-sm">
            <p className="font-medium text-on-surface">
              Loading model performance…
            </p>

            <p className="text-sm text-on-surface-variant">
              Retrieving baseline and attention model metrics.
            </p>
          </div>
        </Card>
      </div>
    )
  }

  if (error || !baselineQuery.data || !attentionQuery.data) {
    return (
      <div className="p-container-padding">
        <Card className="border-error p-container-padding">
          <p className="font-medium text-error">
            Unable to load model performance
          </p>

          <p className="mt-stack-sm text-sm text-on-surface-variant">
            {error instanceof Error
              ? error.message
              : 'The metrics API did not return the expected data.'}
          </p>
        </Card>
      </div>
    )
  }

  const baseline = getDefaultMetrics(baselineQuery.data)
  const attention = getDefaultMetrics(attentionQuery.data)

  const metricRows = [
    {
      label: 'Accuracy',
      baseline: baseline.accuracy,
      attention: attention.accuracy,
      format: formatPercent,
    },
    {
      label: 'Precision',
      baseline: baseline.precision,
      attention: attention.precision,
      format: formatPercent,
    },
    {
      label: 'Sensitivity (Recall)',
      baseline: baseline.sensitivity,
      attention: attention.sensitivity,
      format: formatPercent,
    },
    {
      label: 'Specificity',
      baseline: baseline.specificity,
      attention: attention.specificity,
      format: formatPercent,
    },
    {
      label: 'F1-Score',
      baseline: baseline.f1_score,
      attention: attention.f1_score,
      format: formatScore,
    },
    {
      label: 'ROC-AUC',
      baseline: baseline.roc_auc,
      attention: attention.roc_auc,
      format: formatScore,
    },
  ]

  const aucDelta = attention.roc_auc - baseline.roc_auc

  return (
    <div className="space-y-stack-lg p-container-padding">
      <div>
        <p className="text-sm font-medium text-medical-blue">
          Model Evaluation
        </p>

        <h1 className="mt-stack-sm text-3xl font-semibold text-on-surface">
          Model Performance
        </h1>

        <p className="mt-stack-sm text-on-surface-variant">
          Comparative test-set performance of the baseline 2D CNN and
          Attention-Gated 2D CNN.
        </p>
      </div>

      <div className="grid gap-stack-md xl:grid-cols-3">
        <Card className="overflow-hidden xl:col-span-2">
          <div className="border-b border-stroke p-container-padding">
            <h2 className="text-lg font-semibold text-on-surface">
              Metrics Comparison
            </h2>

            <p className="mt-stack-sm text-sm text-on-surface-variant">
              Held-out test set at the default decision threshold.
            </p>
          </div>

          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Metric</TableHead>
                <TableHead>Baseline CNN</TableHead>
                <TableHead>Attention CNN</TableHead>
                <TableHead>Delta</TableHead>
              </TableRow>
            </TableHeader>

            <TableBody>
              {metricRows.map((row) => {
                const delta = row.attention - row.baseline

                return (
                  <TableRow key={row.label}>
                    <TableCell className="font-medium text-on-surface">
                      {row.label}
                    </TableCell>

                    <TableCell>
                      {row.format(row.baseline)}
                    </TableCell>

                    <TableCell className="font-semibold text-medical-blue">
                      {row.format(row.attention)}
                    </TableCell>

                    <TableCell>
                      <span
                        className={
                          delta > 0
                            ? 'font-medium text-teal'
                            : delta < 0
                              ? 'font-medium text-error'
                              : 'text-on-surface-variant'
                        }
                      >
                        {delta > 0 ? '+' : ''}
                        {row.format(delta)}
                      </span>
                    </TableCell>
                  </TableRow>
                )
              })}
            </TableBody>
          </Table>
        </Card>

        <Card className="p-container-padding">
          <p className="text-lg font-semibold text-on-surface">
            Primary Endpoint
          </p>

          <p className="mt-stack-sm text-sm text-on-surface-variant">
            Area Under the ROC Curve
          </p>

          <div className="mt-stack-lg flex items-end gap-stack-md">
            <span className="text-5xl font-semibold text-medical-blue">
              {formatScore(attention.roc_auc)}
            </span>

            <span className="pb-stack-sm text-lg text-on-surface-variant line-through">
              {formatScore(baseline.roc_auc)}
            </span>
          </div>

          <div className="mt-stack-md">
            <Badge
              variant={
                aucDelta > 0
                  ? 'success'
                  : aucDelta < 0
                    ? 'error'
                    : 'neutral'
              }
            >
              {aucDelta > 0
                ? `+${aucDelta.toFixed(3)} improvement`
                : aucDelta < 0
                  ? `${aucDelta.toFixed(3)} decrease`
                  : 'No change'}
            </Badge>
          </div>

          <p className="mt-stack-lg text-sm leading-relaxed text-on-surface-variant">
            ROC-AUC summarizes the model&apos;s ability to distinguish
            lesion-present from lesion-absent DWI slices across decision
            thresholds.
          </p>
        </Card>
      </div>

      <div className="grid gap-stack-md xl:grid-cols-2">
        <Card className="p-container-padding">
          <h2 className="text-lg font-semibold text-on-surface">
            ROC Curve
          </h2>

          <p className="mt-stack-sm text-sm text-on-surface-variant">
            Receiver operating characteristic performance.
          </p>

          <div className="mt-stack-lg">
            <RocCurve
              baseline={baseline.roc_curve}
              attention={attention.roc_curve}
            />
          </div>
        </Card>

        <Card className="p-container-padding">
          <h2 className="text-lg font-semibold text-on-surface">
            Confusion Matrix
          </h2>

          <p className="mt-stack-sm text-sm text-on-surface-variant">
            Attention-Gated CNN at the default threshold.
          </p>

          <div className="mt-stack-lg grid grid-cols-2 gap-stack-sm">
            <div className="rounded bg-medical-blue p-container-padding text-on-primary">
              <p className="text-sm">True Positive</p>

              <p className="mt-stack-sm text-3xl font-semibold">
                {attention.tp}
              </p>
            </div>

            <div className="rounded bg-table-header p-container-padding">
              <p className="text-sm text-on-surface-variant">
                False Positive
              </p>

              <p className="mt-stack-sm text-3xl font-semibold text-on-surface">
                {attention.fp}
              </p>
            </div>

            <div className="rounded bg-table-header p-container-padding">
              <p className="text-sm text-on-surface-variant">
                False Negative
              </p>

              <p className="mt-stack-sm text-3xl font-semibold text-on-surface">
                {attention.fn}
              </p>
            </div>

            <div className="rounded bg-navy p-container-padding text-on-primary">
              <p className="text-sm">True Negative</p>

              <p className="mt-stack-sm text-3xl font-semibold">
                {attention.tn}
              </p>
            </div>
          </div>

          <div className="mt-stack-md grid grid-cols-2 gap-stack-sm text-sm">
            <div>
              <span className="text-on-surface-variant">
                Sensitivity:{' '}
              </span>

              <span className="font-medium text-on-surface">
                {formatPercent(attention.sensitivity)}
              </span>
            </div>

            <div>
              <span className="text-on-surface-variant">
                Specificity:{' '}
              </span>

              <span className="font-medium text-on-surface">
                {formatPercent(attention.specificity)}
              </span>
            </div>
          </div>
        </Card>
      </div>
    </div>
  )
}