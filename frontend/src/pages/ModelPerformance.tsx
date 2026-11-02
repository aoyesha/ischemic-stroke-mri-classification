import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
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
import { useMetrics } from '../hooks'
import type { RocPoint } from '../lib/api'
import { alignRocCurves } from '../lib/roc'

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

function RocTooltip({
  active,
  label,
  payload,
}: {
  active?: boolean
  label?: number
  payload?: { name?: string; value?: number }[]
}) {
  if (!active || !payload || payload.length === 0) {
    return null
  }

  return (
    <div className="chart-glass-tooltip p-stack-sm text-xs">
      {typeof label === 'number' && <p className="mb-1 font-medium text-on-surface">FPR {label.toFixed(3)}</p>}
      {payload.map((entry) => (
        <p key={entry.name} className="text-on-surface-variant">
          {entry.name}: TPR {entry.value?.toFixed(3)}
        </p>
      ))}
    </div>
  )
}

function RocCurve({ baseline, attention }: RocCurveProps) {
  const hasBaseline = Boolean(baseline && baseline.length > 0)
  const hasAttention = Boolean(attention && attention.length > 0)
  const alignedPoints = alignRocCurves(baseline, attention)

  if (!hasBaseline && !hasAttention) {
    return (
      <div className="flex min-h-64 items-center justify-center text-center">
        <div>
          <p className="font-medium text-on-surface">
            ROC curve data unavailable
          </p>

          <p className="mt-stack-sm text-sm text-on-surface-variant">
            The metrics API did not return FPR/TPR points for these models.
          </p>
        </div>
      </div>
    )
  }

  return (
    <div>
      <div className="chart-animate h-80 w-full" role="img" aria-label="ROC curve comparing baseline and attention models">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={alignedPoints} margin={{ top: 8, right: 16, bottom: 8, left: 0 }}>
            <CartesianGrid
              strokeDasharray="3 3"
              stroke="var(--color-outline-variant)"
            />

            <XAxis
              type="number"
              dataKey="fpr"
              domain={[0, 1]}
              tickFormatter={(value: number) => value.toFixed(1)}
              stroke="var(--color-outline)"
              fontSize={12}
              label={{
                value: 'False Positive Rate',
                position: 'insideBottom',
                offset: -4,
                fontSize: 12,
                fill: 'var(--color-on-surface-variant)',
              }}
            />

            <YAxis
              type="number"
              domain={[0, 1]}
              tickFormatter={(value: number) => value.toFixed(1)}
              stroke="var(--color-outline)"
              fontSize={12}
              label={{
                value: 'True Positive Rate',
                angle: -90,
                position: 'insideLeft',
                fontSize: 12,
                fill: 'var(--color-on-surface-variant)',
              }}
            />

            <Tooltip content={<RocTooltip />} />

            <ReferenceLine
              segment={[
                { x: 0, y: 0 },
                { x: 1, y: 1 },
              ]}
              stroke="var(--color-outline-variant)"
              strokeDasharray="6 6"
            />

            {hasBaseline && (
              <Line
                name="Baseline CNN"
                dataKey="baseline"
                stroke="var(--color-chart-blue)"
                strokeWidth={2.25}
                dot={false}
                isAnimationActive={false}
              />
            )}

            {hasAttention && (
              <Line
                name="Attention-Gated CNN"
                dataKey="attention"
                stroke="var(--color-chart-orange)"
                strokeWidth={2.25}
                dot={false}
                isAnimationActive={false}
              />
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="mt-stack-md flex flex-wrap gap-stack-md text-sm">
        {hasBaseline && (
          <span className="inline-flex items-center gap-2 text-on-surface-variant">
            <span className="h-0.5 w-5 rounded-full bg-chart-blue" />
            Baseline CNN
          </span>
        )}

        {hasAttention && (
          <span className="inline-flex items-center gap-2 font-medium text-on-surface">
            <span className="h-0.5 w-5 rounded-full bg-chart-orange" />
            Attention-Gated CNN
          </span>
        )}
      </div>
    </div>
  )
}

export function ModelPerformance() {
  const baselineQuery = useMetrics('baseline')
  const attentionQuery = useMetrics('attention')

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
        <Card className="!border-error p-container-padding">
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

  const baseline = baselineQuery.data.default_threshold_metrics
  const attention = attentionQuery.data.default_threshold_metrics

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
    <div className="space-y-8">
      <div className="border-b border-stroke pb-6">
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

        <section className="p-container-padding">
          <p className="text-lg font-semibold text-on-surface">
            Primary Endpoint
          </p>

          <p className="mt-stack-sm text-sm text-on-surface-variant">
            Area Under the ROC Curve
          </p>

          <div className="glass-panel mt-stack-lg rounded-xl border border-stroke p-5 shadow-sm">
            <div className="flex items-end gap-stack-md">
              <span className="text-5xl font-semibold text-medical-blue">
                {formatScore(attention.roc_auc)}
              </span>

              <span className="pb-stack-sm text-lg text-on-surface-variant line-through">
                {formatScore(baseline.roc_auc)}
              </span>
            </div>

            <div className="mt-stack-md">
              <Badge
                className={aucDelta > 0 ? 'performance-improvement' : undefined}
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
          </div>

          <p className="mt-stack-lg text-sm leading-relaxed text-on-surface-variant">
            ROC-AUC summarizes the model&apos;s ability to distinguish
            lesion-present from lesion-absent DWI slices across decision
            thresholds.
          </p>
        </section>
      </div>

      <div className="grid gap-stack-md xl:grid-cols-[minmax(0,1.45fr)_minmax(320px,1fr)]">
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

          <div className="mt-stack-lg grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-stroke bg-stroke">
            <div className="bg-surface p-container-padding">
              <p className="text-sm text-on-surface-variant">True Positive</p>

              <p className="mt-stack-sm font-mono text-3xl font-medium tabular-nums text-on-surface">
                {attention.tp}
              </p>
            </div>

            <div className="bg-surface p-container-padding">
              <p className="text-sm text-on-surface-variant">
                False Positive
              </p>

              <p className="mt-stack-sm font-mono text-3xl font-medium tabular-nums text-on-surface">
                {attention.fp}
              </p>
            </div>

            <div className="bg-surface p-container-padding">
              <p className="text-sm text-on-surface-variant">
                False Negative
              </p>

              <p className="mt-stack-sm font-mono text-3xl font-medium tabular-nums text-on-surface">
                {attention.fn}
              </p>
            </div>

            <div className="bg-surface p-container-padding">
              <p className="text-sm text-on-surface-variant">True Negative</p>

              <p className="mt-stack-sm font-mono text-3xl font-medium tabular-nums text-on-surface">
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
