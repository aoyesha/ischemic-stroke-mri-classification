import { useQuery } from '@tanstack/react-query'

import dwiPreview from '../assets/dataset-dwi.png'
import adcPreview from '../assets/dataset-adc.png'
import maskPreview from '../assets/dataset-mask.png'

import { Badge } from '../components/ui/Badge'
import { Card } from '../components/ui/Card'
import { StatTile } from '../components/ui/StatTile'
import { fetchDatasetSummary } from '../lib/api'

function AnnotationIcon() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      className="h-4 w-4"
      aria-hidden="true"
    >
      <circle cx="12" cy="12" r="6" />
      <path d="M12 3v3" />
      <path d="M12 18v3" />
      <path d="M3 12h3" />
      <path d="M18 12h3" />
    </svg>
  )
}

function ShieldIcon() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.9"
      className="h-5 w-5"
      aria-hidden="true"
    >
      <path d="M12 3 19 6v5c0 4.7-2.7 8-7 10-4.3-2-7-5.3-7-10V6z" />
      <path d="M12 8v5" />
      <circle cx="12" cy="16" r=".7" fill="currentColor" />
    </svg>
  )
}

function DownloadIcon() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      className="h-4 w-4"
      aria-hidden="true"
    >
      <path d="M12 4v10" />
      <path d="m8.5 10.5 3.5 3.5 3.5-3.5" />
      <path d="M5 18h14" />
    </svg>
  )
}

function PercentageBar({
  train,
  val,
  test,
}: {
  train: number
  val: number
  test: number
}) {
  return (
    <div className="flex h-6 overflow-hidden rounded text-xs font-semibold text-on-primary">
      <div
        className="flex items-center justify-center bg-navy"
        style={{ width: `${train}%` }}
      >
        {train}% Train
      </div>

      <div
        className="flex items-center justify-center bg-medical-blue"
        style={{ width: `${val}%` }}
      >
        {val}% Val
      </div>

      <div
        className="flex items-center justify-center bg-teal"
        style={{ width: `${test}%` }}
      >
        {test}% Test
      </div>
    </div>
  )
}

function PreviewCard({ src, label }: { src: string; label: string }) {
  return (
    <div className="group relative overflow-hidden rounded bg-navy">
      <img
        src={src}
        alt={label}
        className="h-48 w-full object-cover transition duration-200 group-hover:scale-[1.015]"
      />

      <div className="absolute bottom-2 left-2 rounded-sm bg-navy/80 px-2.5 py-1 text-xs font-medium text-on-primary backdrop-blur-sm">
        {label}
      </div>
    </div>
  )
}

export function Dataset() {
  const summaryQuery = useQuery({
    queryKey: ['dataset-summary'],
    queryFn: fetchDatasetSummary,
  })

  if (summaryQuery.isLoading) {
    return (
      <div className="p-container-padding">
        <Card className="p-container-padding">
          <p className="font-medium text-on-surface">
            Loading dataset summary…
          </p>
        </Card>
      </div>
    )
  }

  if (summaryQuery.error || !summaryQuery.data) {
    return (
      <div className="p-container-padding">
        <Card className="!border-error p-container-padding">
          <p className="font-medium text-error">Unable to load dataset</p>

          <p className="mt-stack-sm text-sm text-on-surface-variant">
            {summaryQuery.error instanceof Error
              ? summaryQuery.error.message
              : 'The dataset summary API did not return data.'}
          </p>
        </Card>
      </div>
    )
  }

  const summary = summaryQuery.data

  const total = Math.max(summary.n_cases, 1)
  const trainPercent = Math.round((summary.n_train / total) * 100)
  const valPercent = Math.round((summary.n_val / total) * 100)
  const testPercent = Math.round((summary.n_test / total) * 100)

  const modalities = summary.available_modalities.map((value) =>
    value.toUpperCase(),
  )

  function exportMetadata() {
    const metadata = {
      dataset: summary.name,
      total_cases: summary.n_cases,
      split: {
        train: summary.n_train,
        validation: summary.n_val,
        test: summary.n_test,
      },
      input_modality: summary.input_modality,
      available_modalities: summary.available_modalities,
      device: summary.device,
      checkpoints: summary.checkpoints,
    }

    const blob = new Blob([JSON.stringify(metadata, null, 2)], {
      type: 'application/json',
    })

    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')

    link.href = url
    link.download = 'isles-2022-metadata.json'

    document.body.appendChild(link)
    link.click()
    link.remove()

    URL.revokeObjectURL(url)
  }

  return (
    <div className="space-y-stack-lg p-container-padding">
      <div className="flex flex-col justify-between gap-stack-md sm:flex-row sm:items-end">
        <div>
          <p className="text-sm font-medium text-medical-blue">
            Dataset Overview
          </p>

          <h1 className="mt-stack-sm text-3xl font-semibold text-on-surface">
            {summary.name}
          </h1>

          <p className="mt-stack-sm max-w-2xl text-on-surface-variant">
            Ischemic Stroke Lesion Segmentation dataset. The gold standard
            for benchmarking segmentation algorithms on multi-modal MRI
            scans.
          </p>
        </div>

        <button
          type="button"
          onClick={exportMetadata}
          className="inline-flex shrink-0 items-center justify-center gap-stack-sm rounded border border-stroke bg-surface px-stack-md py-stack-sm text-sm font-medium text-on-surface-variant shadow-sm transition hover:bg-app-bg"
        >
          <DownloadIcon />
          Export Meta
        </button>
      </div>

      {/* Overview cards */}
      <div className="grid gap-stack-md lg:grid-cols-[1fr_1fr_2fr]">
        <StatTile value={summary.n_cases} label="Total Cases" />

        <StatTile
          value={summary.input_modality.toUpperCase()}
          label="Primary Modality"
        />

        <Card className="p-container-padding">
          <h2 className="text-lg font-semibold text-on-surface">
            Available Channels &amp; Annotations
          </h2>

          <div className="mt-stack-md grid gap-stack-lg sm:grid-cols-2">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wide text-on-surface-variant">
                Imaging Modalities
              </p>

              <div className="mt-stack-sm flex flex-wrap gap-stack-sm">
                {modalities.map((modality) => (
                  <Badge
                    key={modality}
                    variant={
                      modality === summary.input_modality.toUpperCase()
                        ? 'info'
                        : 'neutral'
                    }
                  >
                    {modality}
                  </Badge>
                ))}
              </div>
            </div>

            <div>
              <p className="text-xs font-semibold uppercase tracking-wide text-on-surface-variant">
                Ground Truth
              </p>

              <div className="mt-stack-sm flex items-start gap-stack-sm text-sm text-on-surface">
                <span className="mt-0.5 text-on-surface-variant">
                  <AnnotationIcon />
                </span>

                <span>Expert-annotated lesion masks</span>
              </div>
            </div>
          </div>
        </Card>
      </div>

      {/* Split + integrity */}
      <div className="grid gap-stack-md lg:grid-cols-[2fr_1fr]">
        <Card className="p-container-padding">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold text-on-surface">
              Dataset Split Distribution
            </h2>

            <span className="text-xs font-semibold text-on-surface-variant">
              n = {summary.n_cases} subjects
            </span>
          </div>

          <div className="mt-stack-md">
            <PercentageBar
              train={trainPercent}
              val={valPercent}
              test={testPercent}
            />
          </div>

          <div className="mt-stack-md grid grid-cols-3 gap-stack-sm">
            <StatTile value={summary.n_train} label="Training" />
            <StatTile value={summary.n_val} label="Validation" />
            <StatTile value={summary.n_test} label="Testing" />
          </div>
        </Card>

        <Card className="!border-error !bg-error-container p-container-padding">
          <div className="flex items-center gap-stack-sm text-on-error-container">
            <ShieldIcon />

            <h2 className="text-lg font-semibold">Data Integrity Note</h2>
          </div>

          <p className="mt-stack-md text-sm leading-relaxed text-on-error-container">
            Strict patient-level splitting is enforced across all cohorts.
            Every 2D slice extracted from a patient&apos;s 3D DWI volume is
            kept within a single split (Train, Val, or Test) — no patient
            is ever divided across splits.
          </p>

          <div className="mt-stack-md rounded bg-surface p-stack-sm text-xs font-semibold leading-relaxed text-on-error-container">
            This protocol prevents leakage between highly correlated
            slices from the same scan and ensures the validity of
            evaluation metrics.
          </div>
        </Card>
      </div>

      {/* Preview gallery */}
      <Card className="overflow-hidden bg-navy p-container-padding">
        <div className="mb-stack-md flex items-center justify-between">
          <h2 className="text-lg font-semibold text-on-primary">
            Sample Modality Previews
          </h2>
        </div>

        <div className="grid gap-stack-md md:grid-cols-3">
          <PreviewCard src={dwiPreview} label="DWI Channel" />
          <PreviewCard src={adcPreview} label="ADC Map" />
          <PreviewCard src={maskPreview} label="Ground Truth Mask" />
        </div>
      </Card>

      {/* Required manuscript/data note */}
      <Card className="bg-table-header px-container-padding py-stack-md">
        <p className="text-sm leading-relaxed text-on-surface-variant">
          <span className="font-semibold text-on-surface">
            Model input:
          </span>{' '}
          DWI only. ADC and FLAIR are available in the ISLES 2022 dataset
          but are not used as model inputs in this study.
        </p>
      </Card>
    </div>
  )
}
