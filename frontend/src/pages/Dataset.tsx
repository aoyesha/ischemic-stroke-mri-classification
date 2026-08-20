import { useQuery } from '@tanstack/react-query'

import dwiPreview from '../assets/dataset-dwi.png'
import adcPreview from '../assets/dataset-adc.png'
import maskPreview from '../assets/dataset-mask.png'

import { fetchDatasetSummary } from '../lib/api'

function FolderIcon() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      className="h-5 w-5"
      aria-hidden="true"
    >
      <path d="M3.5 6.5h6l2 2h9v9a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z" />
      <path d="M3.5 9h17" />
    </svg>
  )
}

function ModalityIcon() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      className="h-5 w-5"
      aria-hidden="true"
    >
      <circle cx="12" cy="7" r="2.3" />
      <path d="M12 9.5v9" />
      <path d="M12 12c-4 0-6-2.4-6-5" />
      <path d="M12 12c4 0 6-2.4 6-5" />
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

function ArrowIcon() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      className="h-4 w-4"
      aria-hidden="true"
    >
      <path d="M5 12h14" />
      <path d="m15 8 4 4-4 4" />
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
    <div className="flex h-[25px] overflow-hidden rounded-[4px] text-[9px] font-semibold text-white">
      <div
        className="flex items-center justify-center bg-[#111a31]"
        style={{ width: `${train}%` }}
      >
        {train}% Train
      </div>

      <div
        className="flex items-center justify-center bg-[#0875dd]"
        style={{ width: `${val}%` }}
      >
        {val}% Val
      </div>

      <div
        className="flex items-center justify-center bg-[#007f78]"
        style={{ width: `${test}%` }}
      >
        {test}% Test
      </div>
    </div>
  )
}

function PreviewCard({
  src,
  label,
}: {
  src: string
  label: string
}) {
  return (
    <div className="group relative overflow-hidden rounded-[6px] border border-white/10 bg-black">
      <img
        src={src}
        alt={label}
        className="h-[185px] w-full object-cover transition duration-200 group-hover:scale-[1.015]"
      />

      <div className="absolute bottom-2 left-2 rounded-[3px] bg-black/55 px-2.5 py-1 text-[10px] font-medium text-white backdrop-blur-sm">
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
      <div className="p-8">
        <div className="rounded-lg border border-[#d9dfe8] bg-white p-6">
          <p className="font-medium text-[#222936]">
            Loading dataset summary…
          </p>
        </div>
      </div>
    )
  }

  if (summaryQuery.error || !summaryQuery.data) {
    return (
      <div className="p-8">
        <div className="rounded-lg border border-red-200 bg-red-50 p-6">
          <p className="font-semibold text-red-700">
            Unable to load dataset
          </p>

          <p className="mt-1 text-sm text-red-600">
            {summaryQuery.error instanceof Error
              ? summaryQuery.error.message
              : 'The dataset summary API did not return data.'}
          </p>
        </div>
      </div>
    )
  }

  const summary = summaryQuery.data

  const total = Math.max(summary.n_cases, 1)

  const trainPercent = Math.round(
    (summary.n_train / total) * 100,
  )

  const valPercent = Math.round(
    (summary.n_val / total) * 100,
  )

  const testPercent = Math.round(
    (summary.n_test / total) * 100,
  )

  const modalities = summary.available_modalities.map(
    (value) => value.toUpperCase(),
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

    const blob = new Blob(
      [JSON.stringify(metadata, null, 2)],
      {
        type: 'application/json',
      },
    )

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
    <div className="px-6 py-6 lg:px-8">
      <div className="mx-auto w-full max-w-[1160px]">
        {/* Dataset heading */}
        <div className="mb-6">
          <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
            <div>
              <h1 className="text-[29px] font-semibold tracking-[-0.025em] text-[#20252d]">
                {summary.name}
              </h1>

              <p className="mt-2 max-w-[760px] text-[13px] leading-[1.55] text-[#565f6b]">
                Ischemic Stroke Lesion Segmentation dataset.
                The gold standard for benchmarking segmentation
                algorithms on multi-modal MRI scans.
              </p>
            </div>

            <button
              type="button"
              onClick={exportMetadata}
              className="inline-flex h-[34px] shrink-0 items-center justify-center gap-2 rounded-[6px] border border-[#bec6d1] bg-white px-4 text-[11px] font-semibold text-[#343c48] shadow-[0_1px_2px_rgba(15,23,42,0.04)] transition hover:bg-[#f8fafc]"
            >
              <DownloadIcon />
              Export Meta
            </button>
          </div>
        </div>

        {/* Overview cards */}
        <div className="grid gap-3 lg:grid-cols-[1fr_1fr_2.05fr]">
          {/* Total Cases */}
          <div className="rounded-[9px] border border-[#d6dce5] bg-white p-4 shadow-[0_1px_2px_rgba(15,23,42,0.035)]">
            <div className="flex items-start justify-between">
              <h2 className="text-[14px] font-semibold text-[#252c35]">
                Total Cases
              </h2>

              <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#dce8ff] text-[#3676e8]">
                <FolderIcon />
              </div>
            </div>

            <div className="mt-3 text-[31px] font-semibold leading-none tracking-[-0.03em] text-[#14181f]">
              {summary.n_cases}
            </div>

            <p className="mt-2 text-[10px] font-medium text-[#525b67]">
              Multi-modal MRI Scans
            </p>
          </div>

          {/* Primary modality */}
          <div className="rounded-[9px] border border-[#d6dce5] bg-white p-4 shadow-[0_1px_2px_rgba(15,23,42,0.035)]">
            <div className="flex items-start justify-between">
              <h2 className="text-[14px] font-semibold text-[#252c35]">
                Primary Modality
              </h2>

              <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#dce8ff] text-[#3676e8]">
                <ModalityIcon />
              </div>
            </div>

            <div className="mt-3 text-[31px] font-semibold leading-none tracking-[-0.03em] text-[#14181f]">
              {summary.input_modality.toUpperCase()}
            </div>

            <p className="mt-2 text-[10px] font-medium text-[#525b67]">
              Diffusion-Weighted Imaging
            </p>
          </div>

          {/* Channels + annotations */}
          <div className="rounded-[9px] border border-[#d6dce5] bg-white p-4 shadow-[0_1px_2px_rgba(15,23,42,0.035)]">
            <h2 className="text-[14px] font-semibold text-[#252c35]">
              Available Channels &amp; Annotations
            </h2>

            <div className="mt-4 grid gap-5 sm:grid-cols-[1.05fr_1fr]">
              <div>
                <p className="text-[9px] font-semibold uppercase tracking-[0.055em] text-[#59616d]">
                  Imaging Modalities
                </p>

                <div className="mt-2 flex flex-wrap gap-2">
                  {modalities.map((modality) => (
                    <span
                      key={modality}
                      className={`rounded-[4px] border px-2.5 py-1 text-[9px] font-semibold ${
                        modality ===
                        summary.input_modality.toUpperCase()
                          ? 'border-[#bac7dc] bg-[#e8edf5] text-[#343c47]'
                          : 'border-[#d1d6dd] bg-[#f3f4f6] text-[#5f6670]'
                      }`}
                    >
                      {modality}
                    </span>
                  ))}
                </div>
              </div>

              <div>
                <p className="text-[9px] font-semibold uppercase tracking-[0.055em] text-[#59616d]">
                  Ground Truth
                </p>

                <div className="mt-2 flex items-start gap-2 text-[10px] leading-5 text-[#343b45]">
                  <span className="mt-0.5">
                    <AnnotationIcon />
                  </span>

                  <span>
                    Expert-annotated lesion masks
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Split + integrity */}
        <div className="mt-3 grid gap-3 lg:grid-cols-[2.05fr_1fr]">
          {/* Dataset split */}
          <div className="rounded-[9px] border border-[#d6dce5] bg-white p-4 shadow-[0_1px_2px_rgba(15,23,42,0.035)]">
            <div className="flex items-center justify-between">
              <h2 className="text-[14px] font-semibold text-[#252c35]">
                Dataset Split Distribution
              </h2>

              <span className="text-[9px] font-semibold text-[#525b67]">
                n = {summary.n_cases} subjects
              </span>
            </div>

            <div className="mt-4">
              <PercentageBar
                train={trainPercent}
                val={valPercent}
                test={testPercent}
              />
            </div>

            <div className="mt-3 grid grid-cols-3 gap-3">
              <div className="rounded-[5px] bg-[#f0f1f3] px-3 py-3 text-center">
                <span className="mx-auto mb-2 block h-2.5 w-2.5 rounded-full bg-[#111a31]" />

                <div className="text-[29px] font-semibold leading-none text-[#15191f]">
                  {summary.n_train}
                </div>

                <div className="mt-2 text-[9px] font-semibold uppercase tracking-[0.07em] text-[#555d68]">
                  Training
                </div>
              </div>

              <div className="rounded-[5px] bg-[#f0f1f3] px-3 py-3 text-center">
                <span className="mx-auto mb-2 block h-2.5 w-2.5 rounded-full bg-[#0875dd]" />

                <div className="text-[29px] font-semibold leading-none text-[#15191f]">
                  {summary.n_val}
                </div>

                <div className="mt-2 text-[9px] font-semibold uppercase tracking-[0.07em] text-[#555d68]">
                  Validation
                </div>
              </div>

              <div className="rounded-[5px] bg-[#f0f1f3] px-3 py-3 text-center">
                <span className="mx-auto mb-2 block h-2.5 w-2.5 rounded-full bg-[#00473f]" />

                <div className="text-[29px] font-semibold leading-none text-[#15191f]">
                  {summary.n_test}
                </div>

                <div className="mt-2 text-[9px] font-semibold uppercase tracking-[0.07em] text-[#555d68]">
                  Testing
                </div>
              </div>
            </div>
          </div>

          {/* Integrity note */}
          <div className="rounded-[9px] border border-[#ffaaa1] bg-[#ffd9d5] p-4 shadow-[0_1px_2px_rgba(15,23,42,0.025)]">
            <div className="flex items-center gap-2 text-[#c4322c]">
              <ShieldIcon />

              <h2 className="text-[14px] font-semibold">
                Data Integrity Note
              </h2>
            </div>

            <p className="mt-3 text-[10px] leading-[1.55] text-[#b83630]">
              Strict patient-level splitting is enforced across all
              cohorts. Scans from the same patient across different
              timepoints (if applicable) are guaranteed to remain
              within the same split (Train, Val, or Test).
            </p>

            <div className="mt-4 rounded-[5px] bg-[#fff0ee] px-3 py-3 text-[9px] font-semibold leading-[1.45] text-[#b83630]">
              This protocol strictly prevents data leakage and
              ensures validity of evaluation metrics.
            </div>
          </div>
        </div>

        {/* Preview gallery */}
        <div className="mt-3 overflow-hidden rounded-[9px] bg-[#111a31] p-4 shadow-[0_1px_2px_rgba(15,23,42,0.05)]">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-[14px] font-semibold text-[#aeb8d1]">
              Sample Modality Previews
            </h2>

            <span className="inline-flex items-center gap-1 text-[9px] font-medium text-[#b8c3dd]">
              View full gallery
              <ArrowIcon />
            </span>
          </div>

          <div className="grid gap-3 md:grid-cols-3">
            <PreviewCard
              src={dwiPreview}
              label="DWI Channel"
            />

            <PreviewCard
              src={adcPreview}
              label="ADC Map"
            />

            <PreviewCard
              src={maskPreview}
              label="Ground Truth Mask"
            />
          </div>
        </div>

        {/* Required manuscript/data note */}
        <div className="mt-3 rounded-[7px] border border-[#d9dfe7] bg-[#f7f8fa] px-4 py-3">
          <p className="text-[10px] leading-[1.55] text-[#5c6470]">
            <span className="font-semibold text-[#3d4652]">
              Model input:
            </span>{' '}
            DWI only. ADC and FLAIR are available in the ISLES 2022
            dataset but are not used as model inputs in this study.
          </p>
        </div>
      </div>
    </div>
  )
}