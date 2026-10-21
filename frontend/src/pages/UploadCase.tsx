import { UploadCaseForm } from '../components/UploadCaseForm'
import { useUploadCase } from '../hooks/useUploadCase'
import { ApiError } from '../lib/api'

function uploadErrorMessage(error: unknown): string | undefined {
  if (!error) return undefined
  if (error instanceof ApiError) return error.message
  return 'Could not reach the analysis service. Check that the backend is running and try again.'
}

export function UploadCase() {
  const uploadMutation = useUploadCase()
  const result = uploadMutation.data

  return (
    <div className="mx-auto max-w-[1040px] space-y-6 pb-4">
      <header className="border-b border-stroke pb-5">
        <p className="text-xs font-semibold uppercase tracking-[0.16em] text-secondary">
          Research workspace
        </p>
        <h1 className="mt-2 text-3xl font-semibold tracking-tight text-on-surface">Upload Case</h1>
        <p className="mt-2 max-w-2xl text-sm leading-6 text-on-surface-variant">
          Run both classifiers and Grad-CAM on an ISLES 2022 DWI volume, optionally with its expert
          lesion mask.
        </p>
      </header>

      {result ? (
        // Placeholder until the results view (U3) replaces it.
        <section className="rounded-md border border-stroke bg-surface p-5 shadow-sm" role="status">
          <h2 className="text-xl font-semibold tracking-tight text-on-surface">Case analyzed</h2>
          <p className="mt-1 text-sm text-on-surface-variant">
            {result.n_usable_slices} of {result.n_total_slices} slices are usable brain-tissue
            slices.
          </p>
        </section>
      ) : (
        <UploadCaseForm
          isSubmitting={uploadMutation.isPending}
          onSubmit={(files) => uploadMutation.mutate(files)}
          submitError={uploadErrorMessage(uploadMutation.error)}
        />
      )}
    </div>
  )
}
