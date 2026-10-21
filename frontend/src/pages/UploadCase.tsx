import { UploadCaseForm } from '../components/UploadCaseForm'
import { UploadCaseResults } from '../components/UploadCaseResults'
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
        <UploadCaseResults result={result} />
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
