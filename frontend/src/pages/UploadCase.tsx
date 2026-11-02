import { useEffect, useRef, useState } from 'react'
import { UploadCaseForm } from '../components/UploadCaseForm'
import { UploadCaseResults } from '../components/UploadCaseResults'
import { useUploadCase } from '../hooks/useUploadCase'
import { useDeleteUpload } from '../hooks/useDeleteUpload'
import { ApiError, bestEffortDeleteUpload } from '../lib/api'

const EXPIRY_MESSAGE = 'This upload expired. Please upload the case again.'

function uploadErrorMessage(error: unknown): string | undefined {
  if (!error) return undefined
  if (error instanceof ApiError) return error.message
  return 'Could not reach the analysis service. Check that the backend is running and try again.'
}

export function UploadCase() {
  const uploadMutation = useUploadCase()
  const deleteMutation = useDeleteUpload()
  const [formNotice, setFormNotice] = useState<string>()
  const [showForm, setShowForm] = useState(false)
  const [isDeleting, setIsDeleting] = useState(false)
  const [deleteError, setDeleteError] = useState<string>()
  const activeUploadId = useRef<string | undefined>(undefined)
  const deleting = useRef(false)
  const result = showForm ? undefined : uploadMutation.data
  if (result) activeUploadId.current = result.upload_id

  useEffect(() => {
    const cleanup = () => {
      const uploadId = activeUploadId.current
      activeUploadId.current = undefined
      if (uploadId) bestEffortDeleteUpload(uploadId)
    }
    window.addEventListener('pagehide', cleanup)
    return () => {
      window.removeEventListener('pagehide', cleanup)
      cleanup()
    }
  }, [])

  function handleExpired() {
    activeUploadId.current = undefined
    setFormNotice(EXPIRY_MESSAGE)
    setShowForm(true)
    setDeleteError(undefined)
    uploadMutation.reset()
  }

  async function handleDelete(uploadAnother: boolean) {
    if (!result || deleting.current) return
    deleting.current = true
    setIsDeleting(true)
    setDeleteError(undefined)
    try {
      await deleteMutation.mutateAsync(result.upload_id)
      activeUploadId.current = undefined
      uploadMutation.reset()
      setShowForm(true)
      setFormNotice(uploadAnother ? undefined : 'Upload deleted.')
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) handleExpired()
      else setDeleteError(uploadErrorMessage(error))
    } finally {
      deleting.current = false
      setIsDeleting(false)
    }
  }

  return (
    <div className="mx-auto max-w-[1240px] space-y-6 pb-4">
      <header className="border-b border-stroke pb-5">
        <p className="text-xs font-semibold normal-case tracking-normal text-secondary">
          Research workspace
        </p>
        <h1 className="mt-2 text-3xl font-semibold tracking-normal text-on-surface">Upload Case</h1>
        <p className="mt-2 max-w-2xl text-sm leading-6 text-on-surface-variant">
          Run both classifiers and Grad-CAM on an ISLES 2022 DWI volume, optionally with its expert
          lesion mask.
        </p>
      </header>

      {formNotice && (
        <p
          className={`rounded-md border px-4 py-3 text-sm ${formNotice === EXPIRY_MESSAGE ? 'border-error/30 bg-error-container text-on-error-container' : 'border-stroke bg-app-bg text-on-surface'}`}
          role={formNotice === EXPIRY_MESSAGE ? 'alert' : 'status'}
        >
          {formNotice}
        </p>
      )}

      {result ? (
        <UploadCaseResults
          result={result}
          onExpired={handleExpired}
          onDelete={() => void handleDelete(false)}
          onUploadAnother={() => void handleDelete(true)}
          isDeleting={isDeleting}
          deleteError={deleteError}
        />
      ) : (
        <UploadCaseForm
          isSubmitting={uploadMutation.isPending}
          onFilesChange={() => {
            if (uploadMutation.error) uploadMutation.reset()
          }}
          onSubmit={(files) => {
            setFormNotice(undefined)
            setShowForm(false)
            uploadMutation.mutate(files)
          }}
          submitError={uploadMutation.error instanceof ApiError && uploadMutation.error.status === 404
            ? EXPIRY_MESSAGE
            : uploadErrorMessage(uploadMutation.error)}
        />
      )}
    </div>
  )
}
