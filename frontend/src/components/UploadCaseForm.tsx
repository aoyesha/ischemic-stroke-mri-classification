import { useRef, useState, type FormEvent } from 'react'
import { formatFileSize, isSameFile, MAX_UPLOAD_BYTES, validateNiftiFile } from '../lib/upload'

interface FileFieldProps {
  id: string
  label: string
  hint: string
  required?: boolean
  file: File | undefined
  error: string | undefined
  disabled: boolean
  onChange: (file: File | undefined) => void
}

function FileField({ id, label, hint, required, file, error, disabled, onChange }: FileFieldProps) {
  const inputRef = useRef<HTMLInputElement>(null)

  function clear() {
    if (inputRef.current) inputRef.current.value = ''
    onChange(undefined)
  }

  return (
    <div className="min-w-0">
      <label className="text-sm font-semibold text-on-surface" htmlFor={id}>
        {label}{' '}
        <span className="font-normal text-on-surface-variant">
          {required ? '(required)' : '(optional)'}
        </span>
      </label>
      <div className="mt-3 flex flex-wrap items-center gap-3">
        <input
          accept=".nii,.nii.gz,.gz"
          aria-describedby={`${id}-hint${error ? ` ${id}-error` : ''}`}
          aria-invalid={error ? true : undefined}
          className="min-w-0 flex-1 rounded-lg border border-outline-variant bg-surface text-sm text-on-surface-variant file:mr-3 file:border-0 file:border-r file:border-outline-variant file:bg-table-header file:px-3 file:py-3 file:text-sm file:font-medium file:text-on-surface hover:file:bg-stroke disabled:cursor-not-allowed disabled:opacity-50"
          disabled={disabled}
          id={id}
          onChange={(event) => onChange(event.target.files?.[0])}
          ref={inputRef}
          type="file"
        />
        {file && (
          <>
            <span className="font-mono text-xs text-on-surface-variant">
              {formatFileSize(file.size)}
            </span>
            <button
              className="rounded px-2 py-1 text-xs font-medium text-on-surface-variant transition hover:bg-app-bg hover:text-on-surface disabled:cursor-not-allowed disabled:opacity-50"
              disabled={disabled}
              aria-label={`Clear ${label}`}
              onClick={clear}
              type="button"
            >
              Clear
            </button>
          </>
        )}
      </div>
      <p className="mt-3 text-xs leading-5 text-on-surface-variant" id={`${id}-hint`}>
        {hint}
      </p>
      {error && (
        <p className="text-xs font-medium text-error" id={`${id}-error`}>
          {error}
        </p>
      )}
    </div>
  )
}

interface UploadCaseFormProps {
  onSubmit: (files: { dwi: File; mask?: File }) => void
  onFilesChange?: () => void
  isSubmitting: boolean
  submitError?: string
}

export function UploadCaseForm({
  onSubmit,
  onFilesChange,
  isSubmitting,
  submitError,
}: UploadCaseFormProps) {
  const [dwi, setDwi] = useState<File>()
  const [mask, setMask] = useState<File>()

  const dwiError = dwi && validateNiftiFile(dwi)
  const maskError =
    mask &&
    (validateNiftiFile(mask) ??
      (dwi && isSameFile(dwi, mask)
        ? 'The mask is the same file as the DWI volume. Choose the ..._msk file.'
        : undefined))
  const canSubmit = dwi !== undefined && !dwiError && !maskError && !isSubmitting

  function handleSubmit(event: FormEvent) {
    event.preventDefault()
    if (canSubmit) onSubmit({ dwi, mask })
  }

  return (
    <form
      aria-label="Upload case"
      className="glass-panel space-y-6 rounded-xl border border-stroke bg-surface p-6"
      onSubmit={handleSubmit}
    >
      <div className="border-b border-stroke pb-4">
        <p className="text-xs font-semibold normal-case tracking-normal text-secondary">
          ISLES 2022 case
        </p>
        <h2 className="mt-1 text-xl font-semibold tracking-normal text-on-surface">
          Choose the NIfTI files
        </h2>
        <p className="mt-1 text-sm text-on-surface-variant">
          Upload only anonymized ISLES 2022 data. Each file can be up to{' '}
          {formatFileSize(MAX_UPLOAD_BYTES)}.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-2 lg:gap-0">
        <div className="lg:pr-6">
          <FileField
            disabled={isSubmitting}
            error={dwiError}
            file={dwi}
            hint="The skull-stripped DWI volume, e.g. sub-strokecaseXXXX_ses-0001_dwi.nii.gz"
            id="upload-dwi"
            label="DWI volume"
            onChange={(file) => {
              setDwi(file)
              onFilesChange?.()
            }}
            required
          />
        </div>
        <div className="border-t border-stroke pt-6 lg:border-l lg:border-t-0 lg:py-0 lg:pl-6">
          <FileField
            disabled={isSubmitting}
            error={maskError}
            file={mask}
            hint="The expert lesion mask of the same case, e.g. sub-strokecaseXXXX_ses-0001_msk.nii.gz. Without it, ground truth and Dice are not shown."
            id="upload-mask"
            label="Expert lesion mask"
            onChange={(file) => {
              setMask(file)
              onFilesChange?.()
            }}
          />
        </div>
      </div>

      {submitError && (
        <p
          className="rounded border border-error/30 bg-error-container px-4 py-3 text-sm leading-6 text-on-error-container"
          role="alert"
        >
          {submitError}
        </p>
      )}

      <div className="flex flex-wrap items-center gap-3 border-t border-stroke pt-4">
        <button
          className="inline-flex h-10 items-center justify-center rounded-lg bg-secondary px-5 text-sm font-medium text-on-secondary transition-colors hover:bg-medical-blue disabled:cursor-not-allowed disabled:opacity-50"
          disabled={!canSubmit}
          type="submit"
        >
          {isSubmitting ? 'Analyzing case…' : 'Analyze case'}
        </button>
        {isSubmitting && (
          <p className="text-sm text-on-surface-variant" role="status">
            Running both models on every usable slice. This can take several seconds.
          </p>
        )}
      </div>
    </form>
  )
}
