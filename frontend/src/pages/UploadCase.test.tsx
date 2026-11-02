import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiError, type UploadCaseResponse } from '../lib/api'
import { UploadCase } from './UploadCase'

const mutation = vi.hoisted(() => ({
  mutate: vi.fn(),
  reset: vi.fn(),
  isPending: false,
  error: null as unknown,
  data: undefined as UploadCaseResponse | undefined,
}))
const gradcam = vi.hoisted(() => ({ error: null as unknown }))
const deletion = vi.hoisted(() => ({ mutateAsync: vi.fn() }))
const cleanup = vi.hoisted(() => ({ bestEffortDeleteUpload: vi.fn() }))

vi.mock('../lib/api', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../lib/api')>()),
  bestEffortDeleteUpload: cleanup.bestEffortDeleteUpload,
}))

vi.mock('../hooks/useUploadCase', () => ({
  useUploadCase: () => mutation,
}))
vi.mock('../hooks/useDeleteUpload', () => ({
  useDeleteUpload: () => deletion,
}))
vi.mock('../hooks/useUploadGradCam', () => ({
  useUploadGradCam: () => ({
    data: undefined,
    error: gradcam.error,
    isError: Boolean(gradcam.error),
    isPending: !gradcam.error,
  }),
}))

function niftiFile(name: string, size = 1024): File {
  const file = new File([new Uint8Array(8)], name, { lastModified: 1 })
  Object.defineProperty(file, 'size', { value: size })
  return file
}

const dwiInput = () => screen.getByLabelText(/DWI volume/, { selector: 'input' })
const maskInput = () => screen.getByLabelText(/Expert lesion mask/, { selector: 'input' })
const submitButton = () => screen.getByRole('button', { name: 'Analyze case' })

const result: UploadCaseResponse = {
  upload_id: 'abc',
  has_mask: false,
  n_total_slices: 73,
  n_usable_slices: 1,
  expires_in_seconds: 900,
  default_threshold: 0.5,
  f1_optimized_thresholds: { baseline: 0.52, attention: 0.65 },
  notice: 'Research prototype',
  warnings: [],
  slices: [
    {
      slice_index: 42,
      lesion_pixel_count: null,
      label: null,
      baseline_probability: 0.3,
      attention_probability: 0.8,
    },
  ],
}

describe('UploadCase', () => {
  beforeEach(() => {
    mutation.mutate.mockReset()
    mutation.reset.mockReset()
    mutation.isPending = false
    mutation.error = null
    mutation.data = undefined
    gradcam.error = null
    deletion.mutateAsync.mockReset()
    deletion.mutateAsync.mockResolvedValue({ deleted: true })
    cleanup.bestEffortDeleteUpload.mockReset()
  })

  it('needs a DWI volume before it can submit, and sends the DWI with the optional mask', async () => {
    const user = userEvent.setup()
    render(<UploadCase />)

    expect(screen.getByRole('heading', { name: 'Upload Case' })).toBeInTheDocument()
    expect(submitButton()).toBeDisabled()

    const dwi = niftiFile('case_dwi.nii.gz', 2 * 1024 * 1024)
    const mask = niftiFile('case_msk.nii.gz')
    await user.upload(dwiInput(), dwi)
    await user.upload(maskInput(), mask)

    expect(screen.getByText('2.0 MB')).toBeInTheDocument()
    expect(submitButton()).toBeEnabled()

    await user.click(submitButton())

    expect(mutation.mutate).toHaveBeenCalledWith({ dwi, mask })
  })

  it('rejects a non-NIfTI file without sending a request', async () => {
    // As if the user picked "All files" in the file dialog, bypassing the accept filter.
    const user = userEvent.setup({ applyAccept: false })
    render(<UploadCase />)

    await user.upload(dwiInput(), niftiFile('slice.png'))

    expect(screen.getByText('Choose a .nii or .nii.gz file.')).toBeInTheDocument()
    expect(dwiInput()).toHaveAttribute('aria-invalid', 'true')
    expect(submitButton()).toBeDisabled()
    expect(mutation.mutate).not.toHaveBeenCalled()
  })

  it('rejects a file over the 50 MB limit', async () => {
    const user = userEvent.setup()
    render(<UploadCase />)

    await user.upload(dwiInput(), niftiFile('case_dwi.nii.gz', 60 * 1024 * 1024))

    expect(screen.getByText('This file is 60.0 MB; the limit is 50.0 MB.')).toBeInTheDocument()
    expect(submitButton()).toBeDisabled()
  })

  it('rejects the same file in both fields', async () => {
    const user = userEvent.setup()
    render(<UploadCase />)
    const dwi = niftiFile('case_dwi.nii.gz')

    await user.upload(dwiInput(), dwi)
    await user.upload(maskInput(), dwi)

    expect(screen.getByText(/The mask is the same file as the DWI volume/)).toBeInTheDocument()
    expect(submitButton()).toBeDisabled()
  })

  it('clears a chosen mask', async () => {
    const user = userEvent.setup()
    render(<UploadCase />)

    await user.upload(dwiInput(), niftiFile('case_dwi.nii.gz'))
    await user.upload(maskInput(), niftiFile('case_dwi.nii.gz'))
    expect(submitButton()).toBeDisabled()

    await user.click(screen.getByRole('button', { name: 'Clear Expert lesion mask' }))

    expect(screen.queryByText(/The mask is the same file/)).not.toBeInTheDocument()
    expect(submitButton()).toBeEnabled()
  })

  it('shows the backend error message when the upload is rejected', () => {
    const detail =
      'The file in the DWI field looks like a binary lesion mask, not a DWI scan. Check that the DWI volume and the mask are not swapped.'
    mutation.error = new ApiError(422, detail)
    render(<UploadCase />)

    expect(screen.getByRole('alert')).toHaveTextContent(detail)
  })

  it('clears an old backend error when the user changes a file', async () => {
    mutation.error = new ApiError(422, 'The DWI and mask shapes do not match.')
    const user = userEvent.setup()
    const { rerender } = render(<UploadCase />)

    expect(screen.getByRole('alert')).toHaveTextContent('shapes do not match')
    await user.upload(dwiInput(), niftiFile('replacement_dwi.nii'))

    expect(mutation.reset).toHaveBeenCalledOnce()
    mutation.error = null
    rerender(<UploadCase />)
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('explains a network failure', () => {
    mutation.error = new TypeError('Failed to fetch')
    render(<UploadCase />)

    expect(screen.getByRole('alert')).toHaveTextContent(/Could not reach the analysis service/)
  })

  it('shows the expiry message for a 404 upload endpoint response', () => {
    mutation.error = new ApiError(404, 'Upload not found or expired')
    render(<UploadCase />)

    expect(screen.getByRole('alert')).toHaveTextContent(
      'This upload expired. Please upload the case again.',
    )
  })

  it('disables the form while the case is being analyzed', () => {
    mutation.isPending = true
    render(<UploadCase />)

    expect(screen.getByRole('button', { name: 'Analyzing case…' })).toBeDisabled()
    expect(dwiInput()).toBeDisabled()
    expect(maskInput()).toBeDisabled()
  })

  it('replaces the form with the result once the case is analyzed', () => {
    mutation.data = {
      upload_id: 'abc',
      has_mask: true,
      n_total_slices: 73,
      n_usable_slices: 62,
      expires_in_seconds: 900,
      default_threshold: 0.5,
      f1_optimized_thresholds: { baseline: 0.52, attention: 0.65 },
      notice: 'Research prototype, not for clinical use.',
      warnings: [],
      slices: [],
    }
    render(<UploadCase />)

    expect(screen.queryByRole('form', { name: 'Upload case' })).not.toBeInTheDocument()
    expect(screen.getByText('Usable brain-tissue slices of 73')).toBeInTheDocument()
    expect(screen.getByText('Research prototype, not for clinical use.')).toBeInTheDocument()
  })

  it('returns to the form with an expiry message when the viewer receives a 404', async () => {
    mutation.data = result
    gradcam.error = new ApiError(404, 'Upload not found or expired')
    render(<UploadCase />)

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'This upload expired. Please upload the case again.',
    )
    expect(screen.getByRole('form', { name: 'Upload case' })).toBeInTheDocument()
    expect(mutation.reset).toHaveBeenCalledTimes(1)
  })

  it('deletes the upload before returning to the form with confirmation', async () => {
    mutation.data = result
    const user = userEvent.setup()
    const { unmount } = render(<UploadCase />)

    await user.click(screen.getByRole('button', { name: 'Delete upload' }))
    await user.click(screen.getByRole('button', { name: 'Confirm delete' }))

    expect(deletion.mutateAsync).toHaveBeenCalledWith('abc')
    expect(await screen.findByRole('status')).toHaveTextContent('Upload deleted.')
    expect(screen.getByRole('form', { name: 'Upload case' })).toBeInTheDocument()
    expect(mutation.reset).toHaveBeenCalledOnce()
    unmount()
    expect(cleanup.bestEffortDeleteUpload).not.toHaveBeenCalled()
  })

  it('waits for deletion before showing the upload-another form', async () => {
    mutation.data = result
    let finishDelete!: (value: { deleted: boolean }) => void
    deletion.mutateAsync.mockReturnValue(
      new Promise((resolve) => {
        finishDelete = resolve
      }),
    )
    const user = userEvent.setup()
    render(<UploadCase />)

    await user.click(screen.getByRole('button', { name: 'Upload another case' }))
    expect(deletion.mutateAsync).not.toHaveBeenCalled()
    await user.click(screen.getByRole('button', { name: 'Continue to upload' }))
    expect(deletion.mutateAsync).toHaveBeenCalledWith('abc')
    expect(screen.queryByRole('form', { name: 'Upload case' })).not.toBeInTheDocument()

    finishDelete({ deleted: true })
    expect(await screen.findByRole('form', { name: 'Upload case' })).toBeInTheDocument()
    expect(screen.queryByText('Upload deleted.')).not.toBeInTheDocument()
  })

  it('handles a 404 from delete as expiry', async () => {
    mutation.data = result
    deletion.mutateAsync.mockRejectedValue(new ApiError(404, 'Upload not found or expired'))
    const user = userEvent.setup()
    render(<UploadCase />)

    await user.click(screen.getByRole('button', { name: 'Delete upload' }))
    await user.click(screen.getByRole('button', { name: 'Confirm delete' }))

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'This upload expired. Please upload the case again.',
    )
    expect(screen.getByRole('form', { name: 'Upload case' })).toBeInTheDocument()
  })

  it('keeps the result available when deletion fails for another reason', async () => {
    mutation.data = result
    deletion.mutateAsync.mockRejectedValue(new ApiError(503, 'Service unavailable'))
    const user = userEvent.setup()
    render(<UploadCase />)

    await user.click(screen.getByRole('button', { name: 'Delete upload' }))
    await user.click(screen.getByRole('button', { name: 'Confirm delete' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Service unavailable')
    expect(screen.getByRole('button', { name: 'Delete upload' })).toBeEnabled()
    expect(mutation.reset).not.toHaveBeenCalled()
  })

  it('sends quiet best-effort cleanup on pagehide and unmount', () => {
    mutation.data = result
    const { unmount } = render(<UploadCase />)

    window.dispatchEvent(new Event('pagehide'))
    expect(cleanup.bestEffortDeleteUpload).toHaveBeenCalledWith('abc')

    unmount()
    expect(cleanup.bestEffortDeleteUpload).toHaveBeenCalledTimes(1)
  })

  it('cleans up the active upload when the route unmounts', () => {
    mutation.data = result
    const { unmount } = render(<UploadCase />)

    unmount()

    expect(cleanup.bestEffortDeleteUpload).toHaveBeenCalledWith('abc')
  })
})
