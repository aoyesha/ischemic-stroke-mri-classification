import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiError, type UploadCaseResponse } from '../lib/api'
import { UploadCase } from './UploadCase'

const mutation = vi.hoisted(() => ({
  mutate: vi.fn(),
  isPending: false,
  error: null as unknown,
  data: undefined as UploadCaseResponse | undefined,
}))

vi.mock('../hooks/useUploadCase', () => ({
  useUploadCase: () => mutation,
}))

function niftiFile(name: string, size = 1024): File {
  const file = new File([new Uint8Array(8)], name, { lastModified: 1 })
  Object.defineProperty(file, 'size', { value: size })
  return file
}

const dwiInput = () => screen.getByLabelText(/DWI volume/, { selector: 'input' })
const maskInput = () => screen.getByLabelText(/Expert lesion mask/, { selector: 'input' })
const submitButton = () => screen.getByRole('button', { name: 'Analyze case' })

describe('UploadCase', () => {
  beforeEach(() => {
    mutation.mutate.mockReset()
    mutation.isPending = false
    mutation.error = null
    mutation.data = undefined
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

  it('explains a network failure', () => {
    mutation.error = new TypeError('Failed to fetch')
    render(<UploadCase />)

    expect(screen.getByRole('alert')).toHaveTextContent(/Could not reach the analysis service/)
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
})
