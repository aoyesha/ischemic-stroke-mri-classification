import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fetchUploadGradCam, type UploadCaseResponse } from '../lib/api'
import { UploadCaseResults } from './UploadCaseResults'

vi.mock('../lib/api', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../lib/api')>()),
  fetchUploadGradCam: vi.fn(),
}))

const withMask: UploadCaseResponse = {
  upload_id: 'abc',
  has_mask: true,
  n_total_slices: 73,
  n_usable_slices: 3,
  expires_in_seconds: 900,
  default_threshold: 0.5,
  f1_optimized_thresholds: { baseline: 0.52, attention: 0.65 },
  notice: 'Research prototype, not for clinical use.',
  warnings: [],
  slices: [
    {
      slice_index: 10,
      lesion_pixel_count: 0,
      label: 0,
      baseline_probability: 0.1,
      attention_probability: 0.2,
    },
    {
      slice_index: 20,
      lesion_pixel_count: 140,
      label: 1,
      baseline_probability: 0.9,
      attention_probability: 0.6,
    },
    {
      slice_index: 30,
      lesion_pixel_count: 300,
      label: 1,
      baseline_probability: 0.4,
      attention_probability: 0.95,
    },
  ],
}

const withoutMask: UploadCaseResponse = {
  ...withMask,
  has_mask: false,
  warnings: ['The volume does not look skull-stripped (most voxels are non-zero).'],
  slices: withMask.slices.map((slice) => ({ ...slice, label: null, lesion_pixel_count: null })),
}

const rows = () => within(screen.getByRole('region', { name: 'Usable slices' })).getAllByRole('row')
const rowFor = (sliceIndex: number) =>
  rows().find((row) => within(row).queryByRole('button', { name: `Slice ${sliceIndex}` }))!
const selectedSlice = () => screen.getByRole('region', { name: 'Selected slice' })

function renderResults(result: UploadCaseResponse, onDelete = vi.fn(), onUploadAnother = vi.fn()) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <UploadCaseResults
        onExpired={vi.fn()}
        onDelete={onDelete}
        onUploadAnother={onUploadAnother}
        isDeleting={false}
        result={result}
      />
    </QueryClientProvider>,
  )
}

describe('UploadCaseResults', () => {
  beforeEach(() => {
    window.localStorage.clear()
    vi.mocked(fetchUploadGradCam).mockReset()
    vi.mocked(fetchUploadGradCam).mockImplementation(async (params) => ({
      upload_id: params.upload_id,
      slice_index: params.slice_index,
      model: params.model,
      probability: 0.95,
      ground_truth: 1,
      dice_score: 0.1645,
      binarization_top_percent: 1.1,
      target_layer: 'conv_blocks[-1].attention_gate',
      original_image_png: 'original',
      heatmap_overlay_png: 'overlay',
      heatmap_mask_outline_png: 'outline',
    }))
  })

  it('shows the notice, summary and ground-truth columns for a case with a mask', () => {
    renderResults(withMask)

    expect(screen.getByRole('note')).toHaveTextContent('Research prototype, not for clinical use.')
    expect(screen.queryByRole('region', { name: 'Upload warnings' })).not.toBeInTheDocument()
    expect(screen.getByText('Usable brain-tissue slices of 73')).toBeInTheDocument()
    expect(screen.getByText('Provided')).toBeInTheDocument()
    expect(screen.getByText('Lesion-positive slices (expert mask)')).toBeInTheDocument()
    expect(screen.getByRole('columnheader', { name: 'Ground truth' })).toBeInTheDocument()
    expect(rows()).toHaveLength(4)

    // Attention model, default threshold 0.5: slice 20 (0.6) is a correct positive.
    expect(within(rowFor(20)).getByText('Correct')).toBeInTheDocument()
    expect(within(rowFor(20)).getByText('140')).toBeInTheDocument()
  })

  it('hides every ground-truth field when no mask was uploaded, and lists the warnings', () => {
    renderResults(withoutMask)

    expect(screen.getByRole('region', { name: 'Upload warnings' })).toHaveTextContent(
      'does not look skull-stripped',
    )
    expect(screen.getByText('Not provided')).toBeInTheDocument()
    expect(screen.queryByText('Lesion-positive slices (expert mask)')).not.toBeInTheDocument()
    expect(screen.queryByRole('columnheader', { name: 'Ground truth' })).not.toBeInTheDocument()
    expect(screen.queryByText(/Ground truth/)).not.toBeInTheDocument()
    expect(screen.queryByText(/Correct|Incorrect/)).not.toBeInTheDocument()
  })

  it('selects the highest-probability slice for the current model by default', () => {
    renderResults(withMask)

    expect(selectedSlice()).toHaveTextContent('Slice 30 · Attention-Gated 2D CNN')
    expect(selectedSlice()).toHaveTextContent('Slice 30')
    expect(within(rowFor(30)).getByRole('button', { name: 'Slice 30' })).toHaveAttribute(
      'aria-pressed',
      'true',
    )
  })

  it('selects a slice from the table and jumps back to the highest probability', async () => {
    const user = userEvent.setup()
    renderResults(withMask)

    await user.click(rowFor(10))
    expect(selectedSlice()).toHaveTextContent('Slice 10')
    expect(selectedSlice()).toHaveTextContent('Slice 10')

    await user.click(screen.getByRole('button', { name: 'Highest probability' }))
    expect(selectedSlice()).toHaveTextContent('Slice 30')
  })

  it('selects a usable slice from the dropdown', async () => {
    const user = userEvent.setup()
    renderResults(withMask)

    await user.click(screen.getByRole('combobox', { name: 'Select slice' }))
    await user.click(screen.getByRole('option', { name: 'Slice 10' }))

    expect(selectedSlice()).toHaveTextContent('Slice 10 · Attention-Gated 2D CNN')
    expect(screen.getByRole('combobox', { name: 'Select slice' })).toHaveTextContent('Slice 10')
    expect(within(rowFor(10)).getByRole('button', { name: 'Slice 10' })).toHaveAttribute(
      'aria-pressed',
      'true',
    )
  })

  it('recomputes predictions locally when the model or threshold changes', async () => {
    const user = userEvent.setup()
    renderResults(withMask)

    await user.click(screen.getByRole('button', { name: 'F1-Optimized' }))
    // Attention F1 threshold 0.65: slice 20 (0.6) is now a missed lesion.
    expect(screen.getByText('0.65', { selector: 'span.font-mono.text-sm' })).toBeInTheDocument()
    expect(within(rowFor(20)).getByText('Incorrect')).toBeInTheDocument()

    await user.click(screen.getByRole('radio', { name: 'Baseline 2D CNN' }))
    // Baseline F1 threshold 0.52: slice 20 (0.9) is correct, slice 30 (0.4) is missed.
    expect(screen.getByText('0.52', { selector: 'span.font-mono.text-sm' })).toBeInTheDocument()
    expect(within(rowFor(20)).getByText('Correct')).toBeInTheDocument()
    expect(within(rowFor(30)).getByText('Incorrect')).toBeInTheDocument()
    expect(window.localStorage.getItem('ischemic-ai-model')).toBeNull()
  })

  it('shows the server-provided inactivity period beside the lifecycle controls', () => {
    renderResults({ ...withMask, expires_in_seconds: 600 })

    expect(screen.getByRole('button', { name: 'Delete upload' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Upload another case' })).toBeInTheDocument()
    expect(
      screen.getByText('Kept in memory for up to 10 minutes of inactivity'),
    ).toBeInTheDocument()
  })

  it('requires confirmation before deleting an upload', async () => {
    const user = userEvent.setup()
    const onDelete = vi.fn()
    renderResults(withMask, onDelete)

    await user.click(screen.getByRole('button', { name: 'Delete upload' }))
    expect(screen.getByRole('alertdialog', { name: 'Delete upload?' })).toBeInTheDocument()
    expect(onDelete).not.toHaveBeenCalled()

    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
    expect(onDelete).not.toHaveBeenCalled()

    await user.click(screen.getByRole('button', { name: 'Delete upload' }))
    await user.click(screen.getByRole('button', { name: 'Confirm delete' }))
    expect(onDelete).toHaveBeenCalledOnce()
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
  })

  it('dismisses delete confirmation with Escape', async () => {
    const user = userEvent.setup()
    const onDelete = vi.fn()
    renderResults(withMask, onDelete)

    await user.click(screen.getByRole('button', { name: 'Delete upload' }))
    await user.keyboard('{Escape}')

    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
    expect(onDelete).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: 'Delete upload' })).toHaveFocus()
  })

  it('requires confirmation before replacing the current upload', async () => {
    const user = userEvent.setup()
    const onUploadAnother = vi.fn()
    renderResults(withMask, vi.fn(), onUploadAnother)

    await user.click(screen.getByRole('button', { name: 'Upload another case' }))
    expect(screen.getByRole('alertdialog', { name: 'Upload another case?' })).toBeInTheDocument()
    expect(onUploadAnother).not.toHaveBeenCalled()

    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(onUploadAnother).not.toHaveBeenCalled()

    await user.click(screen.getByRole('button', { name: 'Upload another case' }))
    await user.click(screen.getByRole('button', { name: 'Continue to upload' }))
    expect(onUploadAnother).toHaveBeenCalledOnce()
  })

  it('passes the selected slice, model and threshold into the heatmap viewer', async () => {
    const user = userEvent.setup()
    renderResults(withMask)
    await screen.findByRole('img', { name: /Original DWI slice for uploaded case, slice 30/ })
    expect(fetchUploadGradCam).toHaveBeenCalledWith({
      upload_id: 'abc',
      slice_index: 30,
      model: 'attention',
    })

    await user.click(rowFor(10))
    await screen.findByRole('img', { name: /Original DWI slice for uploaded case, slice 10/ })
    expect(fetchUploadGradCam).toHaveBeenCalledWith({
      upload_id: 'abc',
      slice_index: 10,
      model: 'attention',
    })

    await user.click(screen.getByRole('radio', { name: 'Baseline 2D CNN' }))
    await screen.findByText('Baseline 2D CNN', { selector: 'dd' })
    expect(fetchUploadGradCam).toHaveBeenCalledWith({
      upload_id: 'abc',
      slice_index: 10,
      model: 'baseline',
    })

    await user.click(screen.getByRole('button', { name: 'F1-Optimized' }))
    expect(selectedSlice()).toHaveTextContent('at 0.52 threshold')
  })
})
