import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it } from 'vitest'
import type { UploadCaseResponse } from '../lib/api'
import { UploadCaseResults } from './UploadCaseResults'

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

describe('UploadCaseResults', () => {
  beforeEach(() => {
    window.localStorage.clear()
  })

  it('shows the notice, summary and ground-truth columns for a case with a mask', () => {
    render(<UploadCaseResults result={withMask} />)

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
    render(<UploadCaseResults result={withoutMask} />)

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
    render(<UploadCaseResults result={withMask} />)

    expect(selectedSlice()).toHaveTextContent('Slice 30 · Attention-Gated 2D CNN')
    expect(selectedSlice()).toHaveTextContent('0.950')
    expect(within(rowFor(30)).getByRole('button', { name: 'Slice 30' })).toHaveAttribute(
      'aria-pressed',
      'true',
    )
  })

  it('selects a slice from the table and jumps back to the highest probability', async () => {
    const user = userEvent.setup()
    render(<UploadCaseResults result={withMask} />)

    await user.click(rowFor(10))
    expect(selectedSlice()).toHaveTextContent('Slice 10')
    expect(selectedSlice()).toHaveTextContent('0.200')

    await user.click(screen.getByRole('button', { name: 'Highest probability' }))
    expect(selectedSlice()).toHaveTextContent('Slice 30')
  })

  it('recomputes predictions locally when the model or threshold changes', async () => {
    const user = userEvent.setup()
    render(<UploadCaseResults result={withMask} />)

    await user.click(screen.getByRole('button', { name: 'F1-Optimized' }))
    // Attention F1 threshold 0.65: slice 20 (0.6) is now a missed lesion.
    expect(screen.getByText('0.65', { selector: 'span.font-mono.text-sm' })).toBeInTheDocument()
    expect(within(rowFor(20)).getByText('Incorrect')).toBeInTheDocument()

    await user.click(screen.getByRole('radio', { name: 'Baseline 2D CNN' }))
    // Baseline F1 threshold 0.52: slice 20 (0.9) is correct, slice 30 (0.4) is missed.
    expect(screen.getByText('0.52', { selector: 'span.font-mono.text-sm' })).toBeInTheDocument()
    expect(within(rowFor(20)).getByText('Correct')).toBeInTheDocument()
    expect(within(rowFor(30)).getByText('Incorrect')).toBeInTheDocument()
    expect(window.localStorage.getItem('ischemic-ai-model')).toBe('baseline')
  })
})
