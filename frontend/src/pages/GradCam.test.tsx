import { act, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { GradCam } from './GradCam'
import type { ModelName } from '../lib/api'
import { downloadRenderedResult } from '../lib/downloadRenderedResult'

vi.mock('../lib/downloadRenderedResult', () => ({ downloadRenderedResult: vi.fn() }))

vi.mock('../hooks/useSubjects', () => ({
  useSubjects: () => ({
    data: [
      { subject_id: 'sub-strokecase0022', split: 'test', has_lesion: true },
      { subject_id: 'sub-strokecase0023', split: 'train', has_lesion: false },
    ],
    isLoading: false,
    isError: false,
  }),
}))

vi.mock('../hooks/useSubjectSlices', () => ({
  useSubjectSlices: () => ({
    data: [
      { slice_index: 12, label: 1, lesion_pixel_count: 184 },
      { slice_index: 20, label: 0, lesion_pixel_count: 0 },
    ],
    isLoading: false,
    isError: false,
  }),
}))

const GRADCAM_DATA_BY_MODEL: Record<ModelName, { target_layer: string }> = {
  attention: { target_layer: 'conv_blocks[-1].attention_gate (post-attention-gate features)' },
  baseline: { target_layer: 'conv_blocks[-1].conv (final convolutional layer)' },
}

vi.mock('../hooks/useGradCam', () => ({
  useGradCam: (_subjectId: unknown, _sliceIndex: unknown, model: ModelName) => ({
    data: {
      subject_id: 'sub-strokecase0022',
      slice_index: 12,
      model,
      probability: 0.942,
      ground_truth: 1,
      dice_score: 0.1645,
      binarization_top_percent: 1.1,
      ...GRADCAM_DATA_BY_MODEL[model],
      original_image_png: 'original-image',
      heatmap_overlay_png: 'heatmap-image',
      heatmap_mask_outline_png: 'outlined-image',
    },
    isLoading: false,
    isFetching: false,
    isError: false,
  }),
}))

let bestSliceData: Record<string, unknown> | undefined

const refetchBestSlice = vi.fn().mockImplementation(async () => {
  bestSliceData = {
    subject_id: 'sub-strokecase0022',
    slice_index: 20,
    selection_criterion: 'highest_probability_no_lesion',
    ground_truth: 0,
    lesion_pixel_count: 0,
    dice_score: null,
    binarization_top_percent: 1.1,
    baseline_probability: 0.12,
    attention_probability: 0.08,
    default_threshold: 0.5,
    f1_optimized_threshold: 0.4,
    predicted_label_default: 0,
    predicted_label_f1_optimized: 0,
    figure_png: 'best-slice-figure',
  }
  return { data: bestSliceData }
})

vi.mock('../hooks/useBestSlice', () => ({
  useBestSlice: () => ({
    data: bestSliceData,
    isFetching: false,
    isError: false,
    refetch: refetchBestSlice,
  }),
}))

describe('GradCam', () => {
  beforeEach(() => {
    window.localStorage.clear()
    bestSliceData = undefined
    refetchBestSlice.mockClear()
  })

  it('presents API-backed comparison images and neutral per-slice metrics', () => {
    render(<GradCam />)

    expect(screen.getByRole('heading', { name: 'Grad-CAM Visualization' })).toBeInTheDocument()
    expect(screen.getByText('94.2%')).toBeInTheDocument()
    expect(screen.getByText('Ischemic Stroke')).toBeInTheDocument()
    expect(screen.getByText('0.165')).toBeInTheDocument()
    expect(
      screen.getByRole('img', { name: 'Original DWI slice for sub-strokecase0022, slice 12' }),
    ).toHaveAttribute('src', 'data:image/png;base64,original-image')
    expect(
      screen.getByRole('img', {
        name: 'Grad-CAM heatmap overlay for sub-strokecase0022, slice 12',
      }),
    ).toHaveAttribute('src', 'data:image/png;base64,heatmap-image')
    expect(
      screen.getByRole('img', {
        name: 'Grad-CAM heatmap with expert mask outline for sub-strokecase0022, slice 12',
      }),
    ).toHaveAttribute('src', 'data:image/png;base64,outlined-image')
    expect(screen.getByText('Attention-Gated 2D CNN')).toBeInTheDocument()
    expect(screen.getByText('conv_blocks[-1].attention_gate')).toBeInTheDocument()
    expect(screen.getByText('Jet')).toBeInTheDocument()
    expect(screen.queryByText(/threshold/i)).not.toBeInTheDocument()
  })

  it('reflects the real per-model architecture and target layer when Baseline CNN is selected', async () => {
    render(<GradCam />)

    await userEvent.click(screen.getByRole('combobox', { name: 'Model' }))
    await userEvent.click(screen.getByRole('option', { name: 'Baseline CNN' }))

    expect(screen.getByText('Baseline 2D CNN')).toBeInTheDocument()
    expect(screen.getByText('conv_blocks[-1].conv')).toBeInTheDocument()
    expect(screen.getByText('final convolutional layer')).toBeInTheDocument()
    expect(screen.queryByText('Attention-Gated 2D CNN')).not.toBeInTheDocument()
    expect(screen.queryByText('conv_blocks[-1].attention_gate')).not.toBeInTheDocument()
  })

  it('jumps to the backend-selected best slice and marks it as selected', async () => {
    render(<GradCam />)

    expect(screen.getByRole('combobox', { name: 'Grad-CAM slice' })).toHaveTextContent('Slice 12')

    await userEvent.click(screen.getByRole('button', { name: 'Best slice' }))

    expect(refetchBestSlice).toHaveBeenCalledTimes(1)
    expect(screen.getByRole('combobox', { name: 'Grad-CAM slice' })).toHaveTextContent('Slice 20')
    expect(screen.getByRole('button', { name: 'Best slice ✓' })).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('Best slice selected: Slice 20.')

    await userEvent.click(screen.getByRole('button', { name: 'Best slice ✓' }))
    expect(screen.getByRole('status')).toHaveTextContent('Already viewing the best slice for this case.')
    expect(refetchBestSlice).toHaveBeenCalledTimes(1)
  })

  it('shows a loading popup while the best-slice request is pending', async () => {
    let finishRequest: ((value: { data: { subject_id: string; slice_index: number } }) => void) | undefined
    refetchBestSlice.mockImplementationOnce(() => new Promise((resolve) => { finishRequest = resolve }))
    render(<GradCam />)

    await userEvent.click(screen.getByRole('button', { name: 'Best slice' }))
    expect(screen.getByRole('status')).toHaveTextContent('Finding the best slice for this case…')

    await act(async () => finishRequest?.({ data: { subject_id: 'sub-strokecase0022', slice_index: 20 } }))
    expect(screen.getByRole('status')).toHaveTextContent('Best slice selected: Slice 20.')
  })

  it('opens a searchable case menu over a blurred backdrop and clears the search', async () => {
    const user = userEvent.setup()
    render(<GradCam />)

    await user.click(screen.getByRole('button', { name: 'Show case list' }))
    expect(screen.getByRole('button', { name: 'Dismiss dropdown' })).toBeInTheDocument()
    expect(screen.getByRole('listbox', { name: 'Available cases' })).toBeInTheDocument()

    await user.type(screen.getByRole('combobox', { name: 'Grad-CAM case' }), '0023')
    expect(screen.getByRole('option', { name: /sub-strokecase0023/ })).toBeInTheDocument()
    expect(screen.queryByRole('option', { name: /sub-strokecase0022/ })).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Clear search' }))
    expect(screen.getAllByRole('option')).toHaveLength(2)
  })

  it('shows available cases when the selected case field receives focus', async () => {
    render(<GradCam />)

    await userEvent.click(screen.getByRole('combobox', { name: 'Grad-CAM case' }))

    expect(screen.getByRole('listbox', { name: 'Available cases' })).toBeInTheDocument()
    expect((screen.getByRole('combobox', { name: 'Grad-CAM case' }) as HTMLInputElement).value).toContain('sub-strokecase0022')
    expect(screen.getAllByRole('option')).toHaveLength(2)
  })

  it('enables the download button once a rendered result is available', () => {
    render(<GradCam />)

    expect(screen.getByRole('button', { name: 'Download' })).toBeEnabled()
  })

  it('keeps the existing case title and download filename', async () => {
    render(<GradCam />)
    await userEvent.click(screen.getByRole('button', { name: 'Download' }))

    expect(downloadRenderedResult).toHaveBeenCalledWith(expect.objectContaining({
      title: 'Case sub-strokecase0022 · Slice 12',
      filename: 'sub-strokecase0022_slice-12_attention.png',
    }))
  })
})
