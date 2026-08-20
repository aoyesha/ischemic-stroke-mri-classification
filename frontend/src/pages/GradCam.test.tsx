import { render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { GradCam } from './GradCam'

vi.mock('../hooks/useSubjects', () => ({
  useSubjects: () => ({
    data: [{ subject_id: 'sub-strokecase0022', split: 'test', has_lesion: true }],
    isLoading: false,
    isError: false,
  }),
}))

vi.mock('../hooks/useSubjectSlices', () => ({
  useSubjectSlices: () => ({
    data: [{ slice_index: 12, label: 1, lesion_pixel_count: 184 }],
    isLoading: false,
    isError: false,
  }),
}))

vi.mock('../hooks/useGradCam', () => ({
  useGradCam: () => ({
    data: {
      subject_id: 'sub-strokecase0022',
      slice_index: 12,
      model: 'attention',
      probability: 0.942,
      ground_truth: 1,
      dice_score: 0.1645,
      binarization_top_percent: 1.1,
      target_layer: 'conv_blocks[-1].attention_gate (post-attention-gate features)',
      original_image_png: 'original-image',
      heatmap_overlay_png: 'heatmap-image',
      heatmap_mask_outline_png: 'outlined-image',
    },
    isLoading: false,
    isFetching: false,
    isError: false,
  }),
}))

describe('GradCam', () => {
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
})
