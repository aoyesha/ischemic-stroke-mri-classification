import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  fetchUploadGradCam,
  ApiError,
  type ModelName,
  type UploadGradCamResponse,
} from '../lib/api'
import { downloadRenderedResult } from '../lib/downloadRenderedResult'
import { UploadSliceViewer } from './UploadSliceViewer'

vi.mock('../lib/api', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../lib/api')>()),
  fetchUploadGradCam: vi.fn(),
}))
vi.mock('../lib/downloadRenderedResult', () => ({ downloadRenderedResult: vi.fn() }))

const masked: UploadGradCamResponse = {
  upload_id: 'upload-1',
  slice_index: 42,
  model: 'attention',
  probability: 0.62,
  ground_truth: 1,
  dice_score: 0.1645,
  binarization_top_percent: 1.1,
  target_layer: 'conv_blocks[-1].attention_gate (post-attention-gate features)',
  original_image_png: 'original',
  heatmap_overlay_png: 'overlay',
  heatmap_mask_outline_png: 'outline',
}

const unmasked: UploadGradCamResponse = {
  ...masked,
  ground_truth: null,
  dice_score: null,
  heatmap_mask_outline_png: null,
}

function renderViewer(
  options: { hasMask?: boolean; threshold?: number; onExpired?: () => void } = {},
) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const props = {
    uploadId: 'upload-1',
    sliceIndex: 42,
    model: 'attention' as ModelName,
    hasMask: options.hasMask ?? true,
    threshold: options.threshold ?? 0.65,
    onExpired: options.onExpired ?? vi.fn(),
  }
  const view = render(
    <QueryClientProvider client={client}>
      <UploadSliceViewer {...props} />
    </QueryClientProvider>,
  )
  return {
    ...view,
    rerenderViewer: (next: Partial<typeof props>) =>
      view.rerender(
        <QueryClientProvider client={client}>
          <UploadSliceViewer {...props} {...next} />
        </QueryClientProvider>,
      ),
  }
}

describe('UploadSliceViewer', () => {
  beforeEach(() => {
    vi.mocked(fetchUploadGradCam).mockReset()
    vi.mocked(downloadRenderedResult).mockReset()
  })
  afterEach(() => vi.unstubAllGlobals())

  it('shows three images, neutral Dice, and a prediction at the chosen threshold with a mask', async () => {
    vi.mocked(fetchUploadGradCam).mockResolvedValue(masked)
    renderViewer()

    expect(await screen.findByRole('img', { name: /Original DWI slice/ })).toHaveAttribute(
      'src',
      'data:image/png;base64,original',
    )
    expect(screen.getAllByRole('img')).toHaveLength(3)
    expect(screen.getByText('62.0%')).toBeInTheDocument()
    expect(screen.getByText('No Ischemic Stroke')).toBeInTheDocument()
    expect(screen.getByText('Ischemic Stroke')).toBeInTheDocument()
    expect(screen.getByText('0.165')).toBeInTheDocument()
    expect(screen.getByText('Top 1.1% heatmap pixels')).toBeInTheDocument()
    expect(screen.queryByText(/good|bad/i)).not.toBeInTheDocument()
    expect(screen.getByText('conv_blocks[-1].attention_gate')).toBeInTheDocument()
    expect(screen.getByText('Jet')).toBeInTheDocument()
  })

  it('shows two images and no mask metrics without a mask', async () => {
    vi.mocked(fetchUploadGradCam).mockResolvedValue(unmasked)
    renderViewer({ hasMask: false })

    await screen.findByRole('img', { name: /Original DWI slice/ })
    expect(screen.getAllByRole('img')).toHaveLength(2)
    expect(screen.queryByText('Ground truth')).not.toBeInTheDocument()
    expect(screen.queryByText('Dice coefficient')).not.toBeInTheDocument()
    expect(screen.queryByText('Heatmap + expert mask outline')).not.toBeInTheDocument()
  })

  it('shows pulsing placeholders while a new heatmap loads', () => {
    vi.mocked(fetchUploadGradCam).mockReturnValue(new Promise(() => {}))
    renderViewer({ hasMask: false })

    expect(screen.getAllByRole('status')).toHaveLength(4)
    expect(screen.queryByRole('img')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Download' })).toBeDisabled()
  })

  it('calls onExpired for a 404 instead of showing an error', async () => {
    const onExpired = vi.fn()
    vi.mocked(fetchUploadGradCam).mockRejectedValue(new ApiError(404, 'Upload not found'))
    renderViewer({ onExpired })

    await waitFor(() => expect(onExpired).toHaveBeenCalledTimes(1))
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('shows other request errors', async () => {
    vi.mocked(fetchUploadGradCam).mockRejectedValue(new ApiError(422, 'Rendering failed'))
    renderViewer()

    expect(await screen.findByRole('alert')).toHaveTextContent('Rendering failed')
  })

  it('fetches new slice and model keys and reuses the first slice from cache', async () => {
    vi.mocked(fetchUploadGradCam).mockImplementation(async (params) => ({
      ...unmasked,
      slice_index: params.slice_index,
      model: params.model,
      probability: params.slice_index === 42 ? 0.62 : 0.9,
    }))
    const view = renderViewer({ hasMask: false })
    await screen.findByText('62.0%')

    view.rerenderViewer({ sliceIndex: 43 })
    await screen.findByText('90.0%')
    view.rerenderViewer({ sliceIndex: 43, model: 'baseline' })
    await screen.findByText('Baseline 2D CNN')
    view.rerenderViewer({ sliceIndex: 42 })
    await screen.findByText('62.0%')

    expect(
      vi
        .mocked(fetchUploadGradCam)
        .mock.calls.map(([params]) => [params.slice_index, params.model]),
    ).toEqual([
      [42, 'attention'],
      [43, 'attention'],
      [43, 'baseline'],
    ])
  })

  it('downloads an uploaded image with a generic filename and no source identifiers', async () => {
    vi.mocked(fetchUploadGradCam).mockResolvedValue(unmasked)
    renderViewer({ hasMask: false })
    await screen.findByRole('img', { name: /Original DWI slice/ })

    await userEvent.click(screen.getByRole('button', { name: 'Download' }))

    expect(downloadRenderedResult).toHaveBeenCalledWith(
      expect.objectContaining({
        title: 'Uploaded case · Slice 42',
        filename: 'uploaded-case_slice-42_attention.png',
        outlineImage: null,
      }),
    )
    expect(JSON.stringify(vi.mocked(downloadRenderedResult).mock.calls)).not.toContain('upload-1')
  })
})
