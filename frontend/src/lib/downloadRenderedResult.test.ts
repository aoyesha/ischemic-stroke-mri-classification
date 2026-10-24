import { afterEach, describe, expect, it, vi } from 'vitest'
import { downloadRenderedResult, type RenderedDownload } from './downloadRenderedResult'

const unmasked: RenderedDownload = {
  title: 'Uploaded case · Slice 42',
  filename: 'uploaded-case_slice-42_attention.png',
  model: 'attention',
  probability: 0.62,
  threshold: 0.65,
  groundTruth: null,
  diceScore: null,
  originalImage: 'original',
  overlayImage: 'overlay',
  outlineImage: null,
}

function setupCanvas() {
  class LoadedImage {
    onload: (() => void) | null = null
    set src(_value: string) {
      queueMicrotask(() => this.onload?.())
    }
  }
  vi.stubGlobal('Image', LoadedImage)
  const ctx = { fillRect: vi.fn(), fillText: vi.fn(), drawImage: vi.fn() }
  const canvas = document.createElement('canvas')
  vi.spyOn(document, 'createElement').mockImplementation((tag) =>
    tag === 'canvas' ? canvas : Document.prototype.createElement.call(document, tag),
  )
  vi.spyOn(canvas, 'getContext').mockReturnValue(ctx as unknown as CanvasRenderingContext2D)
  vi.spyOn(canvas, 'toBlob').mockImplementation((callback) => callback(new Blob()))
  vi.stubGlobal('URL', { createObjectURL: vi.fn(() => 'blob:test'), revokeObjectURL: vi.fn() })
  const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
  return { ctx, canvas, click }
}

describe('downloadRenderedResult', () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('composes only two panels when the upload has no mask', async () => {
    const { ctx, canvas, click } = setupCanvas()
    await downloadRenderedResult(unmasked)

    expect(canvas.width).toBe(912)
    expect(ctx.drawImage).toHaveBeenCalledTimes(2)
    expect(ctx.fillText.mock.calls.flat().join(' ')).not.toContain('Ground truth')
    expect(ctx.fillText.mock.calls.flat().join(' ')).not.toContain('Dice:')
    expect(click).toHaveBeenCalledTimes(1)
  })

  it('keeps the existing three-panel masked presentation', async () => {
    const { ctx, canvas } = setupCanvas()
    await downloadRenderedResult({
      ...unmasked,
      title: 'Case sub-strokecase0022 · Slice 12 · Best slice',
      filename: 'sub-strokecase0022_slice-12_attention_best-slice.png',
      groundTruth: 1,
      diceScore: 0.1645,
      outlineImage: 'outline',
    })

    expect(canvas.width).toBe(1356)
    expect(ctx.drawImage).toHaveBeenCalledTimes(3)
    expect(ctx.fillText.mock.calls.flat().join(' ')).toContain('Dice: 0.165')
    expect(ctx.fillText.mock.calls.flat().join(' ')).toContain('Ground truth: Ischemic Stroke')
  })
})
