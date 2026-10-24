import type { ModelName } from './api'
import { MODEL_ARCHITECTURE } from './gradcamPresentation'

const IMAGE_DATA_PREFIX = 'data:image/png;base64,'
const PANEL_SIZE = 420
const GAP = 24
const HEADER_HEIGHT = 64
const LABEL_HEIGHT = 28

export interface RenderedDownload {
  title: string
  filename: string
  model: ModelName
  probability: number
  threshold: number
  groundTruth: number | null
  diceScore: number | null
  originalImage: string
  overlayImage: string
  outlineImage: string | null
}

function loadImage(base64: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error('Failed to load rendered slice image'))
    img.src = `${IMAGE_DATA_PREFIX}${base64}`
  })
}

export async function downloadRenderedResult(result: RenderedDownload): Promise<void> {
  const panels: [string, string][] = [
    [result.originalImage, 'Original DWI slice'],
    [result.overlayImage, 'Grad-CAM heatmap'],
  ]
  if (result.outlineImage) panels.push([result.outlineImage, 'Heatmap + expert mask outline'])
  const images = await Promise.all(panels.map(([image]) => loadImage(image)))

  const canvas = document.createElement('canvas')
  canvas.width = GAP * (panels.length + 1) + PANEL_SIZE * panels.length
  canvas.height = HEADER_HEIGHT + LABEL_HEIGHT + PANEL_SIZE + GAP
  const ctx = canvas.getContext('2d')
  if (!ctx) return

  ctx.fillStyle = '#0b1220'
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  ctx.fillStyle = '#f8fafc'
  ctx.font = '600 20px Inter, sans-serif'
  ctx.fillText(result.title, GAP, 30)

  ctx.font = '400 13px "JetBrains Mono", monospace'
  ctx.fillStyle = '#cbd5e1'
  const classification = result.probability >= result.threshold ? 'ischemic' : 'non-ischemic'
  const labels = [`Probability ${(result.probability * 100).toFixed(1)}% (${classification})`]
  if (result.groundTruth !== null) {
    labels.push(
      `Ground truth: ${result.groundTruth === 1 ? 'Ischemic Stroke' : 'No Ischemic Stroke'}`,
    )
  }
  if (result.diceScore !== null) labels.push(`Dice: ${result.diceScore.toFixed(3)}`)
  labels.push(MODEL_ARCHITECTURE[result.model])
  ctx.fillText(labels.join('  ·  '), GAP, 52)

  panels.forEach(([, label], index) => {
    const image = images[index]
    if (!image) return
    const x = GAP + index * (PANEL_SIZE + GAP)
    const y = HEADER_HEIGHT + LABEL_HEIGHT
    ctx.fillStyle = '#e2e8f0'
    ctx.font = '600 13px Inter, sans-serif'
    ctx.fillText(label, x, y - 8)
    ctx.drawImage(image, x, y, PANEL_SIZE, PANEL_SIZE)
  })

  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'))
  if (!blob) return

  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = result.filename
  document.body.appendChild(link)
  link.click()
  link.remove()
  URL.revokeObjectURL(url)
}
