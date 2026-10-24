import type { ModelName } from './api'

export const MODEL_ARCHITECTURE: Record<ModelName, string> = {
  attention: 'Attention-Gated 2D CNN',
  baseline: 'Baseline 2D CNN',
}

export function splitTargetLayer(value: string): [path: string, detail?: string] {
  const match = /^(.+?)\s*\(([^)]+)\)$/.exec(value)
  return match ? [match[1] ?? value, match[2]] : [value, undefined]
}
