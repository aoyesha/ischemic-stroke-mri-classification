import { describe, expect, it } from 'vitest'
import { alignRocCurves } from './roc'

describe('alignRocCurves', () => {
  it('places both model values at the same false-positive rate', () => {
    const baseline = [
      { fpr: 0, tpr: 0 },
      { fpr: 0.25, tpr: 0.5 },
      { fpr: 1, tpr: 1 },
    ]
    const attention = [
      { fpr: 0, tpr: 0 },
      { fpr: 0.5, tpr: 0.8 },
      { fpr: 1, tpr: 1 },
    ]

    expect(alignRocCurves(baseline, attention)).toEqual([
      { fpr: 0, baseline: 0, attention: 0 },
      { fpr: 0.25, baseline: 0.5, attention: 0.4 },
      { fpr: 0.5, baseline: 2 / 3, attention: 0.8 },
      { fpr: 1, baseline: 1, attention: 1 },
    ])
  })

  it('preserves vertical ROC steps at repeated false-positive rates', () => {
    const baseline = [
      { fpr: 0, tpr: 0 },
      { fpr: 0.25, tpr: 0.5 },
      { fpr: 0.25, tpr: 0.7 },
      { fpr: 1, tpr: 1 },
    ]
    const attention = [
      { fpr: 0, tpr: 0 },
      { fpr: 0.5, tpr: 0.8 },
      { fpr: 1, tpr: 1 },
    ]

    const aligned = alignRocCurves(baseline, attention)
    expect(aligned.map((point) => point.fpr)).toEqual([0, 0.25, 0.25, 0.5, 1])
    expect(aligned[1]?.baseline).toBeCloseTo(0.5)
    expect(aligned[2]?.baseline).toBeCloseTo(0.7)
    expect(aligned[1]?.attention).toBeCloseTo(0.4)
    expect(aligned[2]?.attention).toBeCloseTo(0.4)
    expect(aligned[3]?.baseline).toBeCloseTo(0.8)
  })
})
