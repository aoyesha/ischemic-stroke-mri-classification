import type { RocPoint } from './api'

export type AlignedRocPoint = {
  fpr: number
  baseline?: number
  attention?: number
}

export function alignRocCurves(
  baseline?: RocPoint[],
  attention?: RocPoint[],
): AlignedRocPoint[] {
  const fprs = [...new Set([...(baseline ?? []), ...(attention ?? [])].map((point) => point.fpr))].sort((a, b) => a - b)

  function tprAt(points: RocPoint[] | undefined, fpr: number, edge: 'first' | 'last') {
    if (!points?.length) return undefined

    for (let index = 0; index < points.length; index += 1) {
      const point = points[index]!
      if (point.fpr < fpr) continue

      if (point.fpr === fpr) {
        if (edge === 'first') return point.tpr
        while (index + 1 < points.length && points[index + 1]!.fpr === fpr) index += 1
        return points[index]!.tpr
      }

      if (index === 0) return undefined
      const previous = points[index - 1]!
      const fraction = (fpr - previous.fpr) / (point.fpr - previous.fpr)
      return previous.tpr + fraction * (point.tpr - previous.tpr)
    }

    return undefined
  }

  return fprs.flatMap((fpr) => {
    const first: AlignedRocPoint = {
      fpr,
      ...(baseline?.length && { baseline: tprAt(baseline, fpr, 'first') }),
      ...(attention?.length && { attention: tprAt(attention, fpr, 'first') }),
    }
    const last: AlignedRocPoint = {
      fpr,
      ...(baseline?.length && { baseline: tprAt(baseline, fpr, 'last') }),
      ...(attention?.length && { attention: tprAt(attention, fpr, 'last') }),
    }

    return first.baseline !== last.baseline || first.attention !== last.attention
      ? [first, last]
      : [last]
  })
}
