import { useQuery } from '@tanstack/react-query'
import { fetchPredictions, type ModelName, type PredictionRecord } from '../lib/api'

const PAGE_SIZE = 500

async function fetchAllPredictions(model: ModelName) {
  const firstPage = await fetchPredictions(model, 1, PAGE_SIZE)
  const pageCount = Math.ceil(firstPage.total / PAGE_SIZE)

  const items: PredictionRecord[] =
    pageCount <= 1
      ? firstPage.items
      : [
          ...firstPage.items,
          ...(
            await Promise.all(
              Array.from({ length: pageCount - 1 }, (_, index) =>
                fetchPredictions(model, index + 2, PAGE_SIZE),
              ),
            )
          ).flatMap((page) => page.items),
        ]

  return {
    items,
    total: firstPage.total,
    f1OptimizedThreshold: firstPage.f1_optimized_threshold,
  }
}

/** Fetches every page of `/api/predictions/{model}` up front so the page
 * can filter, bucket, and paginate client-side without further requests. */
export function useAllPredictions(model: ModelName) {
  return useQuery({
    queryKey: ['predictions', model, 'all'],
    queryFn: () => fetchAllPredictions(model),
  })
}
