import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { fetchPredictions, type ModelName } from '../lib/api'

export function usePredictions(model: ModelName, page: number = 1, pageSize: number = 50) {
  return useQuery({
    queryKey: ['predictions', model, page, pageSize],
    queryFn: () => fetchPredictions(model, page, pageSize),
    // Keeps the current page's rows on screen while the next page loads,
    // instead of flashing back to a loading state on every page click.
    placeholderData: keepPreviousData,
  })
}
