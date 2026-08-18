import { useQuery } from '@tanstack/react-query'
import { fetchMetrics, type ModelName } from '../lib/api'

export function useMetrics(model: ModelName) {
  return useQuery({
    queryKey: ['metrics', model],
    queryFn: () => fetchMetrics(model),
  })
}
