import { useQuery } from '@tanstack/react-query'
import { fetchTrainingHistory, type ModelName } from '../lib/api'

export function useTrainingHistory(model: ModelName) {
  return useQuery({
    queryKey: ['metrics', model, 'history'],
    queryFn: () => fetchTrainingHistory(model),
  })
}
