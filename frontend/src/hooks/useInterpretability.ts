import { useQuery } from '@tanstack/react-query'
import { fetchInterpretability } from '../lib/api'

export function useInterpretability() {
  return useQuery({
    queryKey: ['interpretability'],
    queryFn: fetchInterpretability,
  })
}
