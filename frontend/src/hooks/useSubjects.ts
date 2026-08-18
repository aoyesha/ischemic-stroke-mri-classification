import { useQuery } from '@tanstack/react-query'
import { fetchSubjects } from '../lib/api'

export function useSubjects() {
  return useQuery({
    queryKey: ['subjects'],
    queryFn: fetchSubjects,
  })
}
