import { useQuery } from '@tanstack/react-query'
import { fetchSubjectSlices } from '../lib/api'

export function useSubjectSlices(subjectId: string | undefined) {
  return useQuery({
    queryKey: ['subjects', subjectId, 'slices'],
    queryFn: () => fetchSubjectSlices(subjectId as string),
    enabled: subjectId !== undefined,
  })
}
