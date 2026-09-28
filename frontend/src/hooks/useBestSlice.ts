import { useQuery } from '@tanstack/react-query'
import { fetchBestSlice } from '../lib/api'

/** Lazily loaded (enabled: false) since finding the best slice runs the case's
 * every slice through the model -- the caller triggers it via refetch(), e.g.
 * from a "Best Slice" button, rather than on every case/model change. */
export function useBestSlice(subjectId: string | undefined) {
  return useQuery({
    queryKey: ['best-slice', subjectId],
    queryFn: () => fetchBestSlice(subjectId as string),
    enabled: false,
    retry: false,
  })
}
