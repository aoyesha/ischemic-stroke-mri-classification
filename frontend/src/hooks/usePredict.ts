import { useQuery } from '@tanstack/react-query'
import { postPredict, type ModelName } from '../lib/api'

/**
 * `/api/predict` is a POST endpoint, but the MRI Analysis page (Issue 7)
 * needs it to behave like reactive derived data -- re-run automatically
 * whenever the selected subject/slice/model changes, with a loading state
 * while inference is in flight -- so this wraps it in useQuery (keyed by
 * those three params) rather than useMutation.
 */
export function usePredict(
  subjectId: string | undefined,
  sliceIndex: number | undefined,
  model: ModelName | undefined,
) {
  return useQuery({
    queryKey: ['predict', subjectId, sliceIndex, model],
    queryFn: () => postPredict({ subject_id: subjectId as string, slice_index: sliceIndex as number, model: model as ModelName }),
    enabled: subjectId !== undefined && sliceIndex !== undefined && model !== undefined,
  })
}
