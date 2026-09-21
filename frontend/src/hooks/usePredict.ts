import { useQuery } from '@tanstack/react-query'
import { postPredict, type ModelName } from '../lib/api'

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
