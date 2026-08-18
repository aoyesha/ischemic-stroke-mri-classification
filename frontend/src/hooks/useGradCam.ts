import { useQuery } from '@tanstack/react-query'
import { fetchGradCam, type ModelName } from '../lib/api'

export function useGradCam(
  subjectId: string | undefined,
  sliceIndex: number | undefined,
  model: ModelName | undefined,
) {
  return useQuery({
    queryKey: ['gradcam', subjectId, sliceIndex, model],
    queryFn: () => fetchGradCam({ subject_id: subjectId as string, slice_index: sliceIndex as number, model: model as ModelName }),
    enabled: subjectId !== undefined && sliceIndex !== undefined && model !== undefined,
  })
}
