import { useQuery } from '@tanstack/react-query'
import { fetchUploadGradCam, retryUnlessClientError, type ModelName } from '../lib/api'

export function useUploadGradCam(
  uploadId: string | undefined,
  sliceIndex: number | undefined,
  model: ModelName | undefined,
) {
  return useQuery({
    queryKey: ['upload', uploadId, 'gradcam', sliceIndex, model],
    queryFn: () =>
      fetchUploadGradCam({
        upload_id: uploadId as string,
        slice_index: sliceIndex as number,
        model: model as ModelName,
      }),
    enabled: uploadId !== undefined && sliceIndex !== undefined && model !== undefined,
    staleTime: 5 * 60 * 1000,
    gcTime: 15 * 60 * 1000,
    retry: retryUnlessClientError,
  })
}
