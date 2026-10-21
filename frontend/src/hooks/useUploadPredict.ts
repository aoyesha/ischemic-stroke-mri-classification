import { useQuery } from '@tanstack/react-query'
import { fetchUploadPredict, retryUnlessClientError, type ModelName } from '../lib/api'

export function useUploadPredict(
  uploadId: string | undefined,
  sliceIndex: number | undefined,
  model: ModelName | undefined,
) {
  return useQuery({
    queryKey: ['upload', uploadId, 'predict', sliceIndex, model],
    queryFn: () =>
      fetchUploadPredict({
        upload_id: uploadId as string,
        slice_index: sliceIndex as number,
        model: model as ModelName,
      }),
    enabled: uploadId !== undefined && sliceIndex !== undefined && model !== undefined,
    retry: retryUnlessClientError,
  })
}
