import { useMutation, useQueryClient } from '@tanstack/react-query'
import { deleteUpload } from '../lib/api'

export function useDeleteUpload() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (uploadId: string) => deleteUpload(uploadId),
    // Drop cached predictions/heatmaps even if the server copy had already expired (404).
    onSettled: (_data, _error, uploadId) =>
      queryClient.removeQueries({ queryKey: ['upload', uploadId] }),
  })
}
