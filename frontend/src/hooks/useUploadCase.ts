import { useMutation } from '@tanstack/react-query'
import { uploadCase } from '../lib/api'

/** A mutation, not a query: each call stores a new case on the server. */
export function useUploadCase() {
  return useMutation({
    mutationFn: ({ dwi, mask }: { dwi: File; mask?: File }) => uploadCase(dwi, mask),
  })
}
