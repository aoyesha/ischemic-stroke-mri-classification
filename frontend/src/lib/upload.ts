// Mirrors MAX_UPLOAD_BYTES in backend/src/stroke_classifier/data/upload.py.
export const MAX_UPLOAD_BYTES = 50 * 1024 * 1024

export function formatFileSize(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

/** Fail fast on what the backend would reject anyway (415 / 413 / 400). */
export function validateNiftiFile(file: File): string | undefined {
  const name = file.name.toLowerCase()
  if (!name.endsWith('.nii') && !name.endsWith('.nii.gz')) {
    return 'Choose a .nii or .nii.gz file.'
  }
  if (file.size === 0) return 'This file is empty.'
  if (file.size > MAX_UPLOAD_BYTES) {
    return `This file is ${formatFileSize(file.size)}; the limit is ${formatFileSize(MAX_UPLOAD_BYTES)}.`
  }
  return undefined
}

export function isSameFile(a: File, b: File): boolean {
  return a.name === b.name && a.size === b.size && a.lastModified === b.lastModified
}
