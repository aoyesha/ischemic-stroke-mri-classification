import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  ApiError,
  bestEffortDeleteUpload,
  deleteUpload,
  fetchSubjects,
  fetchUploadGradCam,
  retryUnlessClientError,
  uploadCase,
} from './api'

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function niftiFile(name: string): File {
  return new File([new Uint8Array([0x1f, 0x8b])], name)
}

describe('API client', () => {
  beforeEach(() => {
    vi.stubEnv('VITE_API_BASE_URL', '')
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.unstubAllEnvs()
  })

  it('uses the Vite relative API path by default', async () => {
    vi.stubEnv('VITE_API_BASE_URL', '')

    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify([]), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    await fetchSubjects()

    expect(fetchMock).toHaveBeenCalledWith('/api/subjects', undefined)
  })

  it('uploads the DWI and mask as multipart form fields without a Content-Type header', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ upload_id: 'abc' }))
    vi.stubGlobal('fetch', fetchMock)
    const dwi = niftiFile('case_dwi.nii.gz')
    const mask = niftiFile('case_msk.nii.gz')

    await uploadCase(dwi, mask)

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('/api/upload/case')
    expect(init.method).toBe('POST')
    expect(init.headers).toBeUndefined()
    const body = init.body as FormData
    expect(body.get('dwi')).toBeInstanceOf(File)
    expect((body.get('dwi') as File).name).toBe('case_dwi.nii.gz')
    expect((body.get('mask') as File).name).toBe('case_msk.nii.gz')
  })

  it('leaves out the mask field when no mask is given', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ upload_id: 'abc' }))
    vi.stubGlobal('fetch', fetchMock)

    await uploadCase(niftiFile('case_dwi.nii.gz'))

    const body = (fetchMock.mock.calls[0] as [string, RequestInit])[1].body as FormData
    expect(body.has('dwi')).toBe(true)
    expect(body.has('mask')).toBe(false)
  })

  it('requests an uploaded slice by upload id, slice index and model', async () => {
    const fetchMock = vi.fn().mockImplementation(() => Promise.resolve(jsonResponse({})))
    vi.stubGlobal('fetch', fetchMock)

    await fetchUploadGradCam({ upload_id: 'abc', slice_index: 42, model: 'attention' })
    await deleteUpload('abc')

    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      '/api/upload/abc/gradcam?slice_index=42&model=attention',
      undefined,
    )
    expect(fetchMock).toHaveBeenNthCalledWith(2, '/api/upload/abc', { method: 'DELETE' })
  })

  it('uses the FastAPI detail text as the error message', async () => {
    const detail = 'The mask must be a binary lesion mask containing only 0 and 1.'
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse({ detail }, 422)))

    const error = await uploadCase(niftiFile('case_dwi.nii.gz')).catch((e: unknown) => e)

    expect(error).toBeInstanceOf(ApiError)
    expect((error as ApiError).status).toBe(422)
    expect((error as ApiError).message).toBe(detail)
  })

  it('attempts an unload-safe DELETE and ignores a transport failure', async () => {
    vi.stubEnv('VITE_API_BASE_URL', 'http://localhost:8000')
    const fetchMock = vi.fn().mockRejectedValue(new TypeError('Network closed'))
    vi.stubGlobal('fetch', fetchMock)

    expect(() => bestEffortDeleteUpload('case/one')).not.toThrow()
    expect(fetchMock).toHaveBeenCalledWith('http://localhost:8000/api/upload/case%2Fone', {
      method: 'DELETE',
      keepalive: true,
    })
    await Promise.resolve()
  })

  it('falls back to the raw body when the error is not FastAPI JSON', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('Bad Gateway', { status: 502 })))

    await expect(deleteUpload('abc')).rejects.toThrow('Bad Gateway')
  })

  it('does not retry client errors but retries server errors', () => {
    expect(retryUnlessClientError(0, new ApiError(404, 'Upload not found'))).toBe(false)
    expect(retryUnlessClientError(0, new ApiError(422, 'Bad volume'))).toBe(false)
    expect(retryUnlessClientError(0, new ApiError(500, 'Server error'))).toBe(true)
    expect(retryUnlessClientError(0, new TypeError('Failed to fetch'))).toBe(true)
    expect(retryUnlessClientError(3, new ApiError(500, 'Server error'))).toBe(false)
  })
})
