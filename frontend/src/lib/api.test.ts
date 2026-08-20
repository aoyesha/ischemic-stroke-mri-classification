import { afterEach, describe, expect, it, vi } from 'vitest'

import { fetchSubjects } from './api'

describe('API client', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('uses the Vite relative API path by default', async () => {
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
})
