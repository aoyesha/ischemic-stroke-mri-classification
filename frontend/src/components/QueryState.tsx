import type { ReactNode } from 'react'
import { ApiError } from '../lib/api'

interface QueryStateProps<T> {
  isLoading: boolean
  isError: boolean
  error: unknown
  data: T | undefined
  children: (data: T) => ReactNode
  loadingFallback?: ReactNode
}

/**
 * Centralizes the loading/error rendering every data-driven page needs, so
 * individual pages only handle their success case: `<QueryState {...query}>{(data) => ...}</QueryState>`.
 */
export function QueryState<T>({
  isLoading,
  isError,
  error,
  data,
  children,
  loadingFallback,
}: QueryStateProps<T>) {
  if (isLoading) {
    return <>{loadingFallback ?? <p role="status">Loading...</p>}</>
  }

  if (isError) {
    const message = error instanceof ApiError || error instanceof Error ? error.message : 'Something went wrong.'
    return (
      <p role="alert" className="text-red-600">
        {message}
      </p>
    )
  }

  if (data === undefined) {
    return null
  }

  return <>{children(data)}</>
}
