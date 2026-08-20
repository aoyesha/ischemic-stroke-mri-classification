import { render, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { MriAnalysis } from './MriAnalysis'

vi.mock('../hooks/useSubjects', () => ({
  useSubjects: () => ({
    data: [
      { subject_id: 'sub-strokecase0001', split: 'test', has_lesion: true },
      { subject_id: 'sub-strokecase0002', split: 'test', has_lesion: false },
    ],
    isLoading: false,
    isError: false,
    error: null,
  }),
}))

vi.mock('../hooks/useSubjectSlices', () => ({
  useSubjectSlices: () => ({ data: [], isLoading: false, isError: false, error: null }),
}))

vi.mock('../hooks/usePredict', () => ({
  usePredict: () => ({ data: undefined, isLoading: false, isFetching: false, isError: false, error: null }),
}))

vi.mock('../hooks/useGradCam', () => ({
  useGradCam: () => ({ data: undefined, isLoading: false, isFetching: false, isError: false, error: null }),
}))

vi.mock('../hooks/useDatasetSummary', () => ({
  useDatasetSummary: () => ({ data: undefined, isLoading: false, isError: false, error: null }),
}))

describe('MriAnalysis', () => {
  beforeEach(() => {
    window.localStorage.clear()
  })

  it('offers searchable real subject IDs and keeps DWI fixed', () => {
    render(<MriAnalysis />)

    expect(screen.getByRole('heading', { name: 'Case Selection' })).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Select case' })).toBeInTheDocument()
    expect(screen.getByText('DWI (fixed)')).toBeInTheDocument()
    expect(document.querySelector('option[value="sub-strokecase0001"]')).toBeInTheDocument()
  })

  it('uses the model selected in Settings', () => {
    window.localStorage.setItem('ischemic-ai-model', 'baseline')

    render(<MriAnalysis />)

    expect(screen.getByRole('combobox', { name: 'Model' })).toHaveValue('baseline')
  })
})
