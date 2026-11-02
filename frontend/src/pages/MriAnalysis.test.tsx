import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { MriAnalysis } from './MriAnalysis'

const gradCamState = vi.hoisted(() => ({
  data: undefined as { original_image_png: string } | undefined,
  isLoading: false,
  isFetching: false,
  isError: false,
  error: null,
}))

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
  useSubjectSlices: () => ({
    data: [
      { slice_index: 5, label: 0, lesion_pixel_count: 0 },
      { slice_index: 6, label: 1, lesion_pixel_count: 28 },
      { slice_index: 7, label: 1, lesion_pixel_count: 42 },
    ],
    isLoading: false,
    isError: false,
    error: null,
  }),
}))

vi.mock('../hooks/usePredict', () => ({
  usePredict: () => ({ data: undefined, isLoading: false, isFetching: false, isError: false, error: null }),
}))

vi.mock('../hooks/useGradCam', () => ({
  useGradCam: () => gradCamState,
}))

vi.mock('../hooks/useDatasetSummary', () => ({
  useDatasetSummary: () => ({ data: undefined, isLoading: false, isError: false, error: null }),
}))

describe('MriAnalysis', () => {
  beforeEach(() => {
    window.localStorage.clear()
    gradCamState.data = undefined
    gradCamState.isFetching = false
  })

  it('offers a scrollable case list and keeps DWI fixed', async () => {
    const user = userEvent.setup()
    render(<MriAnalysis />)

    expect(screen.getByRole('heading', { name: 'Case Selection' })).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Select case' })).toBeInTheDocument()
    expect(screen.getByText('DWI (fixed)')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Show case list' }))
    expect(screen.getByRole('combobox', { name: 'Select case' })).toHaveValue('sub-strokecase0001')
    expect(screen.getByRole('listbox', { name: 'Available cases' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Dismiss case list' })).toBeInTheDocument()
    expect(within(screen.getByRole('listbox', { name: 'Available cases' })).getAllByRole('option')).toHaveLength(2)
    expect(screen.getByRole('option', { name: /sub-strokecase0001/ })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Dismiss case list' }))
    expect(screen.queryByRole('listbox', { name: 'Available cases' })).not.toBeInTheDocument()
  })

  it('clears and filters the search without changing the current case until selection', async () => {
    const user = userEvent.setup()
    render(<MriAnalysis />)

    const search = screen.getByRole('combobox', { name: 'Select case' })
    expect(search).toHaveValue('sub-strokecase0001')
    await user.click(screen.getByRole('button', { name: 'Clear search' }))
    expect(search).toHaveValue('')
    expect(screen.getByText('Viewing sub-strokecase0001')).toBeInTheDocument()
    expect(within(screen.getByRole('listbox', { name: 'Available cases' })).getAllByRole('option')).toHaveLength(2)

    await user.type(search, '0002')
    expect(within(screen.getByRole('listbox', { name: 'Available cases' })).getAllByRole('option')).toHaveLength(1)
    await user.click(screen.getByRole('option', { name: /sub-strokecase0002/ }))
    expect(search).toHaveValue('sub-strokecase0002')
    expect(screen.getByText('Viewing sub-strokecase0002')).toBeInTheDocument()
    expect(screen.queryByRole('listbox')).not.toBeInTheDocument()
  })

  it('uses the model selected in Settings and blurs the page while its menu is open', async () => {
    window.localStorage.setItem('ischemic-ai-model', 'baseline')

    render(<MriAnalysis />)

    expect(screen.getByRole('combobox', { name: 'Model' })).toHaveTextContent('Baseline CNN')
    await userEvent.click(screen.getByRole('combobox', { name: 'Model' }))
    expect(screen.getByRole('button', { name: 'Dismiss dropdown' })).toBeInTheDocument()
  })

  it('moves through slices with the arrows and slider', async () => {
    const user = userEvent.setup()
    render(<MriAnalysis />)

    const slider = screen.getByRole('slider', { name: 'Slice selector' })
    expect(slider).toHaveValue('1')
    expect(screen.getByText('Slice 2 of 3')).toBeInTheDocument()

    await user.click(screen.getAllByRole('button', { name: 'Next slice' })[0]!)
    expect(slider).toHaveValue('2')
    expect(screen.getByText('Slice 3 of 3')).toBeInTheDocument()

    fireEvent.change(slider, { target: { value: '0' } })
    expect(slider).toHaveValue('0')
    expect(screen.getByText('Slice 1 of 3')).toBeInTheDocument()
  })

  it('keeps the previous image visible while the next slice loads', async () => {
    gradCamState.data = { original_image_png: 'AAAA' }
    const user = userEvent.setup()
    const { rerender } = render(<MriAnalysis />)

    await waitFor(() => expect(screen.getByRole('img', { name: /slice 6/ })).toBeInTheDocument())

    gradCamState.data = undefined
    gradCamState.isFetching = true
    await user.click(screen.getAllByRole('button', { name: 'Next slice' })[0]!)
    expect(screen.getByRole('img', { name: /slice 6/ })).toBeInTheDocument()
    expect(screen.getByText('Loading slice…')).toBeInTheDocument()

    gradCamState.data = { original_image_png: 'BBBB' }
    gradCamState.isFetching = false
    rerender(<MriAnalysis />)
    await waitFor(() => expect(screen.getByRole('img', { name: /slice 7/ })).toBeInTheDocument())
  })
})
