import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AppLayout } from '../components/layout/AppLayout'
import { Settings } from './Settings'

vi.mock('../hooks/useDatasetSummary', () => ({
  useDatasetSummary: () => ({
    data: {
      name: 'ISLES-2022',
      n_cases: 250,
      n_train: 200,
      n_val: 25,
      n_test: 25,
      input_modality: 'DWI',
      available_modalities: ['DWI'],
      device: 'cuda',
      checkpoints: {
        baseline: { epoch: 20, val_loss: 0.2 },
        attention: { epoch: 20, val_loss: 0.18 },
      },
    },
    isLoading: false,
    isError: false,
  }),
}))

describe('Settings', () => {
  beforeEach(() => {
    window.localStorage.clear()
    delete document.documentElement.dataset.theme
  })

  it('switches between the two real classifier models and shows the backend device', async () => {
    const user = userEvent.setup()
    render(
      <MemoryRouter initialEntries={['/settings']}>
        <Routes>
          <Route element={<AppLayout />} path="/">
            <Route element={<Settings />} path="settings" />
            <Route element={<p>Dataset page</p>} path="dataset" />
          </Route>
        </Routes>
      </MemoryRouter>,
    )

    expect(screen.getByRole('heading', { name: 'Settings' })).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: 'Attention-Gated 2D CNN' })).toHaveClass(
      'bg-secondary',
    )
    expect(screen.getByText('Device: cuda')).toBeInTheDocument()

    await user.click(screen.getByRole('radio', { name: 'Baseline CNN' }))

    expect(screen.getByRole('radio', { name: 'Baseline CNN' })).toBeChecked()
    expect(window.localStorage.getItem('ischemic-ai-model')).toBe('baseline')
    expect(screen.getByRole('status')).toHaveTextContent('Successfully changed classifier to: Baseline CNN')
    const firstNotice = screen.getByRole('status')

    await user.click(screen.getByRole('radio', { name: 'Attention-Gated 2D CNN' }))
    expect(screen.getByRole('status')).toHaveTextContent('Successfully changed classifier to: Attention-Gated 2D CNN')
    expect(screen.getByRole('status')).not.toBe(firstNotice)
    await user.click(screen.getByRole('link', { name: 'Dataset' }))
    expect(screen.getByText('Dataset page')).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('Successfully changed classifier to: Attention-Gated 2D CNN')
    expect(screen.queryByText(/DICOM|PACS|API key|U-Net|GPU utilization/i)).not.toBeInTheDocument()
  })

  it('does not expose theme controls', () => {
    render(<Settings />)

    expect(screen.queryByRole('switch', { name: 'Dark theme' })).not.toBeInTheDocument()
    expect(screen.queryByText('Color theme')).not.toBeInTheDocument()
  })
})
