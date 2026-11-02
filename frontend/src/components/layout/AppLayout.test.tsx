import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, describe, expect, it } from 'vitest'
import { AppLayout } from './AppLayout'

afterEach(() => {
  window.localStorage.removeItem('ischemicai-theme')
  delete document.documentElement.dataset.theme
})

describe('AppLayout theme', () => {
  it('switches to dark mode and remembers the selection', async () => {
    window.localStorage.setItem('ischemicai-theme', 'light')
    const user = userEvent.setup()

    render(
      <MemoryRouter initialEntries={['/']}>
        <Routes>
          <Route element={<AppLayout />} path="/">
            <Route index element={<p>Dashboard content</p>} />
          </Route>
        </Routes>
      </MemoryRouter>,
    )

    expect(document.documentElement.dataset.theme).toBe('light')
    expect(screen.queryByText('Research workspace')).not.toBeInTheDocument()
    await user.click(within(screen.getByRole('complementary')).getByRole('button', { name: 'Switch to dark mode' }))
    expect(document.documentElement.dataset.theme).toBe('dark')
    expect(window.localStorage.getItem('ischemicai-theme')).toBe('dark')
    expect(screen.getByRole('button', { name: 'Switch to light mode' })).toHaveAttribute('aria-pressed', 'true')
  })
})
