import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { BrowserRouter, Routes, Route } from 'react-router-dom'
import { AppLayout } from './components/layout/AppLayout'
import { Dashboard } from './pages/Dashboard'
import { MriAnalysis } from './pages/MriAnalysis'
import { Predictions } from './pages/Predictions'
import { GradCam } from './pages/GradCam'
import { UploadCase } from './pages/UploadCase'
import { ModelPerformance } from './pages/ModelPerformance'
import { Dataset } from './pages/Dataset'
import { Settings } from './pages/Settings'
import { UiPreview } from './pages/UiPreview'

const queryClient = new QueryClient()

function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Routes>
          <Route element={<AppLayout />}>
            <Route index element={<Dashboard />} />
            <Route path="mri-analysis" element={<MriAnalysis />} />
            <Route path="predictions" element={<Predictions />} />
            <Route path="gradcam" element={<GradCam />} />
            <Route path="upload" element={<UploadCase />} />
            <Route path="model-performance" element={<ModelPerformance />} />
            <Route path="dataset" element={<Dataset />} />
            <Route path="settings" element={<Settings />} />
            <Route path="ui-preview" element={<UiPreview />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </QueryClientProvider>
  )
}

export default App
