import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'
import { Dashboard } from './Dashboard'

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
        attention: { epoch: 30, val_loss: 0.18 },
      },
    },
    isLoading: false,
    isError: false,
    error: null,
  }),
}))

vi.mock('../hooks/useMetrics', () => ({
  useMetrics: () => ({
    data: {
      model: 'attention',
      n_test_slices: 1464,
      default_threshold_metrics: {
        threshold: 0.5,
        accuracy: 0.8299180327868853,
        precision: 0.6744186046511628,
        sensitivity: 0.8490990990990991,
        specificity: 0.8215686274509804,
        f1_score: 0.7517447657028913,
        roc_auc: 0.9092121533298004,
        tn: 838,
        fp: 182,
        fn: 67,
        tp: 377,
      },
      f1_optimized_threshold_metrics: {
        threshold: 0.65,
        accuracy: 0.8,
        precision: 0.7,
        sensitivity: 0.8,
        specificity: 0.8,
        f1_score: 0.75,
        roc_auc: 0.9092121533298004,
        tn: 838,
        fp: 182,
        fn: 67,
        tp: 377,
      },
    },
    isLoading: false,
    isError: false,
    error: null,
  }),
}))

function record(
  caseId: string,
  sliceIndex: number,
  groundTruth: 0 | 1,
  probability: number,
) {
  return {
    case_id: caseId,
    slice_index: sliceIndex,
    probability,
    ground_truth: groundTruth,
    predicted_label_default: groundTruth,
    predicted_label_f1_optimized: groundTruth,
  }
}

// Mirrors the real API's ordering (long runs of the same ground truth) so
// the test actually exercises the dashboard's present/absent mixing, not
// just a pool that's already balanced.
const PREDICTION_POOL = [
  record('sub-strokecase0002', 4, 0, 0.073),
  record('sub-strokecase0002', 5, 0, 0.319),
  record('sub-strokecase0010', 20, 1, 0.94),
  record('sub-strokecase0002', 6, 0, 0.254),
  record('sub-strokecase0011', 21, 1, 0.91),
  record('sub-strokecase0002', 7, 0, 0.171),
  record('sub-strokecase0012', 22, 1, 0.88),
]

vi.mock('../hooks/usePredictions', () => ({
  usePredictions: () => ({
    data: {
      model: 'attention',
      f1_optimized_threshold: 0.65,
      total: 1464,
      page: 1,
      page_size: 50,
      items: PREDICTION_POOL,
    },
    isLoading: false,
    isError: false,
    error: null,
  }),
}))

describe('Dashboard', () => {
  it('shows real dataset/metrics numbers and a sample of real predictions', () => {
    render(
      <MemoryRouter>
        <Dashboard />
      </MemoryRouter>,
    )

    expect(
      screen.getByRole('heading', { name: 'Ischemic Stroke Lesion Classification' }),
    ).toBeInTheDocument()

    // Stat cards: real dataset/metrics numbers, not the mockup's fabricated 94.2%/0.978
    expect(screen.getByText('250')).toBeInTheDocument()
    expect(screen.getByText('1,464')).toBeInTheDocument()
    expect(screen.getByText('444')).toBeInTheDocument() // lesion-positive: tp + fn
    expect(screen.getByText('1,020')).toBeInTheDocument() // lesion-negative: tn + fp
    expect(screen.getByText('83.0%')).toBeInTheDocument()
    expect(screen.getByText('0.909')).toBeInTheDocument()

    // Sample predictions table, not a "Recent Analysis Batch" that implies a persisted log
    expect(screen.getByText('Sample Test-Set Predictions')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'View All →' })).toHaveAttribute(
      'href',
      '/predictions',
    )

    // Slice labels match the format used on the Predictions page
    expect(screen.getByText('S-004')).toBeInTheDocument()

    // Real API rows arrive as long same-label runs; the dashboard should mix
    // in present examples instead of showing an all-absent sample
    expect(screen.getByText('sub-strokecase0010')).toBeInTheDocument()
    expect(screen.getByText('sub-strokecase0011')).toBeInTheDocument()

    // Only a handful of rows are shown, not the whole fetched pool
    expect(screen.queryByText('sub-strokecase0012')).not.toBeInTheDocument()
    expect(screen.queryByText('S-007')).not.toBeInTheDocument()

    // Pipeline strip, kept close to the mockup
    expect(screen.getByText('Inference Pipeline Architecture')).toBeInTheDocument()
    expect(screen.getByText('AG-2D CNN')).toBeInTheDocument()
    expect(screen.getByText('Grad-CAM')).toBeInTheDocument()
  })
})
