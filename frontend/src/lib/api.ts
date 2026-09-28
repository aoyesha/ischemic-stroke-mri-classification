export type ModelName = 'baseline' | 'attention'
export type SplitName = 'train' | 'val' | 'test'

export interface Subject {
  subject_id: string
  split: SplitName
  has_lesion: boolean
}

export interface SliceSummary {
  slice_index: number
  label: number
  lesion_pixel_count: number
}

export type PredictParams = {
  subject_id: string
  slice_index: number
  model: ModelName
}

export interface PredictResponse {
  subject_id: string
  slice_index: number
  model: ModelName
  probability: number
  ground_truth: number
  default_threshold: number
  f1_optimized_threshold: number
  predicted_label_default: number
  predicted_label_f1_optimized: number
}

export type GradCamParams = PredictParams

export interface GradCamResponse {
  subject_id: string
  slice_index: number
  model: ModelName
  probability: number
  ground_truth: number
  dice_score: number
  binarization_top_percent: number
  target_layer: string
  original_image_png: string
  heatmap_overlay_png: string
  heatmap_mask_outline_png: string
}

export interface BestSliceResponse {
  subject_id: string
  slice_index: number
  selection_criterion: 'best_gradcam_overlap' | 'highest_probability_no_lesion'
  ground_truth: number
  lesion_pixel_count: number
  dice_score: number | null
  binarization_top_percent: number
  baseline_probability: number
  attention_probability: number
  default_threshold: number
  f1_optimized_threshold: number
  predicted_label_default: number
  predicted_label_f1_optimized: number
  figure_png: string
}

export interface RocPoint {
  fpr: number
  tpr: number
}

export interface ThresholdMetrics {
  threshold: number
  accuracy: number
  precision: number
  sensitivity: number
  specificity: number
  f1_score: number
  roc_auc: number
  roc_curve?: RocPoint[]
  tn: number
  fp: number
  fn: number
  tp: number
}

export interface TestMetrics {
  model: ModelName
  n_test_slices: number
  default_threshold_metrics: ThresholdMetrics
  f1_optimized_threshold_metrics: ThresholdMetrics
}

export interface TrainingHistoryPoint {
  epoch: number
  train_loss: number
  val_loss: number
}

export interface InterpretabilityBucket {
  n: number
  mean: number
  std: number
  min: number
  max: number
}

export interface InterpretabilitySummary {
  gradcam_target_layer: string
  binarization_method: string
  threshold_selected_on: string
  threshold_selection_objective: string
  selected_top_percent: number
  validation_small_lesion_mean_dice_at_selected_threshold: number
  validation_large_lesion_mean_dice_at_selected_threshold: number
  validation_balanced_mean_dice_at_selected_threshold: number
  n_lesion_present_test_slices: number
  n_test_subjects: number
  small_lesion_max_pixels: number
  test_results: {
    overall: InterpretabilityBucket
    small_lesion_slices: InterpretabilityBucket
    large_lesion_slices: InterpretabilityBucket
  }
}

export interface PredictionRecord {
  case_id: string
  slice_index: number
  probability: number
  ground_truth: number
  predicted_label_default: number
  predicted_label_f1_optimized: number
}

export interface PaginatedPredictions {
  model: ModelName
  f1_optimized_threshold: number
  total: number
  page: number
  page_size: number
  items: PredictionRecord[]
}

export interface CheckpointMeta {
  epoch: number
  val_loss: number
}

export interface DatasetSummary {
  name: string
  n_cases: number
  n_train: number
  n_val: number
  n_test: number
  input_modality: string
  available_modalities: string[]
  device: string
  checkpoints: Record<ModelName, CheckpointMeta>
}

export class ApiError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const baseUrl = import.meta.env.VITE_API_BASE_URL || ''
  const response = await fetch(`${baseUrl}${path}`, init)

  if (!response.ok) {
    const detail = await response.text().catch(() => response.statusText)
    throw new ApiError(response.status, detail || response.statusText)
  }

  return (await response.json()) as T
}

function toQueryString(params: Record<string, string | number>): string {
  const entries = Object.entries(params).map(([key, value]) => [key, String(value)])
  return new URLSearchParams(entries).toString()
}

export function fetchSubjects(): Promise<Subject[]> {
  return request<Subject[]>('/api/subjects')
}

export function fetchSubjectSlices(subjectId: string): Promise<SliceSummary[]> {
  return request<SliceSummary[]>(`/api/subjects/${encodeURIComponent(subjectId)}/slices`)
}

export function postPredict(body: PredictParams): Promise<PredictResponse> {
  return request<PredictResponse>('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}

export function fetchGradCam(params: GradCamParams): Promise<GradCamResponse> {
  return request<GradCamResponse>(`/api/gradcam?${toQueryString(params)}`)
}

export function fetchBestSlice(subjectId: string): Promise<BestSliceResponse> {
  return request<BestSliceResponse>(`/api/subjects/${encodeURIComponent(subjectId)}/best-slice`)
}

export function fetchMetrics(model: ModelName): Promise<TestMetrics> {
  return request<TestMetrics>(`/api/metrics/${model}`)
}

export function fetchTrainingHistory(model: ModelName): Promise<TrainingHistoryPoint[]> {
  return request<TrainingHistoryPoint[]>(`/api/metrics/${model}/history`)
}

export function fetchInterpretability(): Promise<InterpretabilitySummary> {
  return request<InterpretabilitySummary>('/api/interpretability')
}

export function fetchPredictions(
  model: ModelName,
  page: number = 1,
  pageSize: number = 50,
): Promise<PaginatedPredictions> {
  return request<PaginatedPredictions>(
    `/api/predictions/${model}?${toQueryString({ page, page_size: pageSize })}`,
  )
}

export function fetchDatasetSummary(): Promise<DatasetSummary> {
  return request<DatasetSummary>('/api/dataset/summary')
}
