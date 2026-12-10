/**
 * Типы ответов FastAPI-бэкенда (app/main.py, app/schemas.py, src/model_registry.py).
 * При изменении контракта на бэкенде обновляйте этот файл в первую очередь.
 */

export type ParamName = string;

/** Значения 17 геометрических параметров в мм, ключ — имя из `ParameterMeta.name`. */
export type ParamValues = Record<ParamName, number>;

export type ParameterGroup = 'cavities' | 'main_irises' | 'cross_irises';

export interface ParameterMeta {
  name: ParamName;
  label_ru: string;
  group: ParameterGroup;
  group_label_ru: string;
  base_mm: number;
  min_mm: number;
  max_mm: number;
  step_mm: number;
}

export type VerdictStatus = 'GO' | 'DEBUG' | 'NO-GO' | 'PENDING';

export interface Verdict {
  status: VerdictStatus | string;
  reason?: string;
}

export interface InferenceBenchmark {
  batch1_ms: number;
  device: string;
}

export interface HardwareInfo {
  gpu_name?: string;
  cpu_model?: string;
  hostname?: string;
}

export interface ModelEntry {
  model_id: string;
  display_name: string;
  author: string;
  model_type: string;
  architecture: string;
  description: string;
  version: string | null;
  is_best: boolean;
  is_favorite?: boolean;
  is_evaluated: boolean;
  has_history: boolean;
  has_model_card: boolean;
  n_params?: number | null;
  train_time_sec?: number | null;
  val_r2: number | null;
  val_magnitude_mae: number | null;
  sse_median?: number | null;
  sse_p95?: number | null;
  sse_max?: number | null;
  max_sigma_max?: number | null;
  passband_edge_median_mhz?: number | null;
  tz_median_mismatch_mhz?: number | null;
  hardware?: HardwareInfo;
  verdict?: Verdict;
  inference_benchmarks?: Record<string, InferenceBenchmark>;
  fold?: string;
  seed?: number;
  created_at?: string | null;
  extra?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface ModelsResponse {
  version: string;
  best_model_id: string;
  favorite_model_id?: string | null;
  models: ModelEntry[];
}

export interface ReloadModelsResponse extends ModelsResponse {
  status: string;
  count: number;
}

export interface FavoriteModelResponse extends ModelsResponse {
  status: string;
  favorite_model_id: string | null;
}

export interface AppConfig {
  n_parameters: number;
  parameter_names: ParamName[];
  parameters: ParameterMeta[];
  max_deviation_mm: number;
  f_min_hz: number;
  f_max_hz: number;
  f0_ghz: number;
  n_frequencies: number;
  f_ghz: number[];
  allow_test_eval: boolean;
  default_model_id: string;
  favorite_model_id?: string | null;
  models_version: string;
  models: ModelEntry[];
}

export interface TransmissionZero {
  freq_ghz: number;
  depth_db: number;
  /** Индекс точки на частотной сетке (0..2000). */
  index: number;
}

export interface TransmissionZeros {
  left: TransmissionZero[];
  right: TransmissionZero[];
}

/** Фаза в градусах; `null` — разрыв на скачке ±180° (линия не соединяется). */
export type PhaseSeries = (number | null)[];

/** Ряд амплитуд — обычный массив (HTTP) или zero-copy Float32Array (бинарный WebSocket). */
export type NumericSeries = number[] | Float32Array;

export interface WarmupResponse {
  status: string;
  model_id: string;
  already_loaded: boolean;
  warmup_ms: number;
}

export interface PredictRequest {
  model_id: string | null;
  params: ParamValues;
  check_bounds?: boolean;
  compact?: boolean;
}

export interface PredictResponse {
  f_ghz: number[];
  s11_db: NumericSeries;
  s21_db: NumericSeries;
  s22_db: NumericSeries;
  s11_phase_deg: PhaseSeries;
  s21_phase_deg: PhaseSeries;
  s22_phase_deg: PhaseSeries;
  inference_ms: number;
  max_sigma_max: number;
  is_passive: boolean;
  s21_f0_db: number;
  f0_ghz: number;
  transmission_zeros: TransmissionZeros;
  model_id: string;
  model_display_name: string;
  model_arch: string;
  cached?: boolean;
}

export interface HistoryRow {
  epoch: number;
  val_r2?: number;
  val_loss?: number;
  train_loss?: number;
}

export interface SvdRank {
  r_c: number;
  r2: number;
  magnitude_mae: number;
  mae_s21_passband: number;
  mae_s21_stopband: number;
  explained_energy: number;
}

export interface SvdAudit {
  selected_r_c: number;
  ranks: SvdRank[];
}

export interface PhysicsChecks {
  nan_inf_count?: number;
  max_sigma_max_pred?: number;
}

export interface TrainingSummary {
  best_model_id: string;
  favorite_model_id?: string | null;
  selected_model_id: string;
  selected_model: ModelEntry;
  model_card_md: string | null;
  models_version: string;
  models: ModelEntry[];
  svd_audit: SvdAudit | null;
  histories: Record<string, HistoryRow[]>;
  error_histograms?: Record<string, { sse: Histogram; mae_mag: Histogram }>;
  physics_checks: PhysicsChecks;
  verdict: Verdict;
}

export type EvalSplit = 'val' | 'internal_test';
export type EvalCategory = 'all' | 'best' | 'worst' | 'high_target_db_diff' | 'tz_mismatch';
export type EvalSampleSortBy =
  | 'sample_id'
  | 'filename'
  | 'sse'
  | 'mae_mag'
  | 'target_freq_db_diff'
  | 'passband_max_db_diff'
  | 'tz_mismatch_mhz'
  | 'tz_count_diff';
export type SortDir = 'asc' | 'desc';

export interface Histogram {
  counts: number[];
  edges: number[];
}

export interface EvalSampleItem {
  sample_id: number;
  dataset_idx: number;
  filename: string;
  full_path: string;
  sse: number;
  mae_mag: number;
  target_freq_db_diff: number;
  passband_max_db_diff: number;
  tz_count_diff: number;
  tz_mismatch_mhz: number | null;
  tz_depth_diff_db: number | null;
}

export interface EvalSamplesQuery {
  modelId: string | null;
  split: EvalSplit;
  category: EvalCategory;
  limit: number;
  offset?: number;
  q: string;
  sortBy?: EvalSampleSortBy;
  sortDir?: SortDir;
  sseMin?: number | null;
  sseMax?: number | null;
  maeMin?: number | null;
  maeMax?: number | null;
  targetDbMin?: number | null;
  targetDbMax?: number | null;
  tzMismatchMin?: number | null;
  tzMismatchMax?: number | null;
  tzCountDiffOnly?: boolean;
}

export interface EvalSamplesResponse {
  model_id: string;
  split: EvalSplit;
  category: EvalCategory;
  total_in_split: number;
  total_filtered?: number;
  offset?: number;
  limit?: number;
  returned: number;
  has_more?: boolean;
  items: EvalSampleItem[];
  histograms: { sse: Histogram; mae_mag: Histogram };
}

export interface SParamCurves {
  s11_db: number[];
  s21_db: number[];
  s22_db: number[];
  s11_phase_deg: PhaseSeries;
  s21_phase_deg: PhaseSeries;
  s22_phase_deg: PhaseSeries;
  transmission_zeros: TransmissionZeros;
}

export interface EvalSampleDetail {
  model_id: string;
  split: EvalSplit;
  sample_id: number;
  dataset_idx: number;
  filename: string;
  metrics: {
    sse: number;
    mae_mag: number;
    target_freq_db_diff: number;
    passband_max_db_diff: number;
    tz_count_diff: number;
    tz_mismatch_mhz: number | null;
    tz_depth_diff_db: number | null;
  };
  params: ParamValues;
  geometry_mm: number[];
  f_ghz: number[];
  f0_ghz: number;
  true: SParamCurves;
  pred: SParamCurves;
  complex_error: { s11: number[]; s21: number[]; s22: number[]; rms: number[] };
}
