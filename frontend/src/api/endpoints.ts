import { buildQuery, requestJson } from './client';
import type {
  AppConfig,
  EvalSampleDetail,
  EvalSamplesQuery,
  EvalSamplesResponse,
  EvalSplit,
  FavoriteModelResponse,
  ModelsResponse,
  ParamValues,
  PredictRequest,
  PredictResponse,
  ReloadModelsResponse,
  TrainingSummary,
  WarmupResponse,
} from './types';

export interface PredictSweepRequestBody {
  model_id?: string | null;
  compare_model_id?: string | null;
  params: ParamValues;
  param_name: string;
  step_mm?: number;
  radius_steps?: number | null;
  check_bounds?: boolean;
}

/** Все HTTP-вызовы бэкенда. Компоненты не вызывают fetch напрямую — только через `api` и хуки из `queries.ts`. */
export const api = {
  getConfig: (signal?: AbortSignal) => requestJson<AppConfig>('/api/config', { signal }),

  listModels: (signal?: AbortSignal) => requestJson<ModelsResponse>('/api/models', { signal }),

  reloadModels: () => requestJson<ReloadModelsResponse>('/api/models/reload', { method: 'POST' }),

  setFavoriteModel: (modelId: string | null) =>
    requestJson<FavoriteModelResponse>('/api/models/favorite', {
      method: 'PUT',
      body: { model_id: modelId },
    }),

  warmupModel: (modelId: string, signal?: AbortSignal) =>
    requestJson<WarmupResponse>(`/api/models/${encodeURIComponent(modelId)}/warmup`, { method: 'POST', signal }),

  predict: (body: PredictRequest, signal?: AbortSignal) =>
    requestJson<PredictResponse>('/api/predict', { method: 'POST', body, signal }),

  prefetchSweep: (body: PredictSweepRequestBody, signal?: AbortSignal) =>
    requestJson<{ status: string; param_name: string; total_points: number }>('/api/predict/sweep', {
      method: 'POST',
      body,
      signal,
    }),

  getTrainingSummary: (modelId: string | null, signal?: AbortSignal) =>
    requestJson<TrainingSummary>(`/api/training-summary${buildQuery({ model_id: modelId })}`, { signal }),

  getEvalSamples: (q: EvalSamplesQuery, signal?: AbortSignal) =>
    requestJson<EvalSamplesResponse>(
      `/api/eval/samples${buildQuery({
        model_id: q.modelId,
        split: q.split,
        category: q.category,
        limit: q.limit,
        offset: q.offset,
        q: q.q,
        sort_by: q.sortBy,
        sort_dir: q.sortDir,
        sse_min: q.sseMin,
        sse_max: q.sseMax,
        mae_min: q.maeMin,
        mae_max: q.maeMax,
        target_db_min: q.targetDbMin,
        target_db_max: q.targetDbMax,
        tz_mismatch_min: q.tzMismatchMin,
        tz_mismatch_max: q.tzMismatchMax,
        tz_count_diff_only: q.tzCountDiffOnly ? 'true' : undefined,
      })}`,
      { signal },
    ),

  getEvalSample: (sampleId: number, modelId: string | null, split: EvalSplit, signal?: AbortSignal) =>
    requestJson<EvalSampleDetail>(
      `/api/eval/sample/${sampleId}${buildQuery({ model_id: modelId, split, compact: 1 })}`,
      { signal },
    ),
};
