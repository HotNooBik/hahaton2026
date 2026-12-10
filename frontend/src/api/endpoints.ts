import { buildQuery, requestBlob, requestJson } from './client';
import type {
  AppConfig,
  CreateFilterRequest,
  CreateFilterResponse,
  CreateFoldFromPathRequest,
  CreateFoldResponse,
  DeleteFilterResponse,
  DeleteFoldResponse,
  EvalJobStatus,
  EvalSampleDetail,
  EvalSamplesQuery,
  EvalSamplesResponse,
  EvaluateFoldRequest,
  EvaluateFoldResponse,
  ExportParamsRequest,
  FavoriteModelResponse,
  FiltersListResponse,
  FoldsListResponse,
  ModelsResponse,
  ParamValues,
  PredictRequest,
  PredictResponse,
  ReloadModelsResponse,
  TrainingSummary,
  WarmupResponse,
} from './types';

export const DEFAULT_FILTER_ID = 'case01_u12_ku';

export interface PredictSweepRequestBody {
  filter_id?: string | null;
  model_id?: string | null;
  compare_model_id?: string | null;
  params: ParamValues;
  param_name: string;
  step_mm?: number;
  radius_steps?: number | null;
  check_bounds?: boolean;
}

function filterPrefix(filterId?: string | null): string {
  const clean = filterId?.trim();
  if (!clean) return '/api';
  return `/api/filters/${encodeURIComponent(clean)}`;
}

/** Все HTTP-вызовы бэкенда. Компоненты не вызывают fetch напрямую — только через `api` и хуки из `queries.ts`. */
export const api = {
  listFilters: (signal?: AbortSignal) => requestJson<FiltersListResponse>('/api/filters', { signal }),

  createFilter: (body: CreateFilterRequest) =>
    requestJson<CreateFilterResponse>('/api/filters', { method: 'POST', body }),

  deleteFilter: (filterId: string) =>
    requestJson<DeleteFilterResponse>(`/api/filters/${encodeURIComponent(filterId)}`, { method: 'DELETE' }),

  getConfig: (filterId?: string | null, signal?: AbortSignal) =>
    requestJson<AppConfig>(`${filterPrefix(filterId)}/config`, { signal }),

  listModels: (filterId?: string | null, signal?: AbortSignal) =>
    requestJson<ModelsResponse>(`${filterPrefix(filterId)}/models`, { signal }),

  reloadModels: (filterId?: string | null) =>
    requestJson<ReloadModelsResponse>(`${filterPrefix(filterId)}/models/reload`, { method: 'POST' }),

  setFavoriteModel: (modelId: string | null, filterId?: string | null) =>
    requestJson<FavoriteModelResponse>(`${filterPrefix(filterId)}/models/favorite`, {
      method: 'PUT',
      body: { model_id: modelId },
    }),

  warmupModel: (modelId: string, filterId?: string | null, signal?: AbortSignal) =>
    requestJson<WarmupResponse>(
      `${filterPrefix(filterId)}/models/${encodeURIComponent(modelId)}/warmup`,
      { method: 'POST', signal },
    ),

  predict: (body: PredictRequest, signal?: AbortSignal) =>
    requestJson<PredictResponse>(`${filterPrefix(body.filter_id)}/predict`, {
      method: 'POST',
      body,
      signal,
    }),

  prefetchSweep: (body: PredictSweepRequestBody, signal?: AbortSignal) =>
    requestJson<{ status: string; param_name: string; total_points: number }>(
      `${filterPrefix(body.filter_id)}/predict/sweep`,
      {
        method: 'POST',
        body,
        signal,
      },
    ),

  exportParams: (filterId: string | null | undefined, body: ExportParamsRequest, signal?: AbortSignal) =>
    requestBlob(`${filterPrefix(filterId)}/export-params`, {
      method: 'POST',
      body,
      signal,
    }),

  exportFoldResults: (
    filterId: string | null | undefined,
    foldId: string,
    modelId: string | null,
    signal?: AbortSignal,
  ) =>
    requestBlob(
      `${filterPrefix(filterId)}/folds/${encodeURIComponent(foldId)}/export-results${buildQuery({
        model_id: modelId,
      })}`,
      { method: 'GET', signal },
    ),

  exportModelBundle: (filterId: string | null | undefined, modelId: string, signal?: AbortSignal) =>
    requestBlob(`${filterPrefix(filterId)}/models/${encodeURIComponent(modelId)}/export`, {
      method: 'GET',
      signal,
    }),

  listFolds: (filterId?: string | null, signal?: AbortSignal) =>
    requestJson<FoldsListResponse>(`${filterPrefix(filterId)}/folds`, { signal }),

  createFoldUpload: (filterId: string | null | undefined, formData: FormData) =>
    requestJson<CreateFoldResponse>(`${filterPrefix(filterId)}/folds`, {
      method: 'POST',
      body: formData,
    }),

  createFoldFromPath: (filterId: string | null | undefined, body: CreateFoldFromPathRequest) =>
    requestJson<CreateFoldResponse>(`${filterPrefix(filterId)}/folds/from-path`, {
      method: 'POST',
      body,
    }),

  deleteFold: (filterId: string | null | undefined, foldId: string) =>
    requestJson<DeleteFoldResponse>(`${filterPrefix(filterId)}/folds/${encodeURIComponent(foldId)}`, {
      method: 'DELETE',
    }),

  evaluateFold: (filterId: string | null | undefined, foldId: string, body: EvaluateFoldRequest) =>
    requestJson<EvaluateFoldResponse>(
      `${filterPrefix(filterId)}/folds/${encodeURIComponent(foldId)}/evaluate`,
      { method: 'POST', body },
    ),

  getEvalJob: (filterId: string | null | undefined, foldId: string, jobId: string, signal?: AbortSignal) =>
    requestJson<EvalJobStatus>(
      `${filterPrefix(filterId)}/folds/${encodeURIComponent(foldId)}/jobs/${encodeURIComponent(jobId)}`,
      { signal },
    ),

  getTrainingSummary: (
    modelId: string | null,
    filterId?: string | null,
    foldId?: string | null,
    signal?: AbortSignal,
  ) =>
    requestJson<TrainingSummary>(
      `${filterPrefix(filterId)}/training-summary${buildQuery({ model_id: modelId, fold_id: foldId })}`,
      { signal },
    ),

  getEvalSamples: (q: EvalSamplesQuery, signal?: AbortSignal) =>
    requestJson<EvalSamplesResponse>(
      `${filterPrefix(q.filterId)}/eval/samples${buildQuery({
        model_id: q.modelId,
        fold_id: q.foldId,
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

  getEvalSample: (
    sampleId: number,
    modelId: string | null,
    foldId: string,
    filterId?: string | null,
    signal?: AbortSignal,
  ) =>
    requestJson<EvalSampleDetail>(
      `${filterPrefix(filterId)}/eval/sample/${sampleId}${buildQuery({
        model_id: modelId,
        fold_id: foldId,
        compact: 1,
      })}`,
      { signal },
    ),
};
