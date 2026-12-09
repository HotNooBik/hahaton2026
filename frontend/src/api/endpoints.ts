import { buildQuery, requestJson } from './client';
import type {
  AppConfig,
  EvalSampleDetail,
  EvalSamplesQuery,
  EvalSamplesResponse,
  EvalSplit,
  ModelsResponse,
  PredictRequest,
  PredictResponse,
  ReloadModelsResponse,
  TrainingSummary,
} from './types';

/** Все HTTP-вызовы бэкенда. Компоненты не вызывают fetch напрямую — только через `api` и хуки из `queries.ts`. */
export const api = {
  getConfig: (signal?: AbortSignal) => requestJson<AppConfig>('/api/config', { signal }),

  listModels: (signal?: AbortSignal) => requestJson<ModelsResponse>('/api/models', { signal }),

  reloadModels: () => requestJson<ReloadModelsResponse>('/api/models/reload', { method: 'POST' }),

  predict: (body: PredictRequest, signal?: AbortSignal) =>
    requestJson<PredictResponse>('/api/predict', { method: 'POST', body, signal }),

  getTrainingSummary: (modelId: string | null, signal?: AbortSignal) =>
    requestJson<TrainingSummary>(`/api/training-summary${buildQuery({ model_id: modelId })}`, { signal }),

  getEvalSamples: ({ modelId, split, category, limit, q }: EvalSamplesQuery, signal?: AbortSignal) =>
    requestJson<EvalSamplesResponse>(
      `/api/eval/samples${buildQuery({ model_id: modelId, split, category, limit, q })}`,
      { signal },
    ),

  getEvalSample: (sampleId: number, modelId: string | null, split: EvalSplit, signal?: AbortSignal) =>
    requestJson<EvalSampleDetail>(`/api/eval/sample/${sampleId}${buildQuery({ model_id: modelId, split })}`, {
      signal,
    }),
};
