import { keepPreviousData, useInfiniteQuery, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { ApiError } from './client';
import { api, DEFAULT_FILTER_ID } from './endpoints';
import type {
  AppConfig,
  CreateFilterRequest,
  CreateFoldFromPathRequest,
  EvalSamplesQuery,
  EvaluateFoldRequest,
  ModelsResponse,
} from './types';
import { useSimulatorStore } from '@/store/simulatorStore';

function normFilterId(filterId?: string | null): string {
  const clean = filterId?.trim();
  return clean || DEFAULT_FILTER_ID;
}

export const queryKeys = {
  filters: ['filters'] as const,
  config: (filterId?: string | null) => ['config', normFilterId(filterId)] as const,
  models: (filterId?: string | null) => ['models', normFilterId(filterId)] as const,
  folds: (filterId?: string | null) => ['folds', normFilterId(filterId)] as const,
  evalJob: (filterId: string | null | undefined, foldId: string | null, jobId: string | null) =>
    ['evalJob', normFilterId(filterId), foldId, jobId] as const,
  trainingSummary: (
    filterId: string | null | undefined,
    modelId: string | null,
    foldId?: string | null,
  ) => ['trainingSummary', normFilterId(filterId), modelId, foldId ?? null] as const,
  evalSamples: (query: EvalSamplesQuery) => ['evalSamples', query] as const,
  evalSample: (
    filterId: string | null | undefined,
    sampleId: number | null,
    modelId: string | null,
    foldId: string,
  ) => ['evalSample', normFilterId(filterId), sampleId, modelId, foldId] as const,
};

export function useFilters() {
  return useQuery({
    queryKey: queryKeys.filters,
    queryFn: ({ signal }) => api.listFilters(signal),
    staleTime: 10_000,
  });
}

export function useCreateFilter() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: CreateFilterRequest) => api.createFilter(body),
    onSuccess: async () => {
      await queryClient.invalidateQueries({ queryKey: queryKeys.filters });
    },
  });
}

export function useDeleteFilter() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (filterId: string) => api.deleteFilter(filterId),
    onSuccess: async (_res, filterId) => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: queryKeys.filters }),
        queryClient.removeQueries({ queryKey: queryKeys.config(filterId) }),
        queryClient.removeQueries({ queryKey: queryKeys.models(filterId) }),
        queryClient.removeQueries({ queryKey: queryKeys.folds(filterId) }),
      ]);
    },
  });
}

export function useAppConfig(filterId?: string | null) {
  const fid = normFilterId(filterId);
  return useQuery({
    queryKey: queryKeys.config(fid),
    queryFn: ({ signal }) => api.getConfig(fid, signal),
    staleTime: 60_000,
  });
}

export function useModelsPolling(filterId?: string | null, enabled = true) {
  const fid = normFilterId(filterId);
  return useQuery({
    queryKey: queryKeys.models(fid),
    queryFn: ({ signal }) => api.listModels(fid, signal),
    enabled,
    refetchInterval: 5000,
    refetchIntervalInBackground: false,
    refetchOnWindowFocus: true,
    staleTime: 2500,
  });
}

export function useReloadModels(filterId?: string | null) {
  const fid = normFilterId(filterId);
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => api.reloadModels(fid),
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: queryKeys.filters }),
        queryClient.invalidateQueries({ queryKey: queryKeys.config(fid) }),
        queryClient.invalidateQueries({ queryKey: queryKeys.models(fid) }),
        queryClient.invalidateQueries({ queryKey: queryKeys.folds(fid) }),
        queryClient.invalidateQueries({ queryKey: ['trainingSummary', fid] }),
        queryClient.invalidateQueries({ queryKey: ['evalSamplesInfinite'] }),
      ]);
    },
  });
}

export function useSetFavoriteModel(filterId?: string | null) {
  const fid = normFilterId(filterId);
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (modelId: string | null) => api.setFavoriteModel(modelId, fid),
    onSuccess: async (res) => {
      queryClient.setQueryData<ModelsResponse>(queryKeys.models(fid), {
        filter_id: fid,
        version: res.version,
        best_model_id: res.best_model_id,
        favorite_model_id: res.favorite_model_id,
        models: res.models,
      });
      queryClient.setQueryData<AppConfig>(queryKeys.config(fid), (prev) =>
        prev
          ? {
              ...prev,
              default_model_id: res.best_model_id,
              favorite_model_id: res.favorite_model_id,
              models_version: res.version,
              models: res.models,
            }
          : prev,
      );
      if (useSimulatorStore.getState().filterId === fid) {
        useSimulatorStore.getState().setSelectedModelId(res.best_model_id);
      }
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: queryKeys.filters }),
        queryClient.invalidateQueries({ queryKey: queryKeys.config(fid) }),
        queryClient.invalidateQueries({ queryKey: queryKeys.models(fid) }),
        queryClient.invalidateQueries({ queryKey: ['trainingSummary', fid] }),
      ]);
    },
  });
}

export function useFolds(filterId?: string | null) {
  const fid = normFilterId(filterId);
  return useQuery({
    queryKey: queryKeys.folds(fid),
    queryFn: ({ signal }) => api.listFolds(fid, signal),
    staleTime: 10_000,
  });
}

export function useCreateFoldUpload(filterId?: string | null) {
  const fid = normFilterId(filterId);
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (formData: FormData) => api.createFoldUpload(fid, formData),
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: queryKeys.folds(fid) }),
        queryClient.invalidateQueries({ queryKey: ['trainingSummary', fid] }),
      ]);
    },
  });
}

export function useCreateFoldFromPath(filterId?: string | null) {
  const fid = normFilterId(filterId);
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: CreateFoldFromPathRequest) => api.createFoldFromPath(fid, body),
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: queryKeys.folds(fid) }),
        queryClient.invalidateQueries({ queryKey: ['trainingSummary', fid] }),
      ]);
    },
  });
}

export function useDeleteFold(filterId?: string | null) {
  const fid = normFilterId(filterId);
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (foldId: string) => api.deleteFold(fid, foldId),
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: queryKeys.folds(fid) }),
        queryClient.invalidateQueries({ queryKey: ['trainingSummary', fid] }),
        queryClient.invalidateQueries({ queryKey: ['evalSamplesInfinite'] }),
      ]);
    },
  });
}

export function useEvaluateFold(filterId?: string | null) {
  const fid = normFilterId(filterId);
  return useMutation({
    mutationFn: ({ foldId, body }: { foldId: string; body: EvaluateFoldRequest }) =>
      api.evaluateFold(fid, foldId, body),
  });
}

export function useEvalJob(
  filterId: string | null | undefined,
  foldId: string | null,
  jobId: string | null,
) {
  const fid = normFilterId(filterId);
  return useQuery({
    queryKey: queryKeys.evalJob(fid, foldId, jobId),
    queryFn: ({ signal }) => {
      if (!foldId || !jobId) {
        throw new Error('foldId/jobId is required');
      }
      return api.getEvalJob(fid, foldId, jobId, signal);
    },
    enabled: Boolean(foldId && jobId),
    refetchInterval: (query) => (query.state.data?.status === 'running' ? 600 : false),
    refetchIntervalInBackground: false,
  });
}

export function useTrainingSummary(
  filterId: string | null | undefined,
  modelId: string | null,
  foldId?: string | null,
) {
  const fid = normFilterId(filterId);
  return useQuery({
    queryKey: queryKeys.trainingSummary(fid, modelId, foldId),
    queryFn: async ({ signal }) => {
      try {
        return await api.getTrainingSummary(modelId, fid, foldId, signal);
      } catch (err) {
        if (err instanceof ApiError && err.status === 404 && modelId !== null) {
          return api.getTrainingSummary(null, fid, foldId, signal);
        }
        throw err;
      }
    },
    placeholderData: keepPreviousData,
    staleTime: 10_000,
  });
}

export function useEvalSamples(query: EvalSamplesQuery) {
  return useQuery({
    queryKey: queryKeys.evalSamples(query),
    queryFn: ({ signal }) => api.getEvalSamples(query, signal),
    placeholderData: keepPreviousData,
    staleTime: 10_000,
  });
}

export function useInfiniteEvalSamples(
  query: Omit<EvalSamplesQuery, 'offset'>,
  enabled = true,
) {
  return useInfiniteQuery({
    queryKey: ['evalSamplesInfinite', query] as const,
    initialPageParam: 0,
    queryFn: ({ pageParam, signal }) => api.getEvalSamples({ ...query, offset: pageParam }, signal),
    getNextPageParam: (lastPage) =>
      lastPage.has_more ? (lastPage.offset ?? 0) + lastPage.returned : undefined,
    enabled,
    placeholderData: keepPreviousData,
    staleTime: 10_000,
  });
}

export function useEvalSampleDetail(
  filterId: string | null | undefined,
  sampleId: number | null,
  modelId: string | null,
  foldId: string,
) {
  const fid = normFilterId(filterId);
  return useQuery({
    queryKey: queryKeys.evalSample(fid, sampleId, modelId, foldId),
    queryFn: ({ signal }) => {
      if (sampleId === null) {
        throw new Error('sampleId is null');
      }
      return api.getEvalSample(sampleId, modelId, foldId, fid, signal);
    },
    enabled: sampleId !== null && modelId !== null && Boolean(foldId),
    placeholderData: keepPreviousData,
    staleTime: 30_000,
  });
}
