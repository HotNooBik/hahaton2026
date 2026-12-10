import { keepPreviousData, useInfiniteQuery, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { ApiError } from './client';
import { api } from './endpoints';
import type { AppConfig, EvalSamplesQuery, EvalSplit, ModelsResponse } from './types';
import { useSimulatorStore } from '@/store/simulatorStore';

export const queryKeys = {
  config: ['config'] as const,
  models: ['models'] as const,
  trainingSummary: (modelId: string | null) => ['trainingSummary', modelId] as const,
  evalSamples: (query: EvalSamplesQuery) => ['evalSamples', query] as const,
  evalSample: (sampleId: number | null, modelId: string | null, split: EvalSplit) =>
    ['evalSample', sampleId, modelId, split] as const,
};

export function useAppConfig() {
  return useQuery({
    queryKey: queryKeys.config,
    queryFn: ({ signal }) => api.getConfig(signal),
    staleTime: 60_000,
  });
}

export function useModelsPolling(enabled = true) {
  return useQuery({
    queryKey: queryKeys.models,
    queryFn: ({ signal }) => api.listModels(signal),
    enabled,
    refetchInterval: 5000,
    refetchIntervalInBackground: false,
    refetchOnWindowFocus: true,
    staleTime: 2500,
  });
}

export function useReloadModels() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => api.reloadModels(),
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: queryKeys.config }),
        queryClient.invalidateQueries({ queryKey: queryKeys.models }),
        queryClient.invalidateQueries({ queryKey: ['trainingSummary'] }),
        queryClient.invalidateQueries({ queryKey: ['evalSamples'] }),
      ]);
    },
  });
}

export function useSetFavoriteModel() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (modelId: string | null) => api.setFavoriteModel(modelId),
    onSuccess: async (res) => {
      queryClient.setQueryData<ModelsResponse>(queryKeys.models, {
        version: res.version,
        best_model_id: res.best_model_id,
        favorite_model_id: res.favorite_model_id,
        models: res.models,
      });
      queryClient.setQueryData<AppConfig>(queryKeys.config, (prev) =>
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
      useSimulatorStore.getState().setSelectedModelId(res.best_model_id);
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: queryKeys.config }),
        queryClient.invalidateQueries({ queryKey: queryKeys.models }),
        queryClient.invalidateQueries({ queryKey: ['trainingSummary'] }),
      ]);
    },
  });
}

export function useTrainingSummary(modelId: string | null) {
  return useQuery({
    queryKey: queryKeys.trainingSummary(modelId),
    queryFn: async ({ signal }) => {
      try {
        return await api.getTrainingSummary(modelId, signal);
      } catch (err) {
        if (err instanceof ApiError && err.status === 404 && modelId !== null) {
          return api.getTrainingSummary(null, signal);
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

export function useInfiniteEvalSamples(query: Omit<EvalSamplesQuery, 'offset'>) {
  return useInfiniteQuery({
    queryKey: ['evalSamplesInfinite', query] as const,
    initialPageParam: 0,
    queryFn: ({ pageParam, signal }) => api.getEvalSamples({ ...query, offset: pageParam }, signal),
    getNextPageParam: (lastPage) =>
      lastPage.has_more ? (lastPage.offset ?? 0) + lastPage.returned : undefined,
    placeholderData: keepPreviousData,
    staleTime: 10_000,
  });
}

export function useEvalSampleDetail(sampleId: number | null, modelId: string | null, split: EvalSplit) {
  return useQuery({
    queryKey: queryKeys.evalSample(sampleId, modelId, split),
    queryFn: ({ signal }) => {
      if (sampleId === null) {
        throw new Error('sampleId is null');
      }
      return api.getEvalSample(sampleId, modelId, split, signal);
    },
    enabled: sampleId !== null,
    placeholderData: keepPreviousData,
    staleTime: 30_000,
  });
}
