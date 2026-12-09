import { useCallback, useEffect, useRef, useState } from 'react';

import { api } from '@/api/endpoints';
import type { PredictResponse } from '@/api/types';
import { useSimulatorStore } from '@/store/simulatorStore';

interface UseLivePredictionResult {
  prediction: PredictResponse | null;
  comparePrediction: PredictResponse | null;
  isFetching: boolean;
  error: string | null;
  runNow: () => void;
}

export function useLivePrediction(): UseLivePredictionResult {
  const initialized = useSimulatorStore((s) => s.initialized);
  const params = useSimulatorStore((s) => s.params);
  const selectedModelId = useSimulatorStore((s) => s.selectedModelId);
  const compareModelId = useSimulatorStore((s) => s.compareModelId);
  const autoPredict = useSimulatorStore((s) => s.autoPredict);
  const layoutMode = useSimulatorStore((s) => s.layoutMode);

  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [comparePrediction, setComparePrediction] = useState<PredictResponse | null>(null);
  const [isFetching, setIsFetching] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const debounceRef = useRef<number | null>(null);
  const hasInitialRunRef = useRef(false);
  const requestSeqRef = useRef(0);

  const executePredict = useCallback(async () => {
    const state = useSimulatorStore.getState();
    if (!state.initialized) return;

    if (abortRef.current) {
      abortRef.current.abort();
    }
    const controller = new AbortController();
    abortRef.current = controller;
    const seq = ++requestSeqRef.current;

    setIsFetching(true);
    setError(null);

    try {
      const primaryPromise = api.predict(
        {
          model_id: state.selectedModelId,
          params: state.params,
          check_bounds: true,
        },
        controller.signal,
      );

      const hasCompare = Boolean(state.compareModelId && state.compareModelId !== state.selectedModelId);
      const comparePromise = hasCompare
        ? api
            .predict(
              {
                model_id: state.compareModelId,
                params: state.params,
                check_bounds: true,
              },
              controller.signal,
            )
            .catch((err: unknown) => {
              if (err instanceof DOMException && err.name === 'AbortError') throw err;
              return null;
            })
        : Promise.resolve(null);

      const [primaryData, compareData] = await Promise.all([primaryPromise, comparePromise]);
      if (seq !== requestSeqRef.current) return;

      setPrediction(primaryData);
      setComparePrediction(compareData);
    } catch (err: unknown) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return;
      }
      if (seq !== requestSeqRef.current) return;
      const msg = err instanceof Error ? err.message : String(err);
      setError(`Ошибка инференса: ${msg}`);
    } finally {
      if (seq === requestSeqRef.current) {
        setIsFetching(false);
      }
    }
  }, []);

  const runNow = useCallback(() => {
    if (debounceRef.current !== null) {
      window.clearTimeout(debounceRef.current);
      debounceRef.current = null;
    }
    void executePredict();
  }, [executePredict]);

  // Первый запуск сразу после загрузки /api/config, а также при смене моделей
  useEffect(() => {
    if (!initialized) return;
    hasInitialRunRef.current = true;
    const timer = window.setTimeout(() => {
      void executePredict();
    }, 0);
    return () => window.clearTimeout(timer);
  }, [initialized, selectedModelId, compareModelId, executePredict]);

  // Дебаунс при изменении 17 параметров, если включён авто-расчёт
  useEffect(() => {
    if (!initialized || !hasInitialRunRef.current || !autoPredict) return;
    if (debounceRef.current !== null) {
      window.clearTimeout(debounceRef.current);
    }
    const delayMs = layoutMode === 'live' ? 65 : 130;
    debounceRef.current = window.setTimeout(() => {
      debounceRef.current = null;
      void executePredict();
    }, delayMs);

    return () => {
      if (debounceRef.current !== null) {
        window.clearTimeout(debounceRef.current);
        debounceRef.current = null;
      }
    };
  }, [params, initialized, autoPredict, layoutMode, executePredict]);

  // Отмена незавершённого запроса при размонтировании
  useEffect(() => {
    return () => {
      if (debounceRef.current !== null) window.clearTimeout(debounceRef.current);
      if (abortRef.current) abortRef.current.abort();
    };
  }, []);

  return {
    prediction,
    comparePrediction,
    isFetching,
    error,
    runNow,
  };
}
