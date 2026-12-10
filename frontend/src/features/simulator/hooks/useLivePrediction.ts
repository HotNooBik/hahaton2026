import { useCallback, useEffect, useRef, useState } from 'react';

import { api } from '@/api/endpoints';
import { buildSweepContextKey, predictionCache } from '@/api/predictionCache';
import { predictSocket, WsTransportError } from '@/api/predictSocket';
import type { ParamValues, PredictResponse } from '@/api/types';
import { useLoadingToast } from '@/hooks/useLoadingToast';
import { useSimulatorStore } from '@/store/simulatorStore';
import { useToastStore } from '@/store/toastStore';

export type PredictTransport = 'ws' | 'http';

interface UseLivePredictionResult {
  prediction: PredictResponse | null;
  comparePrediction: PredictResponse | null;
  isFetching: boolean;
  error: string | null;
  transport: PredictTransport;
  runNow: () => void;
}

function hydrateFrequencyGrid(resp: PredictResponse, fGhz: number[]): PredictResponse {
  if (resp.f_ghz.length > 0 || fGhz.length === 0) return resp;
  return { ...resp, f_ghz: fGhz };
}

function buildCacheKeyForState(
  state: ReturnType<typeof useSimulatorStore.getState>,
  overrideParams?: ParamValues,
): string {
  const modelId = state.selectedModelId;
  if (!modelId) return '';
  const compareId = state.compareModelId;
  return predictionCache.makeKey({
    filterId: state.filterId,
    modelId,
    modelVersion: state.modelVersions[modelId],
    compareModelId: compareId,
    compareModelVersion: compareId ? state.modelVersions[compareId] : undefined,
    params: overrideParams ?? state.params,
    paramOrder: state.paramOrder,
  });
}

function buildSweepSignature(state: ReturnType<typeof useSimulatorStore.getState>, paramName: string): string {
  const modelId = state.selectedModelId ?? '';
  const cmpId = state.compareModelId && state.compareModelId !== modelId ? state.compareModelId : '';
  return [
    state.filterId,
    modelId,
    modelId ? (state.modelVersions[modelId] ?? '') : '',
    cmpId,
    cmpId ? (state.modelVersions[cmpId] ?? '') : '',
    paramName,
    buildSweepContextKey(state.params, paramName, state.paramOrder),
  ].join('|');
}

interface UseLivePredictionOptions {
  suppressLoadingToast?: boolean;
}

export function useLivePrediction(
  options: UseLivePredictionOptions = {},
): UseLivePredictionResult {
  const { suppressLoadingToast = false } = options;
  const initialized = useSimulatorStore((s) => s.initialized);
  const filterId = useSimulatorStore((s) => s.filterId);
  const selectedModelId = useSimulatorStore((s) => s.selectedModelId);
  const compareModelId = useSimulatorStore((s) => s.compareModelId);

  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [comparePrediction, setComparePrediction] = useState<PredictResponse | null>(null);
  const [isFetching, setIsFetching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [transport, setTransport] = useState<PredictTransport>(() => (predictSocket.isConnected ? 'ws' : 'http'));

  const mountedRef = useRef(true);
  const inFlightRef = useRef(false);
  const dirtyRef = useRef(false);
  const warmingUpRef = useRef(false);
  const pendingSweepRef = useRef(false);
  const abortRef = useRef<AbortController | null>(null);
  const rafRef = useRef<number | null>(null);
  const lookaheadTimerRef = useRef<number | null>(null);
  const requestSeqRef = useRef(0);
  const warmupSeqRef = useRef(0);
  const lookaheadSeqRef = useRef(0);
  const lastSweepSigRef = useRef('');

  const triggerRef = useRef<(abortCurrent?: boolean) => Promise<void>>(async () => {});
  const requestSweepRef = useRef<(paramOverride?: string) => void>(() => {});
  const scheduleLookaheadRef = useRef<() => void>(() => {});

  useLoadingToast('sim-predict', isFetching && !suppressLoadingToast, 'Расчёт S-параметров…', undefined, 450);

  const requestSweep = useCallback((paramOverride?: string) => {
    const state = useSimulatorStore.getState();
    const paramName = paramOverride ?? state.sweepParam;
    if (!paramName || !state.initialized || !state.selectedModelId || warmingUpRef.current) {
      return;
    }

    const sweepSig = buildSweepSignature(state, paramName);
    if (sweepSig === lastSweepSigRef.current) {
      return;
    }

    if (inFlightRef.current) {
      pendingSweepRef.current = true;
      return;
    }

    const meta = state.paramMetas.find((m) => m.name === paramName);
    const stepMm = meta?.step_mm ?? 0.0005;

    let sent: boolean;
    if (predictSocket.isConnected) {
      sent = predictSocket.prefetchSweep({
        filterId: state.filterId,
        modelId: state.selectedModelId,
        compareModelId: state.compareModelId,
        params: state.params,
        paramName,
        stepMm,
        checkBounds: false,
      });
    } else {
      sent = true;
      void api
        .prefetchSweep({
          filter_id: state.filterId,
          model_id: state.selectedModelId,
          compare_model_id: state.compareModelId || null,
          params: state.params,
          param_name: paramName,
          step_mm: stepMm,
          check_bounds: false,
        })
        .catch(() => {
          // Фоллбек best-effort: при сбое обычный predict остаётся рабочим
        });
    }

    if (sent) {
      lastSweepSigRef.current = sweepSig;
      pendingSweepRef.current = false;
    }
  }, []);

  const scheduleLookahead = useCallback(() => {
    if (lookaheadTimerRef.current !== null) {
      window.clearTimeout(lookaheadTimerRef.current);
      lookaheadTimerRef.current = null;
    }
    const lSeq = ++lookaheadSeqRef.current;

    lookaheadTimerRef.current = window.setTimeout(() => {
      lookaheadTimerRef.current = null;
      void (async () => {
        const state = useSimulatorStore.getState();
        if (
          !mountedRef.current ||
          !state.initialized ||
          !state.autoPredict ||
          !state.selectedModelId ||
          warmingUpRef.current ||
          inFlightRef.current ||
          !predictSocket.isConnected ||
          lSeq !== lookaheadSeqRef.current
        ) {
          return;
        }

        const targetParam = state.sweepParam ?? state.activeParam;
        const meta = state.paramMetas.find((m) => m.name === targetParam);
        if (!meta) return;
        const curVal = state.params[targetParam] ?? meta.base_mm;
        const step = meta.step_mm;

        const targets: Array<{ key: string; params: ParamValues }> = [];
        for (const offset of [1, -1, 2, -2]) {
          const isInsideBounds = curVal >= meta.min_mm - 1e-6 && curVal <= meta.max_mm + 1e-6;
          const nextVal = isInsideBounds
            ? Math.max(
                meta.min_mm,
                Math.min(
                  meta.max_mm,
                  Number((meta.min_mm + Math.round((curVal + offset * step - meta.min_mm) / step) * step).toFixed(4)),
                ),
              )
            : Math.max(0, Number((curVal + offset * step).toFixed(4)));
          if (Math.abs(nextVal - curVal) < 1e-9) continue;

          const neighborParams: ParamValues = { ...state.params, [targetParam]: nextVal };
          const nKey = buildCacheKeyForState(state, neighborParams);
          if (!nKey || predictionCache.has(nKey)) continue;
          if (targets.some((t) => t.key === nKey)) continue;

          targets.push({ key: nKey, params: neighborParams });
          if (targets.length >= 2) break;
        }

        for (const target of targets) {
          if (
            !mountedRef.current ||
            lSeq !== lookaheadSeqRef.current ||
            inFlightRef.current ||
            warmingUpRef.current ||
            !predictSocket.isConnected
          ) {
            return;
          }
          try {
            const wsRes = await predictSocket.predict(
              {
                filterId: state.filterId,
                modelId: state.selectedModelId,
                compareModelId: state.compareModelId,
                params: target.params,
                checkBounds: false,
              },
              state.fGhz,
            );
            predictionCache.set(target.key, {
              primary: hydrateFrequencyGrid(wsRes.primary, state.fGhz),
              compare: wsRes.compare ? hydrateFrequencyGrid(wsRes.compare, state.fGhz) : null,
            });
          } catch {
            return;
          }
        }
      })();
    }, 45);
  }, []);

  const triggerPredict = useCallback(async (abortCurrent = false) => {
    if (lookaheadTimerRef.current !== null) {
      window.clearTimeout(lookaheadTimerRef.current);
      lookaheadTimerRef.current = null;
    }
    lookaheadSeqRef.current += 1;

    const state = useSimulatorStore.getState();
    if (!state.initialized) return;
    if (!state.selectedModelId) {
      if (abortRef.current) {
        abortRef.current.abort();
        abortRef.current = null;
      }
      requestSeqRef.current += 1;
      inFlightRef.current = false;
      dirtyRef.current = false;
      setIsFetching(false);
      setError(null);
      setPrediction(null);
      setComparePrediction(null);
      return;
    }

    const cacheKey = buildCacheKeyForState(state);
    if (cacheKey) {
      const cached = predictionCache.get(cacheKey);
      if (cached) {
        if (rafRef.current !== null) {
          window.cancelAnimationFrame(rafRef.current);
          rafRef.current = null;
        }
        if (abortRef.current) {
          abortRef.current.abort();
          abortRef.current = null;
        }
        requestSeqRef.current += 1;
        inFlightRef.current = false;
        dirtyRef.current = false;
        setIsFetching(false);
        setError(null);
        setPrediction({ ...hydrateFrequencyGrid(cached.primary, state.fGhz), cached: true });
        setComparePrediction(
          cached.compare ? { ...hydrateFrequencyGrid(cached.compare, state.fGhz), cached: true } : null,
        );
        const targetSweep = state.sweepParam;
        if (
          targetSweep &&
          (pendingSweepRef.current || buildSweepSignature(state, targetSweep) !== lastSweepSigRef.current)
        ) {
          pendingSweepRef.current = false;
          requestSweepRef.current(targetSweep);
        }
        scheduleLookaheadRef.current();
        return;
      }
    }

    if (abortCurrent) {
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      if (abortRef.current) {
        abortRef.current.abort();
        abortRef.current = null;
      }
      inFlightRef.current = false;
    }

    if (inFlightRef.current) {
      dirtyRef.current = true;
      return;
    }

    inFlightRef.current = true;
    dirtyRef.current = false;

    const controller = new AbortController();
    abortRef.current = controller;
    const seq = ++requestSeqRef.current;

    setIsFetching(true);
    setError(null);

    try {
      const fGhz = state.fGhz;
      let primaryData: PredictResponse;
      let compareData: PredictResponse | null = null;

      if (predictSocket.isConnected) {
        try {
          const wsRes = await predictSocket.predict(
            {
              filterId: state.filterId,
              modelId: state.selectedModelId,
              compareModelId: state.compareModelId,
              params: state.params,
              checkBounds: false,
            },
            fGhz,
          );
          primaryData = wsRes.primary;
          compareData = wsRes.compare;
        } catch (wsErr: unknown) {
          if (!(wsErr instanceof WsTransportError)) {
            throw wsErr;
          }
          const [pHttp, cHttp] = await runHttpPredict(state, controller.signal);
          primaryData = pHttp;
          compareData = cHttp;
        }
      } else {
        const [pHttp, cHttp] = await runHttpPredict(state, controller.signal);
        primaryData = pHttp;
        compareData = cHttp;
      }

      const hydratedPrimary = hydrateFrequencyGrid(primaryData, fGhz);
      const hydratedCompare = compareData ? hydrateFrequencyGrid(compareData, fGhz) : null;
      if (cacheKey) {
        predictionCache.set(cacheKey, {
          primary: hydratedPrimary,
          compare: hydratedCompare,
        });
      }

      if (!mountedRef.current || seq !== requestSeqRef.current) return;

      setPrediction(hydratedPrimary);
      setComparePrediction(hydratedCompare);
    } catch (err: unknown) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return;
      }
      if (!mountedRef.current || seq !== requestSeqRef.current) return;
      const msg = err instanceof Error ? err.message : String(err);
      setError(`Ошибка инференса: ${msg}`);
    } finally {
      if (seq === requestSeqRef.current) {
        inFlightRef.current = false;
        if (mountedRef.current) {
          setIsFetching(false);
          if (dirtyRef.current && useSimulatorStore.getState().autoPredict) {
            rafRef.current = window.requestAnimationFrame(() => {
              rafRef.current = null;
              void triggerRef.current(false);
            });
          } else {
            const latest = useSimulatorStore.getState();
            const targetSweep = latest.sweepParam;
            if (
              targetSweep &&
              (pendingSweepRef.current || buildSweepSignature(latest, targetSweep) !== lastSweepSigRef.current)
            ) {
              pendingSweepRef.current = false;
              requestSweepRef.current(targetSweep);
            }
            scheduleLookaheadRef.current();
          }
        }
      }
    }
  }, []);

  useEffect(() => {
    triggerRef.current = triggerPredict;
    requestSweepRef.current = requestSweep;
    scheduleLookaheadRef.current = scheduleLookahead;
  }, [triggerPredict, requestSweep, scheduleLookahead]);

  const runNow = useCallback(() => {
    void triggerPredict(true);
  }, [triggerPredict]);

  // Подключение WebSocket при монтировании симулятора
  useEffect(() => {
    predictSocket.connect();
    return predictSocket.subscribeStatus((status) => {
      setTransport(status === 'connected' ? 'ws' : 'http');
      if (status === 'connected') {
        lastSweepSigRef.current = '';
        const curSweep = useSimulatorStore.getState().sweepParam;
        if (curSweep) {
          requestSweepRef.current(curSweep);
        }
      }
    });
  }, []);

  // Прогрев выбранной модели в памяти (если не прогрета) и расчёт начальной точки
  useEffect(() => {
    if (!initialized) return;
    const wSeq = ++warmupSeqRef.current;

    const timer = window.setTimeout(() => {
      void (async () => {
        const targets: string[] = [];
        if (selectedModelId) targets.push(selectedModelId);
        if (compareModelId && compareModelId !== selectedModelId) targets.push(compareModelId);

        if (targets.length > 0) {
          warmingUpRef.current = true;
          const toastStore = useToastStore.getState();
          toastStore.upsertLoading('sim-warmup', 'Загрузка модели в память…', targets.join(' + '), 120);
          try {
            const results = await Promise.all(targets.map((mid) => predictSocket.warmup(mid, filterId)));
            if (!mountedRef.current || wSeq !== warmupSeqRef.current) return;
            const newlyLoaded = results.filter((r) => !r.already_loaded);
            if (newlyLoaded.length > 0) {
              const first = newlyLoaded[0];
              if (first) {
                toastStore.notify(
                  'success',
                  'Модель загружена в память',
                  `${first.model_id} · ${first.warmup_ms.toFixed(0)} мс`,
                  2000,
                );
              }
            }
          } catch {
            // Реальный predict покажет точную ошибку при сбое
          } finally {
            if (wSeq === warmupSeqRef.current) {
              warmingUpRef.current = false;
            }
            useToastStore.getState().clearLoading('sim-warmup');
          }
        }

        if (mountedRef.current && wSeq === warmupSeqRef.current) {
          lastSweepSigRef.current = '';
          pendingSweepRef.current = Boolean(useSimulatorStore.getState().sweepParam);
          void triggerRef.current(true);
        }
      })();
    }, 0);

    return () => {
      window.clearTimeout(timer);
      warmingUpRef.current = false;
      useToastStore.getState().clearLoading('sim-warmup');
    };
  }, [initialized, filterId, selectedModelId, compareModelId]);

  // Живое обновление графиков: сначала текущая точка, затем фоновый 1D sweep по явно выбранному параметру
  useEffect(() => {
    const unsubscribe = useSimulatorStore.subscribe((state, prevState) => {
      if (!state.initialized) return;
      if (state.params !== prevState.params) {
        if (state.autoPredict) {
          if (state.sweepParam && buildSweepSignature(state, state.sweepParam) !== lastSweepSigRef.current) {
            pendingSweepRef.current = true;
          }
          void triggerRef.current(false);
        }
      } else if (state.sweepSeq !== prevState.sweepSeq && state.sweepParam) {
        if (inFlightRef.current) {
          pendingSweepRef.current = true;
        } else {
          requestSweepRef.current(state.sweepParam);
        }
      }
    });
    return unsubscribe;
  }, []);

  // Жизненный цикл и очистка при размонтировании (совместимо с React StrictMode)
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      if (lookaheadTimerRef.current !== null) {
        window.clearTimeout(lookaheadTimerRef.current);
        lookaheadTimerRef.current = null;
      }
      if (abortRef.current) {
        abortRef.current.abort();
        abortRef.current = null;
      }
    };
  }, []);

  return {
    prediction,
    comparePrediction,
    isFetching,
    error,
    transport,
    runNow,
  };
}

async function runHttpPredict(
  state: ReturnType<typeof useSimulatorStore.getState>,
  signal: AbortSignal,
): Promise<[PredictResponse, PredictResponse | null]> {
  const primaryPromise = api.predict(
    {
      filter_id: state.filterId,
      model_id: state.selectedModelId,
      params: state.params,
      check_bounds: false,
      compact: true,
    },
    signal,
  );

  const hasCompare = Boolean(state.compareModelId && state.compareModelId !== state.selectedModelId);
  const comparePromise = hasCompare
    ? api
        .predict(
          {
            filter_id: state.filterId,
            model_id: state.compareModelId,
            params: state.params,
            check_bounds: false,
            compact: true,
          },
          signal,
        )
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === 'AbortError') throw err;
          return null;
        })
    : Promise.resolve(null);

  return Promise.all([primaryPromise, comparePromise]);
}
