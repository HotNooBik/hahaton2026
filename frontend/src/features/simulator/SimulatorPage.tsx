import { useEffect, useMemo, useRef, useState } from 'react';
import { useParams, useSearchParams } from 'react-router';

import { DEFAULT_FILTER_ID } from '@/api/endpoints';
import { predictionCache } from '@/api/predictionCache';
import { useAppConfig, useModelsPolling, useReloadModels } from '@/api/queries';
import { AppHeader } from '@/components/layout/AppHeader';
import { KpiCard } from '@/components/ui/KpiCard';
import { SParamToggleBar } from '@/components/ui/SParamToggleBar';
import { SplitPane } from '@/components/ui/SplitPane';
import { useLoadingToast } from '@/hooks/useLoadingToast';
import { useSimulatorStore } from '@/store/simulatorStore';
import { useToastStore } from '@/store/toastStore';

import { Filter3DViewport } from './components/Filter3DViewport';
import { ParameterPanel } from './components/ParameterPanel';
import { SimulatorToolbar } from './components/SimulatorToolbar';
import { SParamCharts } from './components/SParamCharts';
import { TransmissionZerosPanel } from './components/TransmissionZerosPanel';
import { useLivePrediction } from './hooks/useLivePrediction';
import { useParamKeyboardControl } from './hooks/useParamKeyboardControl';
import './simulator.css';

export default function SimulatorPage() {
  const { filterId: routeFilterId } = useParams();
  const filterId = routeFilterId?.trim() || DEFAULT_FILTER_ID;
  const [searchParams] = useSearchParams();
  const configQuery = useAppConfig(filterId);
  const modelsQuery = useModelsPolling(filterId, true);
  const reloadMutation = useReloadModels(filterId);

  const initialized = useSimulatorStore((s) => s.initialized);
  const storeFilterId = useSimulatorStore((s) => s.filterId);
  const f0Ghz = useSimulatorStore((s) => s.f0Ghz);
  const splitRatio = useSimulatorStore((s) => s.splitRatio);
  const projectionMode = useSimulatorStore((s) => s.projectionMode);
  const exag = useSimulatorStore((s) => s.exag);
  const tzDrawerOpen = useSimulatorStore((s) => s.tzDrawerOpen);
  const selectedModelId = useSimulatorStore((s) => s.selectedModelId);
  const compareModelId = useSimulatorStore((s) => s.compareModelId);
  const visibleS = useSimulatorStore((s) => s.visibleS);
  const showTz = useSimulatorStore((s) => s.showTz);
  const zoomMode = useSimulatorStore((s) => s.zoomMode);
  const customXRange = useSimulatorStore((s) => s.customXRange);

  const initFromConfig = useSimulatorStore((s) => s.initFromConfig);
  const setSplitRatio = useSimulatorStore((s) => s.setSplitRatio);
  const setProjectionMode = useSimulatorStore((s) => s.setProjectionMode);
  const setExag = useSimulatorStore((s) => s.setExag);
  const setTzDrawerOpen = useSimulatorStore((s) => s.setTzDrawerOpen);
  const setSelectedModelId = useSimulatorStore((s) => s.setSelectedModelId);
  const setCompareModelId = useSimulatorStore((s) => s.setCompareModelId);
  const setModelVersions = useSimulatorStore((s) => s.setModelVersions);
  const toggleSParam = useSimulatorStore((s) => s.toggleSParam);
  const toggleShowTz = useSimulatorStore((s) => s.toggleShowTz);
  const showAllSParams = useSimulatorStore((s) => s.showAllSParams);
  const setZoomMode = useSimulatorStore((s) => s.setZoomMode);
  const setCustomXRange = useSimulatorStore((s) => s.setCustomXRange);

  const [fullscreenActive, setFullscreenActive] = useState(false);

  useEffect(() => {
    const checkFullscreen = () => {
      const active =
        document.fullscreenElement !== null ||
        document.querySelector('.is-fullscreen') !== null;
      setFullscreenActive(active);
    };
    const initTimer = window.setTimeout(checkFullscreen, 0);
    document.addEventListener('fullscreenchange', checkFullscreen);
    const mo = new MutationObserver(checkFullscreen);
    mo.observe(document.body, {
      subtree: true,
      childList: true,
      attributes: true,
      attributeFilter: ['class'],
    });
    return () => {
      window.clearTimeout(initTimer);
      document.removeEventListener('fullscreenchange', checkFullscreen);
      mo.disconnect();
    };
  }, []);

  useParamKeyboardControl({
    enabled: !fullscreenActive,
    getTargetParam: () => useSimulatorStore.getState().selectedParam,
  });

  // Ctrl + колесо мыши меняет выбранный параметр в неполноэкранном режиме
  useEffect(() => {
    if (fullscreenActive) return;

    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey) return;
      const store = useSimulatorStore.getState();
      if (!store.initialized) return;
      const targetParam = store.selectedParam ?? store.activeParam;
      if (!targetParam) return;
      e.preventDefault();
      e.stopPropagation();
      const deltaSteps = e.deltaY < 0 ? 1 : -1;
      store.stepParam(targetParam, deltaSteps);
    };

    window.addEventListener('wheel', onWheel, { capture: true, passive: false });
    return () => window.removeEventListener('wheel', onWheel, { capture: true });
  }, [fullscreenActive]);

  const searchKey = searchParams.toString();
  const initKey = `${filterId}|${searchKey}`;
  const lastAppliedSearchRef = useRef<string | null>(null);

  useEffect(() => {
    const cfg = configQuery.data;
    if (!cfg) return;
    if (cfg.filter_id && cfg.filter_id !== filterId) return;
    if (lastAppliedSearchRef.current !== initKey || !initialized || storeFilterId !== filterId) {
      lastAppliedSearchRef.current = initKey;
      initFromConfig(cfg, searchParams, filterId);
    }
  }, [configQuery.data, filterId, initKey, searchParams, initialized, storeFilterId, initFromConfig]);

  const models = useMemo(
    () => modelsQuery.data?.models ?? configQuery.data?.models ?? [],
    [modelsQuery.data?.models, configQuery.data?.models],
  );

  const { prediction, comparePrediction, isFetching, error, runNow } = useLivePrediction({
    suppressLoadingToast: fullscreenActive,
  });

  useLoadingToast('sim-config', configQuery.isLoading, 'Загрузка конфигурации фильтра…');
  useLoadingToast('sim-reload', reloadMutation.isPending, 'Обновление списка моделей…');

  const handleReloadModels = () => {
    reloadMutation.mutate(undefined, {
      onSuccess: () => {
        predictionCache.clear();
        useToastStore.getState().notify('success', 'Список моделей обновлён');
      },
      onError: (err) =>
        useToastStore
          .getState()
          .notify('error', 'Ошибка обновления моделей', err instanceof Error ? err.message : undefined),
    });
  };

  // Автопересчёт, если версия активной модели обновилась в реестре
  const prevVersionRef = useRef<string | null>(null);
  const prevModelVersionsRef = useRef<Record<string, string | null>>({});

  useEffect(() => {
    const data = modelsQuery.data;
    if (!data || !initialized) return;

    setModelVersions(data.models);

    const validIds = new Set(data.models.map((m) => m.model_id));
    if (selectedModelId && !validIds.has(selectedModelId)) {
      setSelectedModelId(data.best_model_id || data.models[0]?.model_id || null);
    }
    if (compareModelId && !validIds.has(compareModelId)) {
      setCompareModelId('');
    }

    const nextMap: Record<string, string | null> = {};
    for (const m of data.models) {
      nextMap[m.model_id] = m.version ?? null;
    }

    if (prevVersionRef.current !== null && prevVersionRef.current !== data.version) {
      const selChanged =
        selectedModelId !== null &&
        nextMap[selectedModelId] !== prevModelVersionsRef.current[selectedModelId];
      const cmpChanged =
        Boolean(compareModelId) &&
        nextMap[compareModelId] !== prevModelVersionsRef.current[compareModelId];
      if (selChanged || cmpChanged) {
        runNow();
      }
    }

    prevVersionRef.current = data.version;
    prevModelVersionsRef.current = nextMap;
  }, [
    modelsQuery.data,
    initialized,
    selectedModelId,
    compareModelId,
    setSelectedModelId,
    setCompareModelId,
    setModelVersions,
    runNow,
  ]);

  const activeModel = models.find((m) => m.model_id === selectedModelId) ?? models[0];
  const hasModels = models.length > 0;
  const verdictStatus = hasModels ? (activeModel?.verdict?.status ?? 'PENDING') : undefined;
  const filterSpec = configQuery.data?.filter;
  const pageTitle = filterSpec?.name ?? '3D-симулятор СВЧ-фильтра';
  const pageSubtitle = filterSpec
    ? `${filterSpec.f_min_ghz.toFixed(3)}–${filterSpec.f_max_ghz.toFixed(3)} ГГц (${filterSpec.n_frequencies} т., f₀ = ${filterSpec.target_freq_ghz.toFixed(2)} ГГц) · ${filterSpec.n_parameters} геом. параметров`
    : 'Загрузка конфигурации фильтра…';

  const leftTzCount = prediction?.transmission_zeros.left.length ?? 0;
  const rightTzCount = prediction?.transmission_zeros.right.length ?? 0;

  const kpiCards = (compact: boolean) => (
    <section className="kpi-grid">
      <KpiCard
        compact={compact}
        label="Время инференса"
        value={
          prediction
            ? `${prediction.cached ? '⚡ ' : ''}${prediction.inference_ms.toFixed(2)} мс`
            : '— мс'
        }
      />
      <KpiCard
        compact={compact}
        label={`|S₂₁| на ${f0Ghz.toFixed(2)} ГГц`}
        value={prediction ? `${prediction.s21_f0_db.toFixed(2)} дБ` : '— дБ'}
      />
      <KpiCard
        compact={compact}
        label="Пассивность (max σ_max)"
        value={
          prediction ? (
            <span style={{ color: prediction.is_passive ? '#4ade80' : '#fbbf24' }}>
              {prediction.max_sigma_max.toFixed(5)} ({prediction.is_passive ? 'OK' : '>1.005'})
            </span>
          ) : (
            '—'
          )
        }
      />
      <KpiCard
        compact={compact}
        label="Нули передачи TZ (лев. / прав.)"
        value={prediction ? `${leftTzCount} / ${rightTzCount}` : '—'}
      />
    </section>
  );

  const geometryControls = (
    <div className="row-wrap" style={{ gap: 8 }}>
      <div className="segmented" role="group" aria-label="Проекция 3D-камеры">
        <button
          type="button"
          className={`segmented-btn${projectionMode === 'perspective' ? ' active' : ''}`}
          onClick={() => setProjectionMode('perspective')}
        >
          Перспектива
        </button>
        <button
          type="button"
          className={`segmented-btn${projectionMode === 'orthographic' ? ' active' : ''}`}
          onClick={() => setProjectionMode('orthographic')}
        >
          Ортогональная
        </button>
      </div>

      <div className="row-wrap" style={{ gap: 6 }}>
        <span className="muted" style={{ fontSize: 12 }}>
          Масштаб:
        </span>
        <button
          type="button"
          className={`pill${exag === 1 ? ' active' : ''}`}
          onClick={() => setExag(1)}
        >
          1×
        </button>
        <button
          type="button"
          className={`pill${exag === 30 ? ' active' : ''}`}
          onClick={() => setExag(30)}
        >
          30×
        </button>
      </div>
    </div>
  );

  const combinedError = error ?? (configQuery.error instanceof Error ? configQuery.error.message : null);

  return (
    <div className="app-shell is-live-shell">
      <div className="container">
        <AppHeader
          filterId={filterId}
          title={pageTitle}
          subtitle={pageSubtitle}
          verdictStatus={verdictStatus}
          rightSlot={
            <SimulatorToolbar
              models={models}
              isReloading={reloadMutation.isPending}
              onReloadModels={handleReloadModels}
            />
          }
        />

        {combinedError ? <div className="alert-error">{combinedError}</div> : null}

        <div className="live-workspace">
          <SplitPane
            ratio={splitRatio}
            onRatioChange={setSplitRatio}
            left={
              <div className="stack" style={{ gap: 10 }}>
                <div className="card" style={{ padding: 12 }}>
                  <div className="section-header" style={{ marginBottom: 8 }}>
                    <h2>3D-модель фильтра</h2>
                    {geometryControls}
                  </div>
                  <Filter3DViewport
                    compact
                    prediction={prediction}
                    comparePrediction={comparePrediction}
                    isFetching={isFetching}
                  />
                </div>

                <ParameterPanel compact isFetching={isFetching} onRunPredict={runNow} />
              </div>
            }
            right={
              <div className="stack" style={{ gap: 10 }}>
                {kpiCards(true)}

                <section className="card" style={{ padding: 12 }}>
                  <div className="section-header" style={{ marginBottom: 8 }}>
                    <SParamToggleBar
                      visibleS={visibleS}
                      showTz={showTz}
                      onToggleS={toggleSParam}
                      onToggleTz={toggleShowTz}
                      onShowAll={showAllSParams}
                      zoomMode={zoomMode}
                      hasCustomZoom={customXRange !== null}
                      onZoomChange={setZoomMode}
                      onResetCustomZoom={() => setCustomXRange(null)}
                    />
                  </div>

                  <div className="charts-tz-shell">
                    <div className="charts-tz-main">
                      {!configQuery.isLoading && !hasModels ? (
                        <div className="card-deep" style={{ padding: 20, marginBottom: 10 }}>
                          <h3 style={{ margin: '0 0 6px', fontSize: 15 }}>
                            Для этого фильтра пока нет суррогатных моделей
                          </h3>
                          <p className="muted" style={{ margin: '0 0 10px', fontSize: 13, lineHeight: 1.5 }}>
                            3D-модель и параметры геометрии уже активны слева. Чтобы предсказывать S-параметры и
                            нули передачи, добавьте обученную модель в папку{' '}
                            <code className="mono">projects/{filterId}/models/</code> и нажмите «↻ Обновить».
                          </p>
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            disabled={reloadMutation.isPending}
                            onClick={handleReloadModels}
                          >
                            {reloadMutation.isPending ? '↻ Проверяем…' : '↻ Проверить models/'}
                          </button>
                        </div>
                      ) : null}
                      <div className={isFetching ? 'charts-dimmed' : undefined}>
                        <SParamCharts
                          compact
                          prediction={prediction}
                          comparePrediction={comparePrediction}
                        />
                      </div>
                      {isFetching ? (
                        <div className="charts-fetching-overlay" aria-hidden="true">
                          <div className="charts-fetching-pill">
                            <span className="charts-fetching-spinner" />
                            <span>Расчёт…</span>
                          </div>
                        </div>
                      ) : null}
                    </div>

                    {!tzDrawerOpen ? (
                      <button
                        type="button"
                        className="tz-collapsed-rail"
                        onClick={() => setTzDrawerOpen(true)}
                        title="Открыть панель нулей передачи (TZ)"
                        aria-label="Открыть панель нулей передачи (TZ)"
                      >
                        <span className="tz-rail-arrow" aria-hidden="true">
                          ◀
                        </span>
                        <span className="tz-rail-label">TZ</span>
                        <span className="tz-rail-badge mono">
                          {prediction ? `${leftTzCount}/${rightTzCount}` : '—'}
                        </span>
                      </button>
                    ) : (
                      <div className="tz-drawer-open">
                        <TransmissionZerosPanel
                          prediction={prediction}
                          comparePrediction={comparePrediction}
                          onClose={() => setTzDrawerOpen(false)}
                        />
                      </div>
                    )}
                  </div>
                </section>
              </div>
            }
          />
        </div>
      </div>
    </div>
  );
}
