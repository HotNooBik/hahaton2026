import { memo, useEffect, useMemo, useRef } from 'react';
import { useSearchParams } from 'react-router';

import { predictionCache } from '@/api/predictionCache';
import { useAppConfig, useModelsPolling, useReloadModels } from '@/api/queries';
import { AppHeader } from '@/components/layout/AppHeader';
import { KpiCard } from '@/components/ui/KpiCard';
import { SParamToggleBar } from '@/components/ui/SParamToggleBar';
import { SplitPane } from '@/components/ui/SplitPane';
import { formatDeltaUm } from '@/domain/formatting';
import { useLoadingToast } from '@/hooks/useLoadingToast';
import { useSimulatorStore } from '@/store/simulatorStore';
import { useToastStore } from '@/store/toastStore';

import { Filter2DProjections } from './components/Filter2DProjections';
import { Filter3DViewport } from './components/Filter3DViewport';
import { ParameterPanel } from './components/ParameterPanel';
import { SimulatorToolbar } from './components/SimulatorToolbar';
import { SParamCharts } from './components/SParamCharts';
import { TransmissionZerosPanel } from './components/TransmissionZerosPanel';
import { useLivePrediction } from './hooks/useLivePrediction';

const ActiveParamKpi = memo(function ActiveParamKpi({ compact }: { compact: boolean }) {
  const initialized = useSimulatorStore((s) => s.initialized);
  const activeParam = useSimulatorStore((s) => s.activeParam);
  const val = useSimulatorStore((s) => s.params[activeParam] ?? 0);
  const baseVal = useSimulatorStore((s) => s.base[activeParam] ?? 0);
  const deltaMm = val - baseVal;

  return (
    <KpiCard
      compact={compact}
      label="Активный элемент"
      valueStyle={{ fontSize: compact ? 12 : 13 }}
      value={initialized ? `${activeParam}: ${val.toFixed(4)} мм (${formatDeltaUm(deltaMm)})` : '—'}
    />
  );
});

export default function SimulatorPage() {
  const [searchParams] = useSearchParams();
  const configQuery = useAppConfig();
  const modelsQuery = useModelsPolling(true);
  const reloadMutation = useReloadModels();

  const initialized = useSimulatorStore((s) => s.initialized);
  const layoutMode = useSimulatorStore((s) => s.layoutMode);
  const splitRatio = useSimulatorStore((s) => s.splitRatio);
  const geometryTab = useSimulatorStore((s) => s.geometryTab);
  const exag = useSimulatorStore((s) => s.exag);
  const xray = useSimulatorStore((s) => s.xray);
  const selectedModelId = useSimulatorStore((s) => s.selectedModelId);
  const compareModelId = useSimulatorStore((s) => s.compareModelId);
  const visibleS = useSimulatorStore((s) => s.visibleS);
  const showTz = useSimulatorStore((s) => s.showTz);
  const zoomMode = useSimulatorStore((s) => s.zoomMode);
  const customXRange = useSimulatorStore((s) => s.customXRange);

  const initFromConfig = useSimulatorStore((s) => s.initFromConfig);
  const setSplitRatio = useSimulatorStore((s) => s.setSplitRatio);
  const setGeometryTab = useSimulatorStore((s) => s.setGeometryTab);
  const setExag = useSimulatorStore((s) => s.setExag);
  const setXray = useSimulatorStore((s) => s.setXray);
  const setSelectedModelId = useSimulatorStore((s) => s.setSelectedModelId);
  const setCompareModelId = useSimulatorStore((s) => s.setCompareModelId);
  const setModelVersions = useSimulatorStore((s) => s.setModelVersions);
  const toggleSParam = useSimulatorStore((s) => s.toggleSParam);
  const toggleShowTz = useSimulatorStore((s) => s.toggleShowTz);
  const showAllSParams = useSimulatorStore((s) => s.showAllSParams);
  const setZoomMode = useSimulatorStore((s) => s.setZoomMode);
  const setCustomXRange = useSimulatorStore((s) => s.setCustomXRange);

  const searchKey = searchParams.toString();
  const lastAppliedSearchRef = useRef<string | null>(null);

  useEffect(() => {
    if (!configQuery.data) return;
    if (lastAppliedSearchRef.current !== searchKey || !initialized) {
      lastAppliedSearchRef.current = searchKey;
      initFromConfig(configQuery.data, searchParams);
    }
  }, [configQuery.data, searchParams, searchKey, initialized, initFromConfig]);

  const models = useMemo(
    () => modelsQuery.data?.models ?? configQuery.data?.models ?? [],
    [modelsQuery.data?.models, configQuery.data?.models],
  );

  const { prediction, comparePrediction, isFetching, error, transport, runNow } = useLivePrediction();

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
  const verdictStatus = activeModel?.verdict?.status ?? 'PENDING';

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
        label="|S₂₁| на 12.73 ГГц"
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
        label="Нули передачи (лев. / прав.)"
        value={
          prediction
            ? `${prediction.transmission_zeros.left.length} / ${prediction.transmission_zeros.right.length}`
            : '—'
        }
      />
      <ActiveParamKpi compact={compact} />
    </section>
  );

  const geometryControls = (
    <div className="row-wrap" style={{ gap: 8 }}>
      <div className="segmented" role="group" aria-label="Вид геометрии">
        <button
          type="button"
          className={`segmented-btn${geometryTab === '3d' ? ' active' : ''}`}
          onClick={() => setGeometryTab('3d')}
        >
          3D-модель
        </button>
        <button
          type="button"
          className={`segmented-btn${geometryTab === '2d' ? ' active' : ''}`}
          onClick={() => setGeometryTab('2d')}
        >
          2D-проекции
        </button>
        <button
          type="button"
          className={`segmented-btn${geometryTab === 'both' ? ' active' : ''}`}
          onClick={() => setGeometryTab('both')}
        >
          3D + 2D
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

      <label className="row-wrap" style={{ fontSize: 12, cursor: 'pointer', color: 'var(--muted)', gap: 5 }}>
        <input type="checkbox" checked={xray} onChange={(e) => setXray(e.target.checked)} />
        Полупрозрачный корпус
      </label>
    </div>
  );

  const combinedError = error ?? (configQuery.error instanceof Error ? configQuery.error.message : null);

  return (
    <div className={`app-shell${layoutMode === 'live' ? ' is-live-shell' : ''}`}>
      <div className="container">
        <AppHeader
          title="Суррогатный 3D/2D-симулятор 12-резонаторного СВЧ-фильтра (Кейс 01)"
          subtitle="Ku-диапазон 12.628–12.833 ГГц (2001 точка, f₀ = 12.73 ГГц) · 17 геометрических параметров (±0.05 мм)"
          verdictStatus={verdictStatus}
          modelName={activeModel?.display_name ?? null}
          rightSlot={
            <SimulatorToolbar
              models={models}
              isReloading={reloadMutation.isPending}
              transport={transport}
              onReloadModels={handleReloadModels}
            />
          }
        />

        {combinedError ? <div className="alert-error">{combinedError}</div> : null}

        {layoutMode === 'overview' ? (
          <>
            {kpiCards(false)}

            <div className="overview-top-grid">
              <div className="card">
                <div className="section-header">
                  <h2>Геометрия U-образного волноводного фильтра (сечение 8 × 16 мм)</h2>
                  {geometryControls}
                </div>

                <div className="stack" style={{ gap: 12 }}>
                  {geometryTab === '3d' || geometryTab === 'both' ? (
                    <Filter3DViewport prediction={prediction} />
                  ) : null}
                  {geometryTab === '2d' || geometryTab === 'both' ? <Filter2DProjections /> : null}
                </div>
              </div>

              <ParameterPanel isFetching={isFetching} onRunPredict={runNow} />
            </div>

            <section className="card">
              <div className="section-header">
                <h2>Частотные характеристики и нули передачи (инференс суррогата)</h2>
                <div style={{ flex: '1 1 540px', maxWidth: '100%' }}>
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
              </div>

              <div className="charts-with-tz">
                <SParamCharts prediction={prediction} comparePrediction={comparePrediction} />
                <TransmissionZerosPanel prediction={prediction} comparePrediction={comparePrediction} />
              </div>
            </section>
          </>
        ) : (
          <div className="live-workspace">
            <SplitPane
              ratio={splitRatio}
              onRatioChange={setSplitRatio}
              left={
                <div className="stack" style={{ gap: 10 }}>
                  <div className="card" style={{ padding: 12 }}>
                    <div className="section-header" style={{ marginBottom: 8 }}>
                      <h2>3D/2D модель фильтра</h2>
                      {geometryControls}
                    </div>
                    {geometryTab === '2d' ? (
                      <Filter2DProjections />
                    ) : (
                      <div className="stack" style={{ gap: 10 }}>
                        <Filter3DViewport compact prediction={prediction} />
                        {geometryTab === 'both' ? <Filter2DProjections /> : null}
                      </div>
                    )}
                  </div>

                  <ParameterPanel compact isFetching={isFetching} onRunPredict={runNow} />
                </div>
              }
              right={
                <div className="stack" style={{ gap: 10 }}>
                  {kpiCards(true)}

                  <section className="card" style={{ padding: 12 }}>
                    <div className="section-header" style={{ marginBottom: 8 }}>
                      <h2>Частотные характеристики (живой расчёт)</h2>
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

                    <div className="charts-with-tz">
                      <SParamCharts compact prediction={prediction} comparePrediction={comparePrediction} />
                      <TransmissionZerosPanel prediction={prediction} comparePrediction={comparePrediction} />
                    </div>
                  </section>
                </div>
              }
            />
          </div>
        )}
      </div>
    </div>
  );
}
