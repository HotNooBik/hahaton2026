import { useEffect, useRef, useState } from 'react';

import {
  useAppConfig,
  useModelsPolling,
  useReloadModels,
  useSetFavoriteModel,
  useTrainingSummary,
} from '@/api/queries';
import { api } from '@/api/endpoints';
import type { Histogram } from '@/api/types';
import { AppHeader } from '@/components/layout/AppHeader';
import { Badge } from '@/components/ui/Badge';
import { formatHardwareLabel, pickFirstBenchmark, verdictBadgeClass } from '@/domain/formatting';
import { useLoadingToast } from '@/hooks/useLoadingToast';
import { useToastStore } from '@/store/toastStore';

import { ErrorHistogramChart } from './components/ErrorHistogramChart';
import { ModelCardModal } from './components/ModelCardModal';
import { ModelSelectorModal } from '@/components/models/ModelSelectorModal';
import { SampleExplorer } from './components/SampleExplorer';
import { TrainingCurvesChart } from './components/TrainingCurvesChart';
import './results.css';

export default function ResultsPage() {
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);
  const [histograms, setHistograms] = useState<{ sse: Histogram; mae_mag: Histogram } | null>(null);
  const [isSelectorOpen, setIsSelectorOpen] = useState(false);
  const [isCardOpen, setIsCardOpen] = useState(false);
  const [showAnalytics, setShowAnalytics] = useState(false);

  const configQuery = useAppConfig();
  const modelsQuery = useModelsPolling(true);
  const reloadMutation = useReloadModels();
  const favoriteMutation = useSetFavoriteModel();

  const effectiveSelectedModelId =
    selectedModelId !== null &&
    (!modelsQuery.data || modelsQuery.data.models.some((m) => m.model_id === selectedModelId))
      ? selectedModelId
      : null;

  const summaryQuery = useTrainingSummary(effectiveSelectedModelId);

  const summary = summaryQuery.data;
  const models = summary?.models ?? modelsQuery.data?.models ?? configQuery.data?.models ?? [];
  const activeModelId =
    effectiveSelectedModelId ?? summary?.selected_model_id ?? modelsQuery.data?.best_model_id ?? null;

  useLoadingToast('results-summary', summaryQuery.isFetching, 'Загрузка сводки модели…', activeModelId ?? undefined);
  useLoadingToast('results-reload', reloadMutation.isPending, 'Пересканирование папки models/…');

  const warmupSeqRef = useRef(0);
  const handleSelectModel = (mid: string) => {
    setSelectedModelId(mid);
    const wSeq = ++warmupSeqRef.current;
    const toastStore = useToastStore.getState();
    toastStore.upsertLoading('results-warmup', 'Загрузка модели в память…', mid, 120);
    void api
      .warmupModel(mid)
      .then((res) => {
        if (wSeq !== warmupSeqRef.current) return;
        if (!res.already_loaded) {
          useToastStore
            .getState()
            .notify('success', 'Модель готова к расчётам', `${res.model_id} · ${res.warmup_ms.toFixed(0)} мс`, 2000);
        }
      })
      .catch(() => {
        // Ошибки модели отобразит summaryQuery
      })
      .finally(() => {
        if (wSeq === warmupSeqRef.current) {
          useToastStore.getState().clearLoading('results-warmup');
        }
      });
  };

  const handleReloadModels = () => {
    reloadMutation.mutate(undefined, {
      onSuccess: () => useToastStore.getState().notify('success', 'Список моделей обновлён'),
      onError: (err) =>
        useToastStore
          .getState()
          .notify('error', 'Ошибка обновления моделей', err instanceof Error ? err.message : undefined),
    });
  };

  const handleToggleFavorite = (nextFavId: string | null) => {
    favoriteMutation.mutate(nextFavId, {
      onSuccess: (res) => {
        if (res.favorite_model_id) {
          useToastStore
            .getState()
            .notify('success', 'Избранная модель сохранена', `${res.favorite_model_id} · открывается по умолчанию`, 2600);
        } else {
          useToastStore
            .getState()
            .notify('success', 'Избранная модель сброшена', `По умолчанию лучшая по R² (${res.best_model_id})`, 2600);
        }
      },
      onError: (err) =>
        useToastStore
          .getState()
          .notify('error', 'Не удалось обновить избранную модель', err instanceof Error ? err.message : undefined),
    });
  };

  const prevModelsVersionRef = useRef<string | null>(null);
  const refetchSummaryRef = useRef(summaryQuery.refetch);
  useEffect(() => {
    refetchSummaryRef.current = summaryQuery.refetch;
  });

  useEffect(() => {
    const data = modelsQuery.data;
    if (!data) return;
    if (prevModelsVersionRef.current !== null && prevModelsVersionRef.current !== data.version) {
      void refetchSummaryRef.current();
    }
    prevModelsVersionRef.current = data.version;
  }, [modelsQuery.data]);

  const fallbackSelected =
    models.find((m) => m.model_id === activeModelId) ?? models.find((m) => m.is_best) ?? models[0] ?? null;
  const sel = summary?.selected_model ?? fallbackSelected;
  const phys = summary?.physics_checks ?? {};
  const verdict = summary?.verdict ?? sel?.verdict ?? { status: 'PENDING', reason: '' };
  const bench = pickFirstBenchmark(sel);

  const trainTimeStr =
    sel?.train_time_sec !== null && sel?.train_time_sec !== undefined ? `${sel.train_time_sec.toFixed(1)} с` : '—';
  const benchStr = bench ? `${bench.batch1_ms.toFixed(3)} мс (${bench.device})` : '—';
  const physStr =
    phys.nan_inf_count !== undefined && phys.max_sigma_max_pred !== undefined
      ? `${phys.nan_inf_count} · ${phys.max_sigma_max_pred.toFixed(4)}`
      : '—';

  const hardwareLabel = formatHardwareLabel(sel?.hardware);
  const cpuModel = sel?.hardware?.cpu_model;
  const hardwareText =
    cpuModel && hardwareLabel !== cpuModel && !hardwareLabel.includes(cpuModel)
      ? `${hardwareLabel} · ${cpuModel}`
      : hardwareLabel;
  const passbandStr =
    sel?.passband_edge_median_mhz !== null && sel?.passband_edge_median_mhz !== undefined
      ? sel.passband_edge_median_mhz.toFixed(2)
      : '—';
  const tzMismatchStr =
    sel?.tz_median_mismatch_mhz !== null && sel?.tz_median_mismatch_mhz !== undefined
      ? sel.tz_median_mismatch_mhz.toFixed(2)
      : '—';
  const edgeTzStr =
    passbandStr === '—' && tzMismatchStr === '—' ? '—' : `${passbandStr} / ${tzMismatchStr} МГц`;

  const hasModelCard = Boolean(summary?.model_card_md?.trim() || sel?.has_model_card);

  const errorMsg =
    summaryQuery.error instanceof Error
      ? summaryQuery.error.message
      : configQuery.error instanceof Error
        ? configQuery.error.message
        : null;

  return (
    <div className="app-shell">
      <div className="container">
        <AppHeader
          title="Результаты и лидерборд (Кейс 01)"
          subtitle="Сравнение суррогатных моделей и диагностика предсказаний"
        />

        {errorMsg ? <div className="alert-error">{errorMsg}</div> : null}

        <section className="card selected-model-card">
          <div className="selected-model-top">
            <div className="selected-model-info">
              <div className="selected-model-title-row">
                {sel ? (
                  <button
                    type="button"
                    className={`model-star-btn${sel.is_favorite ? ' is-favorite' : ''}`}
                    disabled={favoriteMutation.isPending}
                    aria-pressed={Boolean(sel.is_favorite)}
                    aria-label={
                      sel.is_favorite
                        ? `Убрать ${sel.display_name} из избранного`
                        : `Сделать ${sel.display_name} избранной по умолчанию`
                    }
                    title={
                      sel.is_favorite
                        ? 'Избранная по умолчанию (нажмите, чтобы сбросить)'
                        : 'Сделать избранной моделью по умолчанию'
                    }
                    onClick={() => handleToggleFavorite(sel.is_favorite ? null : sel.model_id)}
                  >
                    <svg
                      width="16"
                      height="16"
                      viewBox="0 0 24 24"
                      fill={sel.is_favorite ? 'currentColor' : 'none'}
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                    >
                      <polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2" />
                    </svg>
                  </button>
                ) : null}
                <h2 title={sel ? `${sel.model_id} · ${sel.architecture}` : undefined}>
                  {sel ? sel.display_name : '—'}
                </h2>
                <Badge className={verdictBadgeClass(verdict.status)} title={verdict.reason || undefined}>
                  {verdict.status}
                </Badge>
                {sel ? <Badge>{sel.model_type}</Badge> : null}
                <span className="muted" style={{ fontSize: 12 }}>
                  {sel?.author ?? '—'}
                </span>
              </div>
            </div>

            <div className="selected-model-actions">
              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={models.length === 0}
                onClick={() => setIsSelectorOpen(true)}
              >
                ⇄ Выбрать модель
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!hasModelCard}
                title={!hasModelCard ? 'MODEL_CARD.md отсутствует для этой модели' : undefined}
                onClick={() => setIsCardOpen(true)}
              >
                📄 Карточка
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={reloadMutation.isPending}
                onClick={handleReloadModels}
                title="Пересканировать папку models/"
              >
                {reloadMutation.isPending ? '↻ …' : '↻'}
              </button>
            </div>
          </div>

          <div className="selected-model-metrics">
            <div className="selected-metric-cell">
              <span className="selected-metric-label">R² (val)</span>
              <span className="selected-metric-value mono">
                {sel?.val_r2 !== null && sel?.val_r2 !== undefined ? sel.val_r2.toFixed(6) : '—'}
              </span>
            </div>
            <div className="selected-metric-cell">
              <span className="selected-metric-label">Mag MAE</span>
              <span className="selected-metric-value mono">
                {sel?.val_magnitude_mae !== null && sel?.val_magnitude_mae !== undefined
                  ? sel.val_magnitude_mae.toFixed(5)
                  : '—'}
              </span>
            </div>
            <div className="selected-metric-cell">
              <span className="selected-metric-label">Δполосы / ΔTZ</span>
              <span className="selected-metric-value mono">{edgeTzStr}</span>
            </div>
            <div className="selected-metric-cell">
              <span className="selected-metric-label">Обуч. · Инф. b=1</span>
              <span className="selected-metric-value mono">
                {trainTimeStr} · {benchStr}
              </span>
            </div>
            <div className="selected-metric-cell">
              <span className="selected-metric-label">NaN/Inf · max σ_max</span>
              <span className="selected-metric-value mono">{physStr}</span>
            </div>
            <div className="selected-metric-cell">
              <span className="selected-metric-label">Устройство</span>
              <span className="selected-metric-value mono" title={hardwareText}>
                {hardwareLabel}
              </span>
            </div>
          </div>
        </section>

        <section className="card results-analytics-collapsible">
          <button
            type="button"
            className="results-analytics-toggle"
            aria-expanded={showAnalytics}
            onClick={() => setShowAnalytics((v) => !v)}
          >
            <span className="results-analytics-arrow" aria-hidden="true">
              {showAnalytics ? '▾' : '▸'}
            </span>
            <span>Кривые обучения и распределение ошибок</span>
            <span className="muted" style={{ fontSize: 11.5, fontWeight: 400, marginLeft: 'auto' }}>
              {showAnalytics ? 'свернуть' : 'показать графики'}
            </span>
          </button>

          {showAnalytics ? (
            <div className="grid-2" style={{ marginTop: 10 }}>
              <TrainingCurvesChart histories={summary?.histories ?? {}} selectedModelId={activeModelId} />
              <ErrorHistogramChart
                errorHistograms={summary?.error_histograms ?? {}}
                fallbackHistograms={histograms}
                selectedModelId={activeModelId}
              />
            </div>
          ) : null}
        </section>

        <SampleExplorer
          selectedModelId={activeModelId}
          allowTestEval={configQuery.data?.allow_test_eval ?? false}
          paramMetas={configQuery.data?.parameters ?? []}
          fGhz={configQuery.data?.f_ghz ?? []}
          onHistogramsChange={setHistograms}
        />
      </div>

      <ModelSelectorModal
        isOpen={isSelectorOpen}
        models={models}
        selectedModelId={activeModelId}
        onSelectModel={handleSelectModel}
        onToggleFavorite={handleToggleFavorite}
        isUpdatingFavorite={favoriteMutation.isPending}
        onClose={() => setIsSelectorOpen(false)}
      />

      <ModelCardModal
        isOpen={isCardOpen}
        modelName={sel?.display_name ?? activeModelId ?? '—'}
        modelId={activeModelId}
        markdown={summary?.model_card_md ?? null}
        isLoading={summaryQuery.isFetching}
        onClose={() => setIsCardOpen(false)}
      />
    </div>
  );
}
