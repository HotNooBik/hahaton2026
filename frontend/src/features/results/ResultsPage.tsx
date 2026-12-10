import { useEffect, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { Link, useParams } from 'react-router';

import {
  queryKeys,
  useAppConfig,
  useDeleteFold,
  useEvalJob,
  useEvaluateFold,
  useFolds,
  useModelsPolling,
  useReloadModels,
  useSetFavoriteModel,
  useTrainingSummary,
} from '@/api/queries';
import { api, DEFAULT_FILTER_ID } from '@/api/endpoints';
import type { ErrorHistogramSet, FoldSummary } from '@/api/types';
import { AppHeader } from '@/components/layout/AppHeader';
import { ModelSelectorModal } from '@/components/models/ModelSelectorModal';
import { Badge } from '@/components/ui/Badge';
import {
  formatFilterHeaderSubtitle,
  formatHardwareLabel,
  pickFirstBenchmark,
  verdictBadgeClass,
} from '@/domain/formatting';
import { useLoadingToast } from '@/hooks/useLoadingToast';
import { useToastStore } from '@/store/toastStore';

import { CreateFoldModal, type PostCreateEvalMode } from './components/CreateFoldModal';
import { ModelAnalyticsModal } from './components/ModelAnalyticsModal';
import { ModelCardModal } from './components/ModelCardModal';
import { SampleExplorer } from './components/SampleExplorer';
import './results.css';

export default function ResultsPage() {
  const { filterId: routeFilterId } = useParams();
  const filterId = routeFilterId?.trim() || DEFAULT_FILTER_ID;
  const queryClient = useQueryClient();

  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);
  const [selectedFoldId, setSelectedFoldId] = useState<string | null>(null);
  const [histograms, setHistograms] = useState<ErrorHistogramSet | null>(null);
  const [isSelectorOpen, setIsSelectorOpen] = useState(false);
  const [isCardOpen, setIsCardOpen] = useState(false);
  const [isAnalyticsOpen, setIsAnalyticsOpen] = useState(false);
  const [isCreateFoldOpen, setIsCreateFoldOpen] = useState(false);
  const [isExportingModel, setIsExportingModel] = useState(false);
  const [activeJobState, setActiveJobState] = useState<{ jobId: string; foldId: string } | null>(null);

  const configQuery = useAppConfig(filterId);
  const modelsQuery = useModelsPolling(filterId, true);
  const foldsQuery = useFolds(filterId);
  const reloadMutation = useReloadModels(filterId);
  const favoriteMutation = useSetFavoriteModel(filterId);
  const evaluateMutation = useEvaluateFold(filterId);
  const deleteFoldMutation = useDeleteFold(filterId);

  const effectiveSelectedModelId =
    selectedModelId !== null &&
    (!modelsQuery.data || modelsQuery.data.models.some((m) => m.model_id === selectedModelId))
      ? selectedModelId
      : null;

  const knownFolds = foldsQuery.data?.folds ?? [];
  const effectiveFoldId =
    selectedFoldId !== null && knownFolds.some((f) => f.fold_id === selectedFoldId)
      ? selectedFoldId
      : (foldsQuery.data?.default_fold_id ?? knownFolds[0]?.fold_id ?? null);

  const summaryQuery = useTrainingSummary(filterId, effectiveSelectedModelId, effectiveFoldId);

  const summary = summaryQuery.data;
  const filterSpec = summary?.filter ?? configQuery.data?.filter;
  const folds = summary?.folds ?? knownFolds;
  const activeFold: FoldSummary | null =
    folds.find((f) => f.fold_id === (summary?.active_fold_id ?? effectiveFoldId)) ??
    summary?.active_fold ??
    folds[0] ??
    null;

  const models = summary?.models ?? modelsQuery.data?.models ?? configQuery.data?.models ?? [];
  const activeModelId =
    effectiveSelectedModelId ?? summary?.selected_model_id ?? modelsQuery.data?.best_model_id ?? null;

  const runningServerJob =
    foldsQuery.data?.active_jobs.find((j) => j.status === 'running') ??
    summary?.active_jobs?.find((j) => j.status === 'running') ??
    null;
  const pollJobId = activeJobState?.jobId ?? runningServerJob?.job_id ?? null;
  const pollFoldId = activeJobState?.foldId ?? runningServerJob?.fold_id ?? activeFold?.fold_id ?? null;
  const evalJobQuery = useEvalJob(filterId, pollFoldId, pollJobId);
  const runningJob = evalJobQuery.data?.status === 'running' ? evalJobQuery.data : null;

  const handledJobsRef = useRef<Set<string>>(new Set());
  useEffect(() => {
    const job = evalJobQuery.data;
    if (!job || job.status === 'running') return;
    if (handledJobsRef.current.has(job.job_id)) return;
    handledJobsRef.current.add(job.job_id);

    const toast = useToastStore.getState();
    if (job.status === 'error') {
      const firstErr = Object.values(job.errors)[0] ?? 'Не удалось выполнить расчёт.';
      toast.notify('error', `Ошибка расчёта на фолде «${job.fold_id}»`, firstErr, 4500);
    } else {
      const okCount = Object.keys(job.results).length;
      const errCount = Object.keys(job.errors).length;
      toast.notify(
        errCount > 0 ? 'info' : 'success',
        `Расчёт на фолде «${job.fold_id}» завершён`,
        errCount > 0 ? `Успешно: ${okCount}, ошибок: ${errCount}` : `Обработано моделей: ${okCount}`,
        3500,
      );
    }

    void queryClient.invalidateQueries({ queryKey: queryKeys.folds(filterId) });
    void queryClient.invalidateQueries({ queryKey: ['trainingSummary', filterId] });
    void queryClient.invalidateQueries({ queryKey: ['evalSamplesInfinite'] });
    void queryClient.invalidateQueries({ queryKey: ['evalSample'] });
  }, [evalJobQuery.data, filterId, queryClient]);

  useLoadingToast('results-summary', summaryQuery.isFetching, 'Загрузка сводки модели…', activeModelId ?? undefined);
  useLoadingToast('results-reload', reloadMutation.isPending, 'Пересканирование папки models/…');

  const warmupSeqRef = useRef(0);
  const handleSelectModel = (mid: string) => {
    setSelectedModelId(mid);
    const wSeq = ++warmupSeqRef.current;
    const toastStore = useToastStore.getState();
    toastStore.upsertLoading('results-warmup', 'Загрузка модели в память…', mid, 120);
    void api
      .warmupModel(mid, filterId)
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

  const handleExportModel = async () => {
    if (!activeModelId || isExportingModel) return;
    setIsExportingModel(true);
    const toast = useToastStore.getState();
    toast.upsertLoading('results-export-model', 'Упаковка модели по требованиям кейса…', activeModelId, 120);
    try {
      const { blob, filename } = await api.exportModelBundle(filterId, activeModelId);
      const downloadName = filename ?? `${filterId}_${activeModelId}_case01_model.zip`;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = downloadName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      useToastStore.getState().notify('success', 'Пакет модели выгружен', downloadName, 2800);
    } catch (err) {
      useToastStore
        .getState()
        .notify('error', 'Ошибка выгрузки модели', err instanceof Error ? err.message : undefined);
    } finally {
      useToastStore.getState().clearLoading('results-export-model');
      setIsExportingModel(false);
    }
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

  const triggerFoldEvaluation = (targetFoldId: string, evalMode: 'selected' | 'all') => {
    const body =
      evalMode === 'all'
        ? { all_models: true }
        : { model_ids: activeModelId ? [activeModelId] : null, all_models: false };

    evaluateMutation.mutate(
      { foldId: targetFoldId, body },
      {
        onSuccess: (res) => {
          setActiveJobState({ jobId: res.job.job_id, foldId: res.job.fold_id });
          useToastStore
            .getState()
            .notify(
              'info',
              `Запущен расчёт на фолде «${targetFoldId}»`,
              evalMode === 'all' ? `Моделей: ${res.job.total_models}` : `Модель: ${res.job.model_ids[0] ?? ''}`,
              2400,
            );
        },
        onError: (err) =>
          useToastStore
            .getState()
            .notify('error', 'Не удалось запустить расчёт', err instanceof Error ? err.message : undefined),
      },
    );
  };

  const handleDeleteFold = (fold: FoldSummary) => {
    deleteFoldMutation.mutate(fold.fold_id, {
      onSuccess: () => {
        if (selectedFoldId === fold.fold_id) {
          setSelectedFoldId(null);
        }
        useToastStore.getState().notify('success', `Фолд «${fold.name}» удалён`, undefined, 2400);
      },
      onError: (err) =>
        useToastStore
          .getState()
          .notify('error', 'Ошибка удаления фолда', err instanceof Error ? err.message : undefined),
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

  const hasGroundTruth = activeFold?.has_ground_truth !== false;
  const isModelEvaluatedOnFold = Boolean(
    activeFold &&
      activeModelId &&
      (activeFold.evaluated_model_ids.includes(activeModelId) || sel?.is_evaluated),
  );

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

  const isEvaluating = Boolean(runningJob) || evaluateMutation.isPending;
  const jobPct =
    runningJob && runningJob.total_samples > 0
      ? Math.round(
          ((runningJob.completed_models +
            runningJob.current_sample / Math.max(1, runningJob.total_samples)) /
            Math.max(1, runningJob.total_models)) *
            100,
        )
      : 0;

  const headerTitle = filterSpec?.name
    ? `Суррогатная модель для ${filterSpec.name}`
    : `Суррогатная модель для ${filterId}`;
  const headerSubtitle = formatFilterHeaderSubtitle(filterSpec);

  return (
    <div className="page-with-header">
      <AppHeader filterId={filterId} title={headerTitle} subtitle={headerSubtitle} />

      <div className="app-shell">
        <div className="container">
          {errorMsg ? <div className="alert-error">{errorMsg}</div> : null}

        {!summaryQuery.isLoading && !configQuery.isLoading && models.length === 0 ? (
          <section className="card stack selected-model-card" style={{ padding: 20, gap: 10 }}>
            <h2 style={{ margin: 0, fontSize: 17 }}>Суррогатные модели для этого фильтра пока отсутствуют</h2>
            <p className="muted" style={{ margin: 0, fontSize: 13.5, lineHeight: 1.5 }}>
              Для проекта <span className="mono">{filterId}</span> пока не найдено обученных моделей. Поместите пакет
              модели в <code className="mono">projects/{filterId}/models/</code> и обновите реестр.
            </p>
            <div className="row-wrap" style={{ gap: 8 }}>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={reloadMutation.isPending}
                onClick={handleReloadModels}
              >
                {reloadMutation.isPending ? '↻ Проверяем…' : '↻ Обновить список моделей'}
              </button>
              <button type="button" className="btn btn-sm" onClick={() => setIsCreateFoldOpen(true)}>
                + Создать фолд
              </button>
              <Link to={`/filters/${encodeURIComponent(filterId)}`} className="btn btn-sm">
                ← К 3D-симулятору
              </Link>
            </div>
          </section>
        ) : (
          <>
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
                    <h2 title={sel ? `${sel.display_name} (${sel.model_id} · ${sel.architecture})` : undefined}>
                      {sel ? sel.display_name : '—'}
                    </h2>
                    <Badge className={verdictBadgeClass(verdict.status)} title={verdict.reason || undefined}>
                      {verdict.status}
                    </Badge>
                    {sel ? <Badge>{sel.model_type}</Badge> : null}
                    <span className="selected-model-author">{sel?.author ?? '—'}</span>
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
                    onClick={() => setIsAnalyticsOpen(true)}
                    title="Кривые обучения и распределение ошибок"
                  >
                    📈 Графики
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
                    disabled={!activeModelId || isExportingModel}
                    title="Выгрузить пакет модели (код, веса, сплиты, скрипт запуска, отчёт и SHA-256)"
                    onClick={() => void handleExportModel()}
                  >
                    {isExportingModel ? (
                      <>
                        <span className="spinner" /> Экспорт…
                      </>
                    ) : (
                      '💾 Экспорт модели'
                    )}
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
                {hasGroundTruth ? (
                  <>
                    <div className="selected-metric-cell">
                      <span className="selected-metric-label">
                        R² ({activeFold ? activeFold.name : 'val'})
                      </span>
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
                  </>
                ) : (
                  <>
                    <div className="selected-metric-cell">
                      <span className="selected-metric-label">Режим фолда</span>
                      <span className="selected-metric-value">Прогноз (без эталона S)</span>
                    </div>
                    <div className="selected-metric-cell">
                      <span className="selected-metric-label">Выборка</span>
                      <span className="selected-metric-value mono">
                        {activeFold ? `${activeFold.name} · ${activeFold.n_samples}` : '—'}
                      </span>
                    </div>
                  </>
                )}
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

            <SampleExplorer
              filterId={filterId}
              folds={folds}
              activeFold={activeFold}
              onSelectFold={(fid) => setSelectedFoldId(fid)}
              onDeleteFold={handleDeleteFold}
              isDeletingFold={deleteFoldMutation.isPending}
              runningJob={runningJob}
              jobPct={jobPct}
              selectedModelId={activeModelId}
              modelsCount={models.length}
              isModelEvaluatedOnFold={isModelEvaluatedOnFold}
              isEvaluating={isEvaluating}
              onEvaluateSelected={() => {
                if (activeFold) triggerFoldEvaluation(activeFold.fold_id, 'selected');
              }}
              onEvaluateAll={() => {
                if (activeFold) triggerFoldEvaluation(activeFold.fold_id, 'all');
              }}
              onOpenCreateFold={() => setIsCreateFoldOpen(true)}
              paramMetas={configQuery.data?.parameters ?? []}
              fGhz={configQuery.data?.f_ghz ?? []}
              onHistogramsChange={setHistograms}
            />
          </>
        )}
        </div>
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

      <ModelAnalyticsModal
        isOpen={isAnalyticsOpen}
        modelName={sel?.display_name ?? activeModelId ?? '—'}
        foldName={activeFold?.name ?? null}
        histories={summary?.histories ?? {}}
        errorHistograms={summary?.error_histograms ?? {}}
        fallbackHistograms={histograms}
        selectedModelId={activeModelId}
        onClose={() => setIsAnalyticsOpen(false)}
      />

      <ModelCardModal
        isOpen={isCardOpen}
        modelName={sel?.display_name ?? activeModelId ?? '—'}
        modelId={activeModelId}
        markdown={summary?.model_card_md ?? null}
        isLoading={summaryQuery.isFetching}
        onClose={() => setIsCardOpen(false)}
      />

      <CreateFoldModal
        isOpen={isCreateFoldOpen}
        filterId={filterId}
        hasModels={models.length > 0}
        modelsCount={models.length}
        selectedModelName={sel?.display_name ?? activeModelId}
        onClose={() => setIsCreateFoldOpen(false)}
        onCreated={(fold: FoldSummary, evalMode: PostCreateEvalMode) => {
          setIsCreateFoldOpen(false);
          setSelectedFoldId(fold.fold_id);
          if (evalMode !== 'none' && models.length > 0) {
            triggerFoldEvaluation(fold.fold_id, evalMode);
          }
        }}
      />
    </div>
  );
}
