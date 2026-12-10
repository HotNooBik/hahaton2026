import { useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router';

import { api } from '@/api/endpoints';
import { useEvalSampleDetail, useInfiniteEvalSamples } from '@/api/queries';
import type {
  ErrorHistogramSet,
  EvalJobStatus,
  EvalSampleSortBy,
  FoldSummary,
  ParameterMeta,
  SortDir,
} from '@/api/types';
import { Badge } from '@/components/ui/Badge';
import { SParamToggleBar } from '@/components/ui/SParamToggleBar';
import { deltaCssClass, formatDeltaUm } from '@/domain/formatting';
import type { SParamKey, VisibleSParams, ZoomMode } from '@/domain/sparamMetrics';
import { useLoadingToast } from '@/hooks/useLoadingToast';
import { useToastStore } from '@/store/toastStore';

import { SampleComparisonCharts } from './SampleComparisonCharts';

interface SampleExplorerProps {
  filterId: string;
  folds: FoldSummary[];
  activeFold: FoldSummary | null;
  onSelectFold: (foldId: string) => void;
  onDeleteFold: (fold: FoldSummary) => void;
  isDeletingFold: boolean;
  runningJob: EvalJobStatus | null;
  jobPct: number;
  selectedModelId: string | null;
  modelsCount: number;
  isModelEvaluatedOnFold: boolean;
  isEvaluating: boolean;
  onEvaluateSelected: () => void;
  onEvaluateAll: () => void;
  onOpenCreateFold: () => void;
  paramMetas: ParameterMeta[];
  fGhz: number[];
  onHistogramsChange: (histograms: ErrorHistogramSet | null) => void;
}

interface FilterDraft {
  q: string;
  sseMin: string;
  sseMax: string;
  maeMin: string;
  maeMax: string;
  targetDbMin: string;
  tzMismatchMin: string;
  tzCountDiffOnly: boolean;
}

interface AppliedFilters {
  q: string;
  sseMin: number | null;
  sseMax: number | null;
  maeMin: number | null;
  maeMax: number | null;
  targetDbMin: number | null;
  tzMismatchMin: number | null;
  tzCountDiffOnly: boolean;
}

const EMPTY_DRAFT: FilterDraft = {
  q: '',
  sseMin: '',
  sseMax: '',
  maeMin: '',
  maeMax: '',
  targetDbMin: '',
  tzMismatchMin: '',
  tzCountDiffOnly: false,
};

const EMPTY_APPLIED: AppliedFilters = {
  q: '',
  sseMin: null,
  sseMax: null,
  maeMin: null,
  maeMax: null,
  targetDbMin: null,
  tzMismatchMin: null,
  tzCountDiffOnly: false,
};

const DEFAULT_SORT_DIR: Record<EvalSampleSortBy, SortDir> = {
  sse: 'asc',
  mae_mag: 'asc',
  target_freq_db_diff: 'desc',
  passband_max_db_diff: 'desc',
  tz_mismatch_mhz: 'desc',
  tz_count_diff: 'desc',
  sample_id: 'asc',
  filename: 'asc',
  s21_f0_db: 'asc',
  max_sigma_max: 'desc',
  tz_total_count: 'desc',
};

const GT_ONLY_SORTS = new Set<EvalSampleSortBy>([
  'sse',
  'mae_mag',
  'target_freq_db_diff',
  'passband_max_db_diff',
  'tz_mismatch_mhz',
  'tz_count_diff',
]);

function FilterFunnelIcon() {
  return (
    <svg
      width="15"
      height="15"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3" />
    </svg>
  );
}

function parseOptionalNumber(raw: string): number | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const n = Number(trimmed);
  return Number.isFinite(n) ? n : null;
}

function toAppliedFilters(draft: FilterDraft): AppliedFilters {
  return {
    q: draft.q.trim(),
    sseMin: parseOptionalNumber(draft.sseMin),
    sseMax: parseOptionalNumber(draft.sseMax),
    maeMin: parseOptionalNumber(draft.maeMin),
    maeMax: parseOptionalNumber(draft.maeMax),
    targetDbMin: parseOptionalNumber(draft.targetDbMin),
    tzMismatchMin: parseOptionalNumber(draft.tzMismatchMin),
    tzCountDiffOnly: draft.tzCountDiffOnly,
  };
}

export function SampleExplorer({
  filterId,
  folds,
  activeFold,
  onSelectFold,
  onDeleteFold,
  isDeletingFold,
  runningJob,
  jobPct,
  selectedModelId,
  modelsCount,
  isModelEvaluatedOnFold,
  isEvaluating,
  onEvaluateSelected,
  onEvaluateAll,
  onOpenCreateFold,
  paramMetas,
  fGhz,
  onHistogramsChange,
}: SampleExplorerProps) {
  const activeFoldId = activeFold?.fold_id ?? '';
  const hasGroundTruth = activeFold?.has_ground_truth !== false;

  const [sortBy, setSortBy] = useState<EvalSampleSortBy>('sse');
  const [sortDir, setSortDir] = useState<SortDir>('asc');
  const [showFilters, setShowFilters] = useState(false);
  const [confirmDeleteFoldId, setConfirmDeleteFoldId] = useState<string | null>(null);
  const [isExportingResults, setIsExportingResults] = useState(false);

  const [draft, setDraft] = useState<FilterDraft>(EMPTY_DRAFT);
  const [applied, setApplied] = useState<AppliedFilters>(EMPTY_APPLIED);

  const [pickedSample, setPickedSample] = useState<{
    modelId: string | null;
    foldId: string;
    sampleId: number;
  } | null>(null);

  const [visibleS, setVisibleS] = useState<VisibleSParams>({ s21: true, s11: true, s22: true });
  const [showTz, setShowTz] = useState(true);
  const [zoomMode, setZoomMode] = useState<ZoomMode>('passband');
  const [customXRange, setCustomXRange] = useState<[number, number] | null>(null);
  const [showSampleParams, setShowSampleParams] = useState(false);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setApplied(toAppliedFilters(draft));
    }, 240);
    return () => window.clearTimeout(timer);
  }, [draft]);

  const effectiveSortBy: EvalSampleSortBy =
    !hasGroundTruth && GT_ONLY_SORTS.has(sortBy) ? 'sample_id' : sortBy;
  const effectiveSortDir: SortDir =
    !hasGroundTruth && GT_ONLY_SORTS.has(sortBy) ? 'asc' : sortDir;

  const canQuerySamples = Boolean(activeFold && selectedModelId && isModelEvaluatedOnFold);

  const samplesInfiniteQuery = useInfiniteEvalSamples(
    {
      filterId,
      modelId: selectedModelId,
      foldId: activeFoldId,
      category: 'all',
      limit: 50,
      q: applied.q,
      sortBy: effectiveSortBy,
      sortDir: effectiveSortDir,
      sseMin: hasGroundTruth ? applied.sseMin : null,
      sseMax: hasGroundTruth ? applied.sseMax : null,
      maeMin: hasGroundTruth ? applied.maeMin : null,
      maeMax: hasGroundTruth ? applied.maeMax : null,
      targetDbMin: hasGroundTruth ? applied.targetDbMin : null,
      tzMismatchMin: hasGroundTruth ? applied.tzMismatchMin : null,
      tzCountDiffOnly: hasGroundTruth ? applied.tzCountDiffOnly : false,
    },
    canQuerySamples,
  );

  const firstPage = samplesInfiniteQuery.data?.pages[0];
  const rawHist = firstPage?.histograms;
  const firstPageHistograms = useMemo<ErrorHistogramSet | null>(
    () => (rawHist && Object.keys(rawHist).length > 0 ? rawHist : null),
    [rawHist],
  );

  useEffect(() => {
    onHistogramsChange(firstPageHistograms);
  }, [firstPageHistograms, onHistogramsChange]);

  const items = useMemo(
    () => samplesInfiniteQuery.data?.pages.flatMap((p) => p.items) ?? [],
    [samplesInfiniteQuery.data],
  );

  const totalFiltered = firstPage?.total_filtered ?? items.length;
  const totalInSplit = firstPage?.total_in_split ?? 0;

  const scrollRootRef = useRef<HTMLDivElement | null>(null);
  const sentinelRef = useRef<HTMLDivElement | null>(null);
  const { hasNextPage, isFetchingNextPage, fetchNextPage } = samplesInfiniteQuery;

  useEffect(() => {
    const root = scrollRootRef.current;
    const sentinel = sentinelRef.current;
    if (!root || !sentinel || !hasNextPage || isFetchingNextPage) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        if (entry?.isIntersecting) {
          void fetchNextPage();
        }
      },
      { root, rootMargin: '80px' },
    );
    observer.observe(sentinel);
    return () => observer.disconnect();
  }, [hasNextPage, isFetchingNextPage, fetchNextPage, items.length]);

  const selectedSampleId = useMemo(() => {
    if (items.length === 0) return null;
    if (
      pickedSample &&
      pickedSample.modelId === selectedModelId &&
      pickedSample.foldId === activeFoldId &&
      items.some((x) => x.sample_id === pickedSample.sampleId)
    ) {
      return pickedSample.sampleId;
    }
    return items[0]?.sample_id ?? null;
  }, [items, pickedSample, selectedModelId, activeFoldId]);

  const detailQuery = useEvalSampleDetail(
    filterId,
    canQuerySamples ? selectedSampleId : null,
    selectedModelId,
    activeFoldId,
  );
  const rawDetail = detailQuery.data ?? null;
  const detail = useMemo(() => {
    if (!rawDetail) return null;
    if (rawDetail.f_ghz.length > 0) return rawDetail;
    if (fGhz.length === 0) return null;
    return { ...rawDetail, f_ghz: fGhz };
  }, [rawDetail, fGhz]);

  const isListLoading =
    samplesInfiniteQuery.isFetching && !samplesInfiniteQuery.isFetchingNextPage;

  useLoadingToast(
    'results-samples',
    isListLoading,
    'Загрузка списка примеров…',
    selectedModelId ?? undefined,
  );
  useLoadingToast(
    'results-sample-detail',
    detailQuery.isFetching,
    'Загрузка графиков примера…',
    selectedSampleId !== null ? `id=${selectedSampleId}` : undefined,
  );

  const baseMap = useMemo(() => {
    const map: Record<string, number> = {};
    for (const m of paramMetas) map[m.name] = m.base_mm;
    return map;
  }, [paramMetas]);

  const simulatorHref = useMemo(() => {
    const baseHref = `/filters/${encodeURIComponent(filterId)}`;
    if (!detail) return baseHref;
    const qs = new URLSearchParams();
    if (selectedModelId) qs.set('model_id', selectedModelId);
    for (const [k, v] of Object.entries(detail.params)) {
      qs.set(k, String(v));
    }
    return `${baseHref}?${qs.toString()}`;
  }, [detail, filterId, selectedModelId]);

  const activeFilterCount = useMemo(() => {
    if (!hasGroundTruth) return 0;
    let count = 0;
    if (draft.sseMin.trim()) count++;
    if (draft.sseMax.trim()) count++;
    if (draft.maeMin.trim()) count++;
    if (draft.maeMax.trim()) count++;
    if (draft.targetDbMin.trim()) count++;
    if (draft.tzMismatchMin.trim()) count++;
    if (draft.tzCountDiffOnly) count++;
    return count;
  }, [draft, hasGroundTruth]);

  const hasAnyFilterOrSearch = activeFilterCount > 0 || draft.q.trim() !== '';

  const handleResetFilters = () => {
    setDraft(EMPTY_DRAFT);
    setApplied(EMPTY_APPLIED);
  };

  const handleColumnSort = (col: EvalSampleSortBy) => {
    if (effectiveSortBy === col) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortBy(col);
      setSortDir(DEFAULT_SORT_DIR[col]);
    }
  };

  const renderSortIcon = (col: EvalSampleSortBy) => {
    if (effectiveSortBy !== col) return null;
    return <span className="sort-indicator">{effectiveSortDir === 'asc' ? '▲' : '▼'}</span>;
  };

  const toggleS = (key: SParamKey) => {
    setVisibleS((prev) => {
      const nextVal = !prev[key];
      const count = (Object.values(prev) as boolean[]).filter(Boolean).length;
      if (!nextVal && count <= 1) return prev;
      return { ...prev, [key]: nextVal };
    });
  };

  const handleExportResults = async () => {
    if (!activeFold || !selectedModelId || !isModelEvaluatedOnFold || isExportingResults) return;
    setIsExportingResults(true);
    const toast = useToastStore.getState();
    toast.upsertLoading(
      'results-export-fold',
      'Формирование архива результатов по кейсу…',
      `${activeFold.name} · ${selectedModelId}`,
      120,
    );
    try {
      const { blob, filename } = await api.exportFoldResults(filterId, activeFold.fold_id, selectedModelId);
      const downloadName = filename ?? `${filterId}_${activeFold.fold_id}_${selectedModelId}_predictions.zip`;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = downloadName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      useToastStore.getState().notify('success', 'Результаты предсказаний выгружены', downloadName, 2800);
    } catch (err) {
      useToastStore
        .getState()
        .notify('error', 'Ошибка выгрузки результатов', err instanceof Error ? err.message : undefined);
    } finally {
      useToastStore.getState().clearLoading('results-export-fold');
      setIsExportingResults(false);
    }
  };

  const isConfirmingDelete = Boolean(activeFold && !activeFold.is_builtin && confirmDeleteFoldId === activeFold.fold_id);

  const foldToolbar = (
    <div className="explorer-header-bar">
      <div className="explorer-header-left">
        <h2>{hasGroundTruth ? 'Диагностика по примерам' : 'Предсказания по выборке'}</h2>

        <div className="fold-inline-picker">
          <label className="fold-inline-label" htmlFor="results-fold-select">
            Фолд
          </label>
          <select
            id="results-fold-select"
            className="fold-inline-select mono"
            value={activeFold?.fold_id ?? ''}
            disabled={folds.length === 0}
            onChange={(e) => {
              setConfirmDeleteFoldId(null);
              onSelectFold(e.target.value);
            }}
            title={activeFold ? activeFold.description || activeFold.source_info : undefined}
          >
            {folds.length === 0 ? (
              <option value="">Нет фолдов</option>
            ) : (
              folds.map((f) => (
                <option key={f.fold_id} value={f.fold_id}>
                  {f.name} ({f.n_samples})
                  {f.has_ground_truth === false ? ' · без эталона' : ''}
                </option>
              ))
            )}
          </select>

          {activeFold && !activeFold.is_builtin ? (
            isConfirmingDelete ? (
              <div className="fold-confirm-group">
                <button
                  type="button"
                  className="fold-delete-mini is-danger"
                  disabled={isDeletingFold}
                  onClick={() => {
                    onDeleteFold(activeFold);
                    setConfirmDeleteFoldId(null);
                  }}
                >
                  Удалить
                </button>
                <button
                  type="button"
                  className="fold-delete-mini"
                  onClick={() => setConfirmDeleteFoldId(null)}
                >
                  Отмена
                </button>
              </div>
            ) : (
              <button
                type="button"
                className="fold-delete-mini"
                title={`Удалить фолд «${activeFold.name}»`}
                aria-label={`Удалить фолд ${activeFold.name}`}
                onClick={() => setConfirmDeleteFoldId(activeFold.fold_id)}
              >
                ✕
              </button>
            )
          ) : null}
        </div>

        {canQuerySamples ? (
          <Badge className="mono">
            {totalFiltered !== totalInSplit
              ? `${items.length} из ${totalFiltered} (всего ${totalInSplit})`
              : `${items.length} / ${totalInSplit}`}
          </Badge>
        ) : null}
        {activeFold && !hasGroundTruth ? (
          <Badge className="badge-predicted" title="Эталонные S-параметры отсутствуют — отображаются прогнозы модели">
            только прогноз
          </Badge>
        ) : null}
      </div>

      <div className="explorer-header-actions">
        {activeFold ? (
          <>
            <button
              type="button"
              className="btn btn-sm"
              disabled={isEvaluating || !selectedModelId}
              onClick={onEvaluateSelected}
              title={
                hasGroundTruth
                  ? 'Запустить инференс и пересчитать метрики для выбранной модели'
                  : 'Посчитать S-параметры выбранной моделью для всех примеров фолда'
              }
            >
              {hasGroundTruth ? '▶ Оценить' : '▶ Посчитать'}
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={isEvaluating || modelsCount === 0}
              onClick={onEvaluateAll}
              title="Запустить расчёт для всех моделей этого фильтра"
            >
              ▶▶ Все ({modelsCount})
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!isModelEvaluatedOnFold || !selectedModelId || isEvaluating || isExportingResults}
              onClick={() => void handleExportResults()}
              title={
                !isModelEvaluatedOnFold
                  ? 'Сначала выполните расчёт модели на этом фолде'
                  : 'Выгрузить результаты предсказаний (predictions.npz + sample_id_mapping.csv + отчёт + SHA-256)'
              }
            >
              {isExportingResults ? (
                <>
                  <span className="spinner" /> Результаты…
                </>
              ) : (
                '💾 Экспорт результатов'
              )}
            </button>
          </>
        ) : null}
        <button type="button" className="btn btn-primary btn-sm" onClick={onOpenCreateFold}>
          + Фолд
        </button>
      </div>
    </div>
  );

  const progressBanner = runningJob ? (
    <div className="fold-eval-progress" role="status" aria-live="polite">
      <div className="row-wrap" style={{ justifyContent: 'space-between', fontSize: 12 }}>
        <span>
          <span className="spinner" style={{ marginRight: 6 }} />
          Расчёт <strong className="mono">{runningJob.current_model_id ?? '—'}</strong> · образец{' '}
          <span className="mono">
            {runningJob.current_sample}/{runningJob.total_samples}
          </span>{' '}
          · модель{' '}
          <span className="mono">
            {Math.min(runningJob.completed_models + 1, runningJob.total_models)}/{runningJob.total_models}
          </span>
        </span>
        <span className="mono">{jobPct}%</span>
      </div>
      <div className="fold-progress-track">
        <div className="fold-progress-fill" style={{ width: `${jobPct}%` }} />
      </div>
    </div>
  ) : null;

  if (!activeFold) {
    return (
      <section className="card stack" style={{ gap: 12 }}>
        {foldToolbar}
        {progressBanner}
        <div className="card-deep stack" style={{ padding: 18, gap: 10 }}>
          <p className="muted" style={{ margin: 0, fontSize: 13 }}>
            Для данного фильтра пока нет загруженных фолдов. Загрузите контрольную выборку (`.s2p` / `.npz` с
            эталоном или `geometry.csv` / `inputs.npz` без эталона как в `closed_test`).
          </p>
          <div>
            <button type="button" className="btn btn-primary btn-sm" onClick={onOpenCreateFold}>
              + Создать фолд
            </button>
          </div>
        </div>
      </section>
    );
  }

  if (!isModelEvaluatedOnFold) {
    return (
      <section className="card stack" style={{ gap: 12 }}>
        {foldToolbar}
        {progressBanner}
        <div className="card-deep stack" style={{ padding: 18, gap: 10 }}>
          <h3 style={{ margin: 0, fontSize: 15 }}>
            {hasGroundTruth
              ? `Модель ещё не оценена на фолде «${activeFold.name}» (${activeFold.n_samples} пр.)`
              : `S-параметры ещё не посчитаны на фолде «${activeFold.name}» (${activeFold.n_samples} пр.)`}
          </h3>
          <p className="muted" style={{ margin: 0, fontSize: 13 }}>
            {hasGroundTruth
              ? 'Запустите расчёт метрик и S-параметров для выбранной модели или сразу для всех моделей этого фильтра.'
              : 'Эта выборка содержит только геометрию фильтра без эталонных S-параметров. Модель выполнит инференс и построит графики прогноза и нулей передачи.'}
          </p>
          <div className="row-wrap" style={{ gap: 8 }}>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={isEvaluating || !selectedModelId}
              onClick={onEvaluateSelected}
            >
              {hasGroundTruth ? '▶ Оценить выбранную модель' : '▶ Посчитать S-параметры моделью'}
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={isEvaluating || modelsCount === 0}
              onClick={onEvaluateAll}
            >
              ▶▶ Для всех моделей ({modelsCount})
            </button>
          </div>
        </div>
      </section>
    );
  }

  return (
    <section className="card stack" style={{ gap: 10 }}>
      {foldToolbar}
      {progressBanner}

      <div className="sample-controls-bar" style={{ marginBottom: 0 }}>
        <div className="selector-search-row">
          <div style={{ width: 280, maxWidth: '100%' }}>
            <input
              type="text"
              value={draft.q}
              placeholder={hasGroundTruth ? 'Поиск по sample_id или имени .s2p…' : 'Поиск по ID или sample_id…'}
              onChange={(e) => setDraft((prev) => ({ ...prev, q: e.target.value }))}
            />
          </div>
          {hasGroundTruth ? (
            <button
              type="button"
              className={`filter-icon-btn${showFilters ? ' active' : ''}${activeFilterCount > 0 ? ' has-active' : ''}`}
              aria-label="Фильтры примеров"
              aria-expanded={showFilters}
              title="Фильтры примеров"
              onClick={() => setShowFilters((v) => !v)}
            >
              <FilterFunnelIcon />
              {activeFilterCount > 0 ? (
                <span className="filter-icon-badge mono">{activeFilterCount}</span>
              ) : null}
            </button>
          ) : null}
          {hasAnyFilterOrSearch ? (
            <button type="button" className="btn" onClick={handleResetFilters}>
              Сбросить
            </button>
          ) : null}
        </div>
        <span className="muted" style={{ fontSize: 11.5 }}>
          Клик по заголовку колонки сортирует весь список
        </span>
      </div>

      {hasGroundTruth && showFilters ? (
        <div className="sample-filter-panel" style={{ marginBottom: 0 }}>
          <div className="sample-filter-grid">
            <div className="selector-range-field">
              <span className="selector-field-label">SSE</span>
              <div className="selector-range-inputs">
                <input
                  type="number"
                  step="any"
                  placeholder="от"
                  value={draft.sseMin}
                  onChange={(e) => setDraft((prev) => ({ ...prev, sseMin: e.target.value }))}
                />
                <input
                  type="number"
                  step="any"
                  placeholder="до"
                  value={draft.sseMax}
                  onChange={(e) => setDraft((prev) => ({ ...prev, sseMax: e.target.value }))}
                />
              </div>
            </div>

            <div className="selector-range-field">
              <span className="selector-field-label">MAE |S|</span>
              <div className="selector-range-inputs">
                <input
                  type="number"
                  step="any"
                  placeholder="от"
                  value={draft.maeMin}
                  onChange={(e) => setDraft((prev) => ({ ...prev, maeMin: e.target.value }))}
                />
                <input
                  type="number"
                  step="any"
                  placeholder="до"
                  value={draft.maeMax}
                  onChange={(e) => setDraft((prev) => ({ ...prev, maeMax: e.target.value }))}
                />
              </div>
            </div>

            <label className="selector-range-field">
              <span className="selector-field-label">Δf₀ ≥ (дБ)</span>
              <input
                type="number"
                step="any"
                placeholder="мин. дБ"
                value={draft.targetDbMin}
                onChange={(e) => setDraft((prev) => ({ ...prev, targetDbMin: e.target.value }))}
              />
            </label>

            <label className="selector-range-field">
              <span className="selector-field-label">ΔTZ ≥ (МГц)</span>
              <input
                type="number"
                step="any"
                placeholder="мин. МГц"
                value={draft.tzMismatchMin}
                onChange={(e) => setDraft((prev) => ({ ...prev, tzMismatchMin: e.target.value }))}
              />
            </label>

            <label className="sample-checkbox-label">
              <input
                type="checkbox"
                checked={draft.tzCountDiffOnly}
                onChange={(e) => setDraft((prev) => ({ ...prev, tzCountDiffOnly: e.target.checked }))}
              />
              <span>Δn TZ ≠ 0</span>
            </label>
          </div>
        </div>
      ) : null}

      {samplesInfiniteQuery.error instanceof Error ? (
        <div className="alert-error">{samplesInfiniteQuery.error.message}</div>
      ) : null}

      <div className="stack">
        <div className="sample-table-loading-shell">
          <div
            ref={scrollRootRef}
            className={`table-scroll${isListLoading ? ' is-updating' : ''}`}
            style={{ maxHeight: 300 }}
          >
            <table>
              <thead>
                {hasGroundTruth ? (
                  <tr>
                    <th
                      className={`sortable-th${effectiveSortBy === 'sample_id' ? ' is-sorted' : ''}`}
                      onClick={() => handleColumnSort('sample_id')}
                    >
                      ID{renderSortIcon('sample_id')}
                    </th>
                    <th
                      className={`sortable-th${effectiveSortBy === 'filename' ? ' is-sorted' : ''}`}
                      onClick={() => handleColumnSort('filename')}
                    >
                      Файл{renderSortIcon('filename')}
                    </th>
                    <th
                      className={`sortable-th${effectiveSortBy === 'sse' ? ' is-sorted' : ''}`}
                      onClick={() => handleColumnSort('sse')}
                    >
                      SSE{renderSortIcon('sse')}
                    </th>
                    <th
                      className={`sortable-th${effectiveSortBy === 'mae_mag' ? ' is-sorted' : ''}`}
                      onClick={() => handleColumnSort('mae_mag')}
                    >
                      MAE |S|{renderSortIcon('mae_mag')}
                    </th>
                    <th
                      className={`sortable-th${effectiveSortBy === 'target_freq_db_diff' ? ' is-sorted' : ''}`}
                      onClick={() => handleColumnSort('target_freq_db_diff')}
                    >
                      Δf₀ (дБ){renderSortIcon('target_freq_db_diff')}
                    </th>
                    <th
                      className={`sortable-th${effectiveSortBy === 'passband_max_db_diff' ? ' is-sorted' : ''}`}
                      onClick={() => handleColumnSort('passband_max_db_diff')}
                    >
                      Δполосой (дБ){renderSortIcon('passband_max_db_diff')}
                    </th>
                    <th
                      className={`sortable-th${effectiveSortBy === 'tz_mismatch_mhz' ? ' is-sorted' : ''}`}
                      onClick={() => handleColumnSort('tz_mismatch_mhz')}
                    >
                      ΔTZ (МГц){renderSortIcon('tz_mismatch_mhz')}
                    </th>
                    <th
                      className={`sortable-th${effectiveSortBy === 'tz_count_diff' ? ' is-sorted' : ''}`}
                      onClick={() => handleColumnSort('tz_count_diff')}
                    >
                      Δn TZ{renderSortIcon('tz_count_diff')}
                    </th>
                  </tr>
                ) : (
                  <tr>
                    <th
                      className={`sortable-th${effectiveSortBy === 'sample_id' ? ' is-sorted' : ''}`}
                      onClick={() => handleColumnSort('sample_id')}
                    >
                      #{renderSortIcon('sample_id')}
                    </th>
                    <th
                      className={`sortable-th${effectiveSortBy === 'filename' ? ' is-sorted' : ''}`}
                      onClick={() => handleColumnSort('filename')}
                    >
                      Образец{renderSortIcon('filename')}
                    </th>
                    <th
                      className={`sortable-th${effectiveSortBy === 's21_f0_db' ? ' is-sorted' : ''}`}
                      onClick={() => handleColumnSort('s21_f0_db')}
                    >
                      |S₂₁(f₀)| (дБ){renderSortIcon('s21_f0_db')}
                    </th>
                    <th
                      className={`sortable-th${effectiveSortBy === 'max_sigma_max' ? ' is-sorted' : ''}`}
                      onClick={() => handleColumnSort('max_sigma_max')}
                    >
                      max σ_max{renderSortIcon('max_sigma_max')}
                    </th>
                    <th
                      className={`sortable-th${effectiveSortBy === 'tz_total_count' ? ' is-sorted' : ''}`}
                      onClick={() => handleColumnSort('tz_total_count')}
                    >
                      TZ (л / п){renderSortIcon('tz_total_count')}
                    </th>
                  </tr>
                )}
              </thead>
              <tbody>
                {items.length === 0 && !samplesInfiniteQuery.isFetching ? (
                  <tr>
                    <td colSpan={hasGroundTruth ? 8 : 5} className="muted" style={{ textAlign: 'center', padding: 20 }}>
                      Нет примеров по заданным фильтрам
                    </td>
                  </tr>
                ) : (
                  items.map((item) => {
                    const isSel = item.sample_id === selectedSampleId;
                    if (!hasGroundTruth) {
                      return (
                        <tr
                          key={item.sample_id}
                          className={`clickable${isSel ? ' selected-row' : ''}`}
                          onClick={() =>
                            setPickedSample({
                              modelId: selectedModelId,
                              foldId: activeFoldId,
                              sampleId: item.sample_id,
                            })
                          }
                        >
                          <td className="mono">{item.sample_id}</td>
                          <td className="mono" title={item.full_path}>
                            {item.filename}
                          </td>
                          <td className="mono">
                            {item.s21_f0_db !== null && item.s21_f0_db !== undefined
                              ? item.s21_f0_db.toFixed(3)
                              : '—'}
                          </td>
                          <td className="mono">
                            {item.max_sigma_max !== null && item.max_sigma_max !== undefined
                              ? item.max_sigma_max.toFixed(4)
                              : '—'}
                          </td>
                          <td className="mono">
                            {item.tz_left_count ?? 0} / {item.tz_right_count ?? 0}
                          </td>
                        </tr>
                      );
                    }
                    const tzTxt = item.tz_mismatch_mhz === null ? '—' : item.tz_mismatch_mhz.toFixed(2);
                    return (
                      <tr
                        key={item.sample_id}
                        className={`clickable${isSel ? ' selected-row' : ''}`}
                        onClick={() =>
                          setPickedSample({
                            modelId: selectedModelId,
                            foldId: activeFoldId,
                            sampleId: item.sample_id,
                          })
                        }
                      >
                        <td className="mono">{item.sample_id}</td>
                        <td className="mono" title={item.full_path}>
                          {item.filename}
                        </td>
                        <td className="mono">{item.sse !== null ? item.sse.toFixed(3) : '—'}</td>
                        <td className="mono">{item.mae_mag !== null ? item.mae_mag.toFixed(5) : '—'}</td>
                        <td className="mono">
                          {item.target_freq_db_diff !== null ? item.target_freq_db_diff.toFixed(3) : '—'}
                        </td>
                        <td className="mono">
                          {item.passband_max_db_diff !== null ? item.passband_max_db_diff.toFixed(3) : '—'}
                        </td>
                        <td className="mono">{tzTxt}</td>
                        <td className="mono">{item.tz_count_diff ?? '—'}</td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>

            {isFetchingNextPage ? (
              <div className="sample-infinite-status">
                <span className="spinner" />
                <span>Загрузка следующих примеров…</span>
              </div>
            ) : hasNextPage ? (
              <div className="sample-infinite-status">Прокрутите ниже для подгрузки ещё…</div>
            ) : items.length > 0 ? (
              <div className="sample-infinite-status">Загружены все {items.length} примеров</div>
            ) : null}

            <div ref={sentinelRef} className="sample-infinite-sentinel" />
          </div>

          {isListLoading ? (
            <div className="sample-table-spinner-overlay" aria-live="polite">
              <span className="spinner-lg" />
              <span className="sample-chart-spinner-text">Обновление списка примеров…</span>
            </div>
          ) : null}
        </div>

        <div className="card-deep stack">
          <div className="section-header" style={{ marginBottom: 4 }}>
            <div>
              <h2>
                {detail
                  ? detail.has_ground_truth === false
                    ? `Образец ${detail.filename} · #${detail.sample_id}`
                    : `Пример val_id=${detail.sample_id} · датасет #${detail.dataset_idx}`
                  : 'Выберите пример в таблице выше'}
              </h2>
              {detail ? (
                <div className="muted mono" style={{ fontSize: 11.5 }}>
                  {detail.has_ground_truth === false
                    ? [
                        detail.metrics.s21_f0_db !== null && detail.metrics.s21_f0_db !== undefined
                          ? `|S₂₁(f₀)| = ${detail.metrics.s21_f0_db.toFixed(3)} дБ`
                          : null,
                        detail.metrics.max_sigma_max !== null && detail.metrics.max_sigma_max !== undefined
                          ? `max σ_max = ${detail.metrics.max_sigma_max.toFixed(4)}`
                          : null,
                      ]
                        .filter(Boolean)
                        .join(' · ') || detail.filename
                    : detail.filename}
                </div>
              ) : null}
            </div>
            <div className="row-wrap" style={{ gap: 8 }}>
              {detail ? (
                <button
                  type="button"
                  className={`btn btn-sm${showSampleParams ? ' is-active-toggle' : ''}`}
                  aria-expanded={showSampleParams}
                  onClick={() => setShowSampleParams((v) => !v)}
                >
                  {showSampleParams ? '▾ Скрыть параметры фильтра' : '▸ Показать параметры фильтра'}
                </button>
              ) : null}
              <Link to={simulatorHref} className="btn btn-primary btn-sm">
                Открыть в 3D-симуляторе →
              </Link>
            </div>
          </div>

          {detail && showSampleParams ? (
            <div className="card sample-params-panel">
              <div className="table-scroll" style={{ maxHeight: 260 }}>
                <table>
                  <thead>
                    <tr>
                      <th>Параметр</th>
                      <th>Значение (мм)</th>
                      <th>Δ от базового (мкм)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(detail.params).map(([name, val]) => {
                      const baseVal = baseMap[name];
                      const dMm = baseVal !== undefined ? val - baseVal : 0;
                      return (
                        <tr key={name}>
                          <td className="mono">{name}</td>
                          <td className="mono">{val.toFixed(6)}</td>
                          <td className={`mono ${deltaCssClass(dMm)}`}>{formatDeltaUm(dMm)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          ) : null}

          <SParamToggleBar
            visibleS={visibleS}
            showTz={showTz}
            onToggleS={toggleS}
            onToggleTz={() => setShowTz((v) => !v)}
            onShowAll={() => {
              setVisibleS({ s21: true, s11: true, s22: true });
              setShowTz(true);
            }}
            zoomMode={zoomMode}
            hasCustomZoom={customXRange !== null}
            onZoomChange={(m) => {
              setZoomMode(m);
              setCustomXRange(null);
            }}
            onResetCustomZoom={() => setCustomXRange(null)}
            tzLabel="TZ-маркеры"
          />

          <div className="sample-charts-loading-shell">
            {detail ? (
              <div className={detailQuery.isFetching ? 'is-updating' : undefined}>
                <SampleComparisonCharts
                  detail={detail}
                  visibleS={visibleS}
                  showTz={showTz}
                  zoomMode={zoomMode}
                  customXRange={customXRange}
                  onUserZoom={(min, max) => setCustomXRange([min, max])}
                  onResetZoom={() => {
                    setZoomMode('full');
                    setCustomXRange(null);
                  }}
                />
              </div>
            ) : (
              <div className="skeleton" style={{ height: 420 }} />
            )}

            {detailQuery.isFetching ? (
              <div className="sample-chart-spinner-overlay" aria-live="polite">
                <span className="spinner-lg" />
                <span className="sample-chart-spinner-text">Загрузка графиков примера…</span>
              </div>
            ) : null}
          </div>
        </div>
      </div>
    </section>
  );
}
