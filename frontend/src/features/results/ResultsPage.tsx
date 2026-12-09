import { Suspense, lazy, useEffect, useRef, useState } from 'react';

import { useAppConfig, useModelsPolling, useReloadModels, useTrainingSummary } from '@/api/queries';
import type { Histogram } from '@/api/types';
import { AppHeader } from '@/components/layout/AppHeader';
import { ErrorBoundary } from '@/components/layout/ErrorBoundary';
import { KpiCard } from '@/components/ui/KpiCard';
import { pickFirstBenchmark } from '@/domain/formatting';

import { ErrorHistogramChart } from './components/ErrorHistogramChart';
import { LeaderboardTable } from './components/LeaderboardTable';
import { SampleExplorer } from './components/SampleExplorer';
import { SvdAuditTable } from './components/SvdAuditTable';
import { TrainingCurvesChart } from './components/TrainingCurvesChart';

const ModelCardView = lazy(() => import('./components/ModelCardView'));

export default function ResultsPage() {
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);
  const [histograms, setHistograms] = useState<{ sse: Histogram; mae_mag: Histogram } | null>(null);

  const configQuery = useAppConfig();
  const modelsQuery = useModelsPolling(true);
  const reloadMutation = useReloadModels();

  const effectiveSelectedModelId =
    selectedModelId !== null &&
    (!modelsQuery.data || modelsQuery.data.models.some((m) => m.model_id === selectedModelId))
      ? selectedModelId
      : null;

  const summaryQuery = useTrainingSummary(effectiveSelectedModelId);

  const summary = summaryQuery.data;
  const activeModelId = effectiveSelectedModelId ?? summary?.selected_model_id ?? null;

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

  const sel = summary?.selected_model ?? null;
  const phys = summary?.physics_checks ?? {};
  const verdict = summary?.verdict ?? { status: 'PENDING', reason: '' };
  const bench = pickFirstBenchmark(sel);

  const trainTimeStr =
    sel?.train_time_sec !== null && sel?.train_time_sec !== undefined ? `${sel.train_time_sec.toFixed(1)} с` : '—';
  const benchStr = bench ? `${bench.batch1_ms.toFixed(3)} мс (${bench.device})` : '—';
  const physStr =
    phys.nan_inf_count !== undefined && phys.max_sigma_max_pred !== undefined
      ? `${phys.nan_inf_count} · ${phys.max_sigma_max_pred.toFixed(4)}`
      : '—';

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
          title="Результаты обучения и разбор предсказаний выборки (Кейс 01)"
          subtitle={verdict.reason || sel?.description || 'Загрузка сводки обучения и диагностики…'}
          verdictStatus={verdict.status}
        />

        {errorMsg ? <div className="alert-error">{errorMsg}</div> : null}

        <section className="kpi-grid">
          <KpiCard
            label="Выбранная модель"
            value={sel ? `${sel.display_name} (${sel.author})` : '—'}
            valueStyle={{ fontSize: 14 }}
          />
          <KpiCard
            label="Комплексный R² (fold_0 val)"
            value={sel?.val_r2 !== null && sel?.val_r2 !== undefined ? sel.val_r2.toFixed(6) : '—'}
          />
          <KpiCard
            label="Magnitude MAE"
            value={
              sel?.val_magnitude_mae !== null && sel?.val_magnitude_mae !== undefined
                ? sel.val_magnitude_mae.toFixed(5)
                : '—'
            }
          />
          <KpiCard
            label="Обучение · Инференс b=1"
            value={`${trainTimeStr} · ${benchStr}`}
            valueStyle={{ fontSize: 13.5 }}
          />
          <KpiCard label="NaN/Inf · max σ_max" value={physStr} valueStyle={{ fontSize: 13.5 }} />
        </section>

        <LeaderboardTable
          models={summary?.models ?? []}
          selectedModel={sel}
          selectedModelId={activeModelId}
          onSelectModel={(mid) => setSelectedModelId(mid)}
          onReloadModels={() => reloadMutation.mutate()}
          isReloading={reloadMutation.isPending}
        />

        <section className="card">
          <details open>
            <summary style={{ cursor: 'pointer', fontWeight: 600, fontSize: 14 }}>
              Карточка выбранной модели: архитектура, принятые решения и выводы (<code>MODEL_CARD.md</code>)
            </summary>
            <ErrorBoundary fallbackTitle="Ошибка отображения MODEL_CARD.md">
              <Suspense fallback={<div className="skeleton" style={{ height: 180, marginTop: 10 }} />}>
                <ModelCardView markdown={summary?.model_card_md ?? null} />
              </Suspense>
            </ErrorBoundary>
          </details>
        </section>

        <div className="grid-2">
          <TrainingCurvesChart
            histories={summary?.histories ?? {}}
            selectedModelId={activeModelId}
          />
          <ErrorHistogramChart histograms={histograms} />
        </div>

        <SvdAuditTable svdAudit={summary?.svd_audit ?? null} />

        <SampleExplorer
          selectedModelId={activeModelId}
          allowTestEval={configQuery.data?.allow_test_eval ?? false}
          paramMetas={configQuery.data?.parameters ?? []}
          onHistogramsChange={setHistograms}
        />
      </div>
    </div>
  );
}
