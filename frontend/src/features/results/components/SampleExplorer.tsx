import { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router';

import { useEvalSampleDetail, useEvalSamples } from '@/api/queries';
import type { EvalCategory, EvalSplit, Histogram, ParameterMeta } from '@/api/types';
import { KpiCard } from '@/components/ui/KpiCard';
import { SParamToggleBar } from '@/components/ui/SParamToggleBar';
import { deltaCssClass, formatDeltaUm } from '@/domain/formatting';
import type { SParamKey, VisibleSParams, ZoomMode } from '@/domain/sparamMetrics';
import { useLoadingToast } from '@/hooks/useLoadingToast';

import { SampleComparisonCharts } from './SampleComparisonCharts';

interface SampleExplorerProps {
  selectedModelId: string | null;
  allowTestEval: boolean;
  paramMetas: ParameterMeta[];
  fGhz: number[];
  onHistogramsChange: (histograms: { sse: Histogram; mae_mag: Histogram } | null) => void;
}

const CATEGORIES: { id: EvalCategory; label: string }[] = [
  { id: 'best', label: 'Лучшие (min SSE)' },
  { id: 'worst', label: 'Худшие (max SSE)' },
  { id: 'high_target_db_diff', label: 'Большая разница дБ на f₀' },
  { id: 'tz_mismatch', label: 'Несовпадение нулей передачи' },
  { id: 'all', label: 'Все (1000)' },
];

export function SampleExplorer({
  selectedModelId,
  allowTestEval,
  paramMetas,
  fGhz,
  onHistogramsChange,
}: SampleExplorerProps) {
  const [split, setSplit] = useState<EvalSplit>('val');
  const [category, setCategory] = useState<EvalCategory>('best');
  const [searchInput, setSearchInput] = useState('');
  const [debouncedQ, setDebouncedQ] = useState('');
  const [pickedSample, setPickedSample] = useState<{
    modelId: string | null;
    split: EvalSplit;
    sampleId: number;
  } | null>(null);

  const [visibleS, setVisibleS] = useState<VisibleSParams>({ s21: true, s11: true, s22: true });
  const [showTz, setShowTz] = useState(true);
  const [zoomMode, setZoomMode] = useState<ZoomMode>('passband');
  const [customXRange, setCustomXRange] = useState<[number, number] | null>(null);

  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedQ(searchInput.trim()), 200);
    return () => window.clearTimeout(timer);
  }, [searchInput]);

  const limit = category === 'all' && !debouncedQ ? 100 : 50;

  const samplesQuery = useEvalSamples({
    modelId: selectedModelId,
    split,
    category,
    limit,
    q: debouncedQ,
  });

  useEffect(() => {
    onHistogramsChange(samplesQuery.data?.histograms ?? null);
  }, [samplesQuery.data?.histograms, onHistogramsChange]);

  const items = samplesQuery.data?.items;

  const selectedSampleId = useMemo(() => {
    if (!items || items.length === 0) return null;
    if (
      pickedSample &&
      pickedSample.modelId === selectedModelId &&
      pickedSample.split === split &&
      items.some((x) => x.sample_id === pickedSample.sampleId)
    ) {
      return pickedSample.sampleId;
    }
    return items[0]?.sample_id ?? null;
  }, [items, pickedSample, selectedModelId, split]);

  const detailQuery = useEvalSampleDetail(selectedSampleId, selectedModelId, split);
  const rawDetail = detailQuery.data ?? null;
  const detail = useMemo(() => {
    if (!rawDetail) return null;
    if (rawDetail.f_ghz.length > 0) return rawDetail;
    if (fGhz.length === 0) return null;
    return { ...rawDetail, f_ghz: fGhz };
  }, [rawDetail, fGhz]);

  useLoadingToast(
    'results-samples',
    samplesQuery.isFetching,
    'Загрузка списка примеров…',
    selectedModelId ?? undefined,
  );
  useLoadingToast(
    'results-sample-detail',
    detailQuery.isFetching,
    'Загрузка графиков примера…',
    selectedSampleId !== null ? `val_id=${selectedSampleId}` : undefined,
  );

  const baseMap = useMemo(() => {
    const map: Record<string, number> = {};
    for (const m of paramMetas) map[m.name] = m.base_mm;
    return map;
  }, [paramMetas]);

  const simulatorHref = useMemo(() => {
    if (!detail) return '/';
    const qs = new URLSearchParams();
    if (selectedModelId) qs.set('model_id', selectedModelId);
    for (const [k, v] of Object.entries(detail.params)) {
      qs.set(k, String(v));
    }
    return `/?${qs.toString()}`;
  }, [detail, selectedModelId]);

  const toggleS = (key: SParamKey) => {
    setVisibleS((prev) => {
      const nextVal = !prev[key];
      const count = (Object.values(prev) as boolean[]).filter(Boolean).length;
      if (!nextVal && count <= 1) return prev;
      return { ...prev, [key]: nextVal };
    });
  };

  return (
    <section className="card">
      <div className="section-header">
        <h2>Диагностика предсказаний по примерам</h2>
        <div className="row-wrap" style={{ gap: 6 }}>
          <span className="muted" style={{ fontSize: 12 }}>
            Выборка:
          </span>
          <button
            type="button"
            className={`pill${split === 'val' ? ' active' : ''}`}
            onClick={() => {
              setSplit('val');
              setPickedSample(null);
            }}
          >
            fold_0 val (1000)
          </button>
          <button
            type="button"
            className={`pill${split === 'internal_test' ? ' active' : ''}`}
            disabled={!allowTestEval}
            title={!allowTestEval ? 'Заморожено на День 1 (ALLOW_TEST_EVAL=false)' : undefined}
            onClick={() => {
              setSplit('internal_test');
              setPickedSample(null);
            }}
          >
            internal_test (День 2 🔒)
          </button>
        </div>
      </div>

      <div className="row-wrap" style={{ marginBottom: 10, justifyContent: 'space-between' }}>
        <div className="row-wrap" style={{ gap: 6 }}>
          {CATEGORIES.map((c) => (
            <button
              key={c.id}
              type="button"
              className={`pill${category === c.id ? ' active' : ''}`}
              onClick={() => setCategory(c.id)}
            >
              {c.label}
            </button>
          ))}
        </div>
        <div style={{ width: 260 }}>
          <input
            type="text"
            value={searchInput}
            placeholder="Поиск по sample_id или имени .s2p..."
            onChange={(e) => setSearchInput(e.target.value)}
          />
        </div>
      </div>

      {samplesQuery.error instanceof Error ? (
        <div className="alert-error" style={{ marginBottom: 10 }}>
          {samplesQuery.error.message}
        </div>
      ) : null}

      <div className="stack">
        <div className="table-scroll" style={{ maxHeight: 280 }}>
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Файл</th>
                <th>SSE</th>
                <th>MAE |S|</th>
                <th>Δf₀ (дБ)</th>
                <th>ΔTZ (МГц)</th>
              </tr>
            </thead>
            <tbody>
              {(items ?? []).map((item) => {
                const isSel = item.sample_id === selectedSampleId;
                const tzTxt = item.tz_mismatch_mhz === null ? '—' : item.tz_mismatch_mhz.toFixed(2);
                return (
                  <tr
                    key={item.sample_id}
                    className={`clickable${isSel ? ' selected-row' : ''}`}
                    onClick={() => setPickedSample({ modelId: selectedModelId, split, sampleId: item.sample_id })}
                  >
                    <td className="mono">{item.sample_id}</td>
                    <td className="mono" title={item.full_path}>
                      {item.filename}
                    </td>
                    <td className="mono">{item.sse.toFixed(3)}</td>
                    <td className="mono">{item.mae_mag.toFixed(5)}</td>
                    <td className="mono">{item.target_freq_db_diff.toFixed(3)}</td>
                    <td className="mono">
                      {tzTxt} (Δn={item.tz_count_diff})
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="card-deep stack">
          <div className="section-header" style={{ marginBottom: 4 }}>
            <div>
              <h2>
                {detail
                  ? `Пример val_id=${detail.sample_id} (индекс датасета #${detail.dataset_idx})`
                  : 'Выберите пример в таблице выше'}
              </h2>
              <div className="muted mono" style={{ fontSize: 11.5 }}>
                {detail ? detail.filename : '—'}
              </div>
            </div>
            <Link to={simulatorHref} className="btn btn-primary btn-sm">
              Открыть эти 17 параметров в 3D-симуляторе →
            </Link>
          </div>

          <div className="kpi-grid">
            <KpiCard compact label="SSE" value={detail ? detail.metrics.sse.toFixed(5) : '—'} />
            <KpiCard compact label="MAE |S|" value={detail ? detail.metrics.mae_mag.toFixed(5) : '—'} />
            <KpiCard
              compact
              label="Δ|S₂₁(f₀)| / полоса"
              value={
                detail
                  ? `${detail.metrics.target_freq_db_diff.toFixed(3)} / ${detail.metrics.passband_max_db_diff.toFixed(3)} дБ`
                  : '—'
              }
            />
            <KpiCard
              compact
              label="Сдвиг TZ / Δчисла"
              value={
                detail
                  ? `${detail.metrics.tz_mismatch_mhz === null ? '—' : `${detail.metrics.tz_mismatch_mhz.toFixed(2)} МГц`} / ${detail.metrics.tz_count_diff}`
                  : '—'
              }
            />
          </div>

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

          {detail ? (
            <div className="card" style={{ padding: 12 }}>
              <div className="section-header" style={{ marginBottom: 8 }}>
                <h2>17 геометрических параметров примера</h2>
              </div>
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
        </div>
      </div>
    </section>
  );
}
