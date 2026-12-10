import { useCallback, useMemo, useRef, useState } from 'react';
import uPlot from 'uplot';

import type { ErrorHistogramKey, ErrorHistogramSet, Histogram } from '@/api/types';
import { UPlotChart } from '@/components/charts/UPlotChart';
import { baseAxisStyle, createNumericXScale } from '@/components/charts/uplotTheme';

interface ErrorHistogramChartProps {
  errorHistograms: Record<string, ErrorHistogramSet>;
  fallbackHistograms: ErrorHistogramSet | null;
  selectedModelId: string | null;
  chartHeight?: number;
  isExpanded?: boolean;
  onToggleExpand?: () => void;
  showAllModels?: boolean;
}

interface HistMetricSpec {
  key: ErrorHistogramKey;
  label: string;
  axisLabel: string;
  color: string;
  axisDecimals: number;
  valueDecimals: number;
}

const HIST_METRICS: readonly HistMetricSpec[] = [
  { key: 'sse', label: 'SSE (комплексная ошибка)', axisLabel: 'SSE', color: '#3b82f6', axisDecimals: 1, valueDecimals: 2 },
  { key: 'mae_mag', label: 'MAE |S| (ошибка модуля)', axisLabel: 'MAE |S|', color: '#14b8a6', axisDecimals: 4, valueDecimals: 5 },
  { key: 'tz_mismatch_mhz', label: 'Δf TZ — сдвиг нулей (МГц)', axisLabel: 'Δf TZ (МГц)', color: '#f59e0b', axisDecimals: 2, valueDecimals: 3 },
  { key: 'tz_depth_diff_db', label: 'Δглубины TZ (дБ)', axisLabel: 'Δглубины TZ (дБ)', color: '#a855f7', axisDecimals: 1, valueDecimals: 2 },
  { key: 'target_freq_db_diff', label: 'Δ|S₂₁| на f₀ (дБ)', axisLabel: 'Δ|S₂₁(f₀)| (дБ)', color: '#38bdf8', axisDecimals: 2, valueDecimals: 3 },
  { key: 'passband_max_db_diff', label: 'Макс. Δ|S₂₁| в полосе (дБ)', axisLabel: 'Δ|S₂₁| в полосе (дБ)', color: '#f43f5e', axisDecimals: 2, valueDecimals: 3 },
  { key: 'tz_count_diff', label: 'Δn TZ (разница числа нулей)', axisLabel: 'Δn TZ', color: '#22c55e', axisDecimals: 0, valueDecimals: 0 },
];

const CURVE_PALETTE = ['#38bdf8', '#a855f7', '#22c55e', '#f59e0b', '#f43f5e', '#14b8a6', '#94a3b8'] as const;
const GRID_POINTS = 40;

function sampleHistogramAtX(h: Histogram, gx: number): number {
  const n = h.counts.length;
  if (n === 0 || h.edges.length < 2) return 0;

  const minEdge = h.edges[0] ?? 0;
  const maxEdge = h.edges[n] ?? h.edges[h.edges.length - 1] ?? minEdge;
  if (gx < minEdge || gx > maxEdge) return 0;

  if (n === 1) return h.counts[0] ?? 0;

  const centers: number[] = [];
  for (let i = 0; i < n; i++) {
    const left = h.edges[i] ?? 0;
    const right = h.edges[i + 1] ?? left;
    centers.push(0.5 * (left + right));
  }

  const firstCenter = centers[0] ?? minEdge;
  const lastCenter = centers[n - 1] ?? maxEdge;
  if (gx <= firstCenter) return h.counts[0] ?? 0;
  if (gx >= lastCenter) return h.counts[n - 1] ?? 0;

  for (let i = 0; i < n - 1; i++) {
    const c0 = centers[i] ?? 0;
    const c1 = centers[i + 1] ?? c0;
    if (gx >= c0 && gx <= c1) {
      const span = c1 - c0;
      const y0 = h.counts[i] ?? 0;
      const y1 = h.counts[i + 1] ?? y0;
      if (span <= 0) return y0;
      const t = (gx - c0) / span;
      return y0 + t * (y1 - y0);
    }
  }

  return 0;
}

export function ErrorHistogramChart({
  errorHistograms,
  fallbackHistograms,
  selectedModelId,
  chartHeight = 260,
  isExpanded = false,
  onToggleExpand,
  showAllModels: controlledShowAll,
}: ErrorHistogramChartProps) {
  const [mode, setMode] = useState<ErrorHistogramKey>('sse');
  const [internalShowAll, setInternalShowAll] = useState(false);
  const showAllModels = controlledShowAll ?? internalShowAll;
  const pointerDownPosRef = useRef<{ x: number; y: number } | null>(null);

  const availableSpecs = useMemo(() => {
    const allSets: ErrorHistogramSet[] = Object.values(errorHistograms);
    if (fallbackHistograms) allSets.push(fallbackHistograms);
    const present = HIST_METRICS.filter((spec) =>
      allSets.some((set) => {
        const entry = set[spec.key];
        return entry !== undefined && entry.counts.length > 0 && entry.edges.length >= 2;
      }),
    );
    return present.length > 0 ? present : [HIST_METRICS[0]!];
  }, [errorHistograms, fallbackHistograms]);

  const activeSpec =
    availableSpecs.find((s) => s.key === mode) ?? availableSpecs[0] ?? HIST_METRICS[0]!;
  const activeMode = activeSpec.key;

  const validAllModelIds = useMemo(
    () =>
      Object.keys(errorHistograms).filter((mid) => {
        const entry = errorHistograms[mid]?.[activeMode];
        return entry !== undefined && entry.counts.length > 0 && entry.edges.length >= 2;
      }),
    [errorHistograms, activeMode],
  );

  const totalModelsCount = Object.keys(errorHistograms).length;
  const effectiveShowAll = showAllModels && validAllModelIds.length > 1;

  const selectedHistPair =
    (selectedModelId ? errorHistograms[selectedModelId] : undefined) ?? fallbackHistograms;
  const selectedHist = selectedHistPair ? (selectedHistPair[activeMode] ?? null) : null;

  const { data, curveModelIds } = useMemo<{ data: uPlot.AlignedData; curveModelIds: string[] }>(() => {
    if (effectiveShowAll) {
      let globalMin = Infinity;
      let globalMax = -Infinity;
      for (const mid of validAllModelIds) {
        const h = errorHistograms[mid]?.[activeMode];
        if (!h || h.edges.length < 2) continue;
        const left = h.edges[0] ?? 0;
        const right = h.edges[h.edges.length - 1] ?? left;
        if (left < globalMin) globalMin = left;
        if (right > globalMax) globalMax = right;
      }

      if (!Number.isFinite(globalMin) || !Number.isFinite(globalMax)) {
        return { data: [[]], curveModelIds: [] };
      }
      if (globalMax <= globalMin) {
        globalMax = globalMin + 1e-6;
      }

      const xGrid: number[] = [];
      for (let i = 0; i < GRID_POINTS; i++) {
        xGrid.push(globalMin + (i / (GRID_POINTS - 1)) * (globalMax - globalMin));
      }

      const orderedIds = [...validAllModelIds].sort((a, b) => {
        if (a === selectedModelId) return 1;
        if (b === selectedModelId) return -1;
        return a.localeCompare(b);
      });

      const cols: number[][] = [xGrid];
      for (const mid of orderedIds) {
        const h = errorHistograms[mid]?.[activeMode];
        if (!h) {
          cols.push(xGrid.map(() => 0));
        } else {
          cols.push(xGrid.map((gx) => sampleHistogramAtX(h, gx)));
        }
      }
      return { data: cols as uPlot.AlignedData, curveModelIds: orderedIds };
    }

    if (!selectedHist || selectedHist.counts.length === 0) {
      return { data: [[]], curveModelIds: [] };
    }
    const centers: number[] = [];
    for (let i = 0; i < selectedHist.counts.length; i++) {
      const left = selectedHist.edges[i] ?? 0;
      const right = selectedHist.edges[i + 1] ?? left;
      centers.push(0.5 * (left + right));
    }
    return { data: [centers, selectedHist.counts], curveModelIds: [] };
  }, [effectiveShowAll, validAllModelIds, errorHistograms, activeMode, selectedModelId, selectedHist]);

  const buildOptions = useCallback(
    (width: number, height: number): uPlot.Options => {
      if (effectiveShowAll) {
        return {
          width,
          height,
          scales: {
            x: createNumericXScale(),
            y: {
              auto: true,
              range: (_, _min, max) => [0, Math.max(1, max * 1.08)],
            },
          },
          axes: [
            {
              ...baseAxisStyle(),
              label: activeSpec.axisLabel,
              values: (_, vals) => vals.map((v) => v.toFixed(activeSpec.axisDecimals)),
            },
            { ...baseAxisStyle(), label: 'Число вариантов', size: 48 },
          ],
          series: [
            {
              label: activeSpec.axisLabel,
              value: (_, v) => (v == null ? '—' : v.toFixed(activeSpec.valueDecimals)),
            },
            ...curveModelIds.map((mid, idx) => {
              const isSel = mid === selectedModelId;
              const stroke = isSel ? '#38bdf8' : (CURVE_PALETTE[(idx + 1) % CURVE_PALETTE.length] ?? '#94a3b8');
              return {
                label: mid,
                stroke,
                width: isSel ? 2.8 : 1.5,
                points: { show: false },
                value: (_, v) => (v == null ? '—' : v.toFixed(1)),
              } satisfies uPlot.Series;
            }),
          ],
        };
      }

      const color = activeSpec.color;
      const barsBuilder = uPlot.paths.bars?.({ size: [0.85, 100], align: 0 });
      return {
        width,
        height,
        scales: {
          x: createNumericXScale(),
          y: {
            auto: true,
            range: (_, _min, max) => [0, Math.max(1, max * 1.08)],
          },
        },
        axes: [
          {
            ...baseAxisStyle(),
            label: activeSpec.axisLabel,
            values: (_, vals) => vals.map((v) => v.toFixed(activeSpec.axisDecimals)),
          },
          { ...baseAxisStyle(), label: 'Число вариантов', size: 48 },
        ],
        series: [
          {
            label: activeSpec.axisLabel,
            value: (_, v) => (v == null ? '—' : v.toFixed(activeSpec.valueDecimals)),
          },
          {
            label: 'Число вариантов',
            stroke: color,
            fill: color,
            width: 1,
            paths: barsBuilder,
            points: { show: false },
          },
        ],
      };
    },
    [effectiveShowAll, activeSpec, curveModelIds, selectedModelId],
  );

  const structureKey = effectiveShowAll
    ? `hist-all-${activeMode}-${curveModelIds.join('|')}-${selectedModelId ?? ''}-${chartHeight}`
    : `hist-single-${activeMode}-${chartHeight}`;

  const hasChartData = effectiveShowAll
    ? curveModelIds.length > 0
    : Boolean(selectedHist && selectedHist.counts.length > 0);

  const canClickExpand = Boolean(onToggleExpand && !isExpanded);

  return (
    <div
      className={`card analytics-chart-card${canClickExpand ? ' is-expandable' : ''}${isExpanded ? ' is-expanded' : ''}`}
      onPointerDown={(e) => {
        if (!canClickExpand) return;
        const target = e.target as HTMLElement | null;
        if (target?.closest('button, a, input, select')) {
          pointerDownPosRef.current = null;
          return;
        }
        pointerDownPosRef.current = { x: e.clientX, y: e.clientY };
      }}
      onPointerUp={(e) => {
        if (!canClickExpand || !pointerDownPosRef.current || !onToggleExpand) return;
        const dx = Math.abs(e.clientX - pointerDownPosRef.current.x);
        const dy = Math.abs(e.clientY - pointerDownPosRef.current.y);
        pointerDownPosRef.current = null;
        if (dx < 4 && dy < 4) {
          onToggleExpand();
        }
      }}
    >
      <div className="analytics-card-header">
        <h2>Распределение ошибок</h2>
        <div className="analytics-card-controls">
          <select
            className="analytics-metric-select"
            aria-label="Метрика распределения ошибок"
            value={activeMode}
            disabled={!hasChartData && availableSpecs.length <= 1}
            onChange={(e) => setMode(e.target.value as ErrorHistogramKey)}
          >
            {availableSpecs.map((spec) => (
              <option key={spec.key} value={spec.key}>
                {spec.label}
              </option>
            ))}
          </select>
          {controlledShowAll === undefined && totalModelsCount > 1 ? (
            <button
              type="button"
              className={`pill${showAllModels ? ' active' : ''}`}
              onClick={() => setInternalShowAll((v) => !v)}
            >
              {showAllModels ? 'Только выбранная' : 'Все модели'}
            </button>
          ) : null}
        </div>
      </div>

      {!hasChartData ? (
        <div className="muted analytics-empty-box">
          Нет данных распределения ошибок для выбранного фолда (для фолдов без эталонных S-параметров ошибки не
          вычисляются)
        </div>
      ) : (
        <div className="card-deep analytics-chart-surface">
          <UPlotChart
            structureKey={structureKey}
            buildOptions={buildOptions}
            data={data}
            height={chartHeight}
            resetScalesOnDataChange
          />
        </div>
      )}
    </div>
  );
}
