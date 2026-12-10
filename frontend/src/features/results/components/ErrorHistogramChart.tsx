import { useCallback, useMemo, useState } from 'react';
import uPlot from 'uplot';

import type { Histogram } from '@/api/types';
import { UPlotChart } from '@/components/charts/UPlotChart';
import { baseAxisStyle, createNumericXScale } from '@/components/charts/uplotTheme';

interface ErrorHistogramChartProps {
  errorHistograms: Record<string, { sse: Histogram; mae_mag: Histogram }>;
  fallbackHistograms: { sse: Histogram; mae_mag: Histogram } | null;
  selectedModelId: string | null;
}

type HistMode = 'sse' | 'mae_mag';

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
}: ErrorHistogramChartProps) {
  const [mode, setMode] = useState<HistMode>('sse');
  const [showAllModels, setShowAllModels] = useState(false);

  const validAllModelIds = useMemo(
    () =>
      Object.keys(errorHistograms).filter((mid) => {
        const entry = errorHistograms[mid]?.[mode];
        return entry !== undefined && entry.counts.length > 0 && entry.edges.length >= 2;
      }),
    [errorHistograms, mode],
  );

  const totalModelsCount = Object.keys(errorHistograms).length;
  const effectiveShowAll = showAllModels && validAllModelIds.length > 1;

  const selectedHistPair =
    (selectedModelId ? errorHistograms[selectedModelId] : undefined) ?? fallbackHistograms;
  const selectedHist = selectedHistPair ? selectedHistPair[mode] : null;

  const { data, curveModelIds } = useMemo<{ data: uPlot.AlignedData; curveModelIds: string[] }>(() => {
    if (effectiveShowAll) {
      let globalMin = Infinity;
      let globalMax = -Infinity;
      for (const mid of validAllModelIds) {
        const h = errorHistograms[mid]?.[mode];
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
        const h = errorHistograms[mid]?.[mode];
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
  }, [effectiveShowAll, validAllModelIds, errorHistograms, mode, selectedModelId, selectedHist]);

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
              label: mode === 'sse' ? 'SSE' : 'MAE |S|',
              values: (_, vals) => vals.map((v) => (mode === 'sse' ? v.toFixed(1) : v.toFixed(4))),
            },
            { ...baseAxisStyle(), label: 'Число вариантов', size: 48 },
          ],
          series: [
            {
              label: mode === 'sse' ? 'SSE' : 'MAE |S|',
              value: (_, v) => (v == null ? '—' : mode === 'sse' ? v.toFixed(2) : v.toFixed(5)),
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

      const color = mode === 'sse' ? '#3b82f6' : '#14b8a6';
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
            label: mode === 'sse' ? 'SSE' : 'MAE |S|',
            values: (_, vals) => vals.map((v) => (mode === 'sse' ? v.toFixed(1) : v.toFixed(4))),
          },
          { ...baseAxisStyle(), label: 'Число вариантов', size: 48 },
        ],
        series: [
          {
            label: mode === 'sse' ? 'SSE' : 'MAE |S|',
            value: (_, v) => (v == null ? '—' : mode === 'sse' ? v.toFixed(2) : v.toFixed(5)),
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
    [effectiveShowAll, mode, curveModelIds, selectedModelId],
  );

  const structureKey = effectiveShowAll
    ? `hist-all-${mode}-${curveModelIds.join('|')}-${selectedModelId ?? ''}`
    : `hist-single-${mode}`;

  const hasChartData = effectiveShowAll ? curveModelIds.length > 0 : Boolean(selectedHist && selectedHist.counts.length > 0);

  return (
    <div className="card">
      <div className="section-header">
        <h2>
          {effectiveShowAll
            ? 'Сравнение распределений ошибок моделей'
            : 'Распределение ошибок выбранной модели'}
        </h2>
        <div className="row-wrap" style={{ gap: 6 }}>
          {totalModelsCount > 1 ? (
            <button
              type="button"
              className={`pill${showAllModels ? ' active' : ''}`}
              onClick={() => setShowAllModels((v) => !v)}
            >
              {showAllModels ? 'Только выбранная модель' : 'Показать все модели'}
            </button>
          ) : null}
          <button
            type="button"
            className={`pill${mode === 'sse' ? ' active' : ''}`}
            onClick={() => setMode('sse')}
          >
            SSE
          </button>
          <button
            type="button"
            className={`pill${mode === 'mae_mag' ? ' active' : ''}`}
            onClick={() => setMode('mae_mag')}
          >
            MAE |S|
          </button>
        </div>
      </div>

      {!hasChartData ? (
        <div className="skeleton" style={{ height: 236 }} />
      ) : (
        <div className="card-deep" style={{ padding: 8 }}>
          <UPlotChart
            structureKey={structureKey}
            buildOptions={buildOptions}
            data={data}
            height={220}
            resetScalesOnDataChange
          />
        </div>
      )}
    </div>
  );
}
