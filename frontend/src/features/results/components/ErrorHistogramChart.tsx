import { useCallback, useMemo, useState } from 'react';
import uPlot from 'uplot';

import type { Histogram } from '@/api/types';
import { UPlotChart } from '@/components/charts/UPlotChart';
import { baseAxisStyle, createNumericXScale } from '@/components/charts/uplotTheme';

interface ErrorHistogramChartProps {
  histograms: { sse: Histogram; mae_mag: Histogram } | null;
}

type HistMode = 'sse' | 'mae_mag';

export function ErrorHistogramChart({ histograms }: ErrorHistogramChartProps) {
  const [mode, setMode] = useState<HistMode>('sse');

  const data = useMemo<uPlot.AlignedData>(() => {
    if (!histograms) return [[]];
    const h = histograms[mode];
    const centers: number[] = [];
    for (let i = 0; i < h.counts.length; i++) {
      const left = h.edges[i] ?? 0;
      const right = h.edges[i + 1] ?? left;
      centers.push(0.5 * (left + right));
    }
    return [centers, h.counts];
  }, [histograms, mode]);

  const buildOptions = useCallback(
    (width: number, height: number): uPlot.Options => {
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
    [mode],
  );

  return (
    <div className="card">
      <div className="section-header">
        <h2>Распределение ошибок выбранной модели</h2>
        <div className="row-wrap" style={{ gap: 6 }}>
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

      {!histograms ? (
        <div className="skeleton" style={{ height: 296 }} />
      ) : (
        <div className="card-deep" style={{ padding: 8 }}>
          <UPlotChart
            structureKey={`hist-${mode}`}
            buildOptions={buildOptions}
            data={data}
            height={280}
            resetScalesOnDataChange
          />
        </div>
      )}
    </div>
  );
}
