import { useCallback, useMemo, useState } from 'react';
import type uPlot from 'uplot';

import type { HistoryRow } from '@/api/types';
import { UPlotChart } from '@/components/charts/UPlotChart';
import { baseAxisStyle, createNumericXScale, createStaticYScale } from '@/components/charts/uplotTheme';

interface TrainingCurvesChartProps {
  histories: Record<string, HistoryRow[]>;
  selectedModelId: string | null;
}

const PALETTE = ['#38bdf8', '#a855f7', '#22c55e', '#f59e0b', '#f43f5e', '#94a3b8'] as const;

export function TrainingCurvesChart({ histories, selectedModelId }: TrainingCurvesChartProps) {
  const [showAllModels, setShowAllModels] = useState(false);

  const allValidKeys = useMemo(
    () =>
      Object.keys(histories).filter((k) => {
        const rows = histories[k];
        return rows !== undefined && rows.length > 0 && rows.some((r) => r.val_r2 !== undefined);
      }),
    [histories],
  );

  const { keys, data, yMin } = useMemo(() => {
    const activeKeys = showAllModels
      ? allValidKeys
      : selectedModelId && allValidKeys.includes(selectedModelId)
        ? [selectedModelId]
        : [];

    const epochSet = new Set<number>();
    const byModel = new Map<string, Map<number, number>>();
    let minVal = 1.0;

    for (const key of activeKeys) {
      const m = new Map<number, number>();
      for (const row of histories[key] ?? []) {
        if (row.val_r2 !== undefined && Number.isFinite(row.val_r2)) {
          epochSet.add(row.epoch);
          m.set(row.epoch, row.val_r2);
          if (row.val_r2 < minVal) minVal = row.val_r2;
        }
      }
      byModel.set(key, m);
    }

    const epochs = Array.from(epochSet).sort((a, b) => a - b);
    const cols: (number[] | (number | null)[])[] = [epochs];
    for (const key of activeKeys) {
      const m = byModel.get(key);
      cols.push(epochs.map((ep) => m?.get(ep) ?? null));
    }

    const computedYMin = minVal < 0.95 ? Math.max(-0.1, Math.floor(minVal * 20) / 20) : 0.95;

    return {
      keys: activeKeys,
      data: (epochs.length ? cols : [[]]) as uPlot.AlignedData,
      yMin: computedYMin,
    };
  }, [allValidKeys, histories, selectedModelId, showAllModels]);

  const structureKey = `${keys.join('|')}::${selectedModelId ?? ''}::${yMin}`;

  const buildOptions = useCallback(
    (width: number, height: number): uPlot.Options => ({
      width,
      height,
      scales: {
        x: createNumericXScale(),
        y: createStaticYScale(yMin, 1.0),
      },
      axes: [
        { ...baseAxisStyle(), label: 'Эпоха' },
        { ...baseAxisStyle(), label: 'val R²', size: 58, values: (_, vals) => vals.map((v) => v.toFixed(3)) },
      ],
      series: [
        { label: 'Эпоха', value: (_, v) => (v == null ? '—' : `${v}`) },
        ...keys.map((key, idx) => {
          const isSel = key === selectedModelId;
          return {
            label: key,
            stroke: isSel ? '#38bdf8' : (PALETTE[idx % PALETTE.length] ?? '#94a3b8'),
            width: isSel ? 3 : 1.5,
            spanGaps: true,
            value: (_, v) => (v == null ? '—' : v.toFixed(5)),
          } satisfies uPlot.Series;
        }),
      ],
    }),
    [keys, selectedModelId, yMin],
  );

  return (
    <div className="card">
      <div className="section-header">
        <h2>Кривые обучения (val R² по эпохам)</h2>
        {allValidKeys.length > 1 ? (
          <button
            type="button"
            className={`pill${showAllModels ? ' active' : ''}`}
            onClick={() => setShowAllModels((v) => !v)}
          >
            {showAllModels ? 'Только выбранная модель' : 'Показать все модели'}
          </button>
        ) : null}
      </div>
      {keys.length === 0 ? (
        <div className="muted" style={{ padding: '24px 0', textAlign: 'center', fontSize: 12.5 }}>
          {allValidKeys.length === 0
            ? 'Нет данных истории обучения (history.json)'
            : 'У выбранной модели нет данных истории обучения (history.json)'}
        </div>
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
