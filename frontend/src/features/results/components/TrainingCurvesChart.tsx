import { useCallback, useMemo, useRef, useState } from 'react';
import type uPlot from 'uplot';

import type { HistoryMetricKey, HistoryRow } from '@/api/types';
import { UPlotChart } from '@/components/charts/UPlotChart';
import { baseAxisStyle, createNumericXScale, createStaticYScale } from '@/components/charts/uplotTheme';

interface TrainingCurvesChartProps {
  histories: Record<string, HistoryRow[]>;
  selectedModelId: string | null;
  chartHeight?: number;
  isExpanded?: boolean;
  onToggleExpand?: () => void;
  showAllModels?: boolean;
}

interface MetricSpec {
  key: HistoryMetricKey;
  label: string;
  axisLabel: string;
  decimals: number;
  axisDecimals: number;
  unitBound?: boolean;
}

const METRIC_SPECS: readonly MetricSpec[] = [
  { key: 'val_r2', label: 'val R² (качество S)', axisLabel: 'val R²', decimals: 5, axisDecimals: 3, unitBound: true },
  { key: 'val_mag_mae', label: 'val MAE |S|', axisLabel: 'val MAE |S|', decimals: 5, axisDecimals: 4 },
  { key: 'val_loss', label: 'val Loss', axisLabel: 'val Loss', decimals: 5, axisDecimals: 3 },
  { key: 'train_loss', label: 'train Loss', axisLabel: 'train Loss', decimals: 5, axisDecimals: 3 },
  { key: 'val_tz_f1', label: 'val TZ F1 (нули передачи)', axisLabel: 'val TZ F1', decimals: 4, axisDecimals: 2, unitBound: true },
  { key: 'val_pb_gd_ns', label: 'val ГВЗ в полосе (нс)', axisLabel: 'ГВЗ (нс)', decimals: 3, axisDecimals: 2 },
  { key: 'val_sb_phase_p95_deg', label: 'val Фаза P95 (°)', axisLabel: 'Фаза P95 (°)', decimals: 2, axisDecimals: 1 },
];

const PALETTE = ['#38bdf8', '#a855f7', '#22c55e', '#f59e0b', '#f43f5e', '#14b8a6', '#94a3b8'] as const;

export function TrainingCurvesChart({
  histories,
  selectedModelId,
  chartHeight = 260,
  isExpanded = false,
  onToggleExpand,
  showAllModels: controlledShowAll,
}: TrainingCurvesChartProps) {
  const [metric, setMetric] = useState<HistoryMetricKey>('val_r2');
  const [internalShowAll, setInternalShowAll] = useState(false);
  const showAllModels = controlledShowAll ?? internalShowAll;
  const pointerDownPosRef = useRef<{ x: number; y: number } | null>(null);

  const availableSpecs = useMemo(() => {
    const allRows = Object.values(histories);
    const present = METRIC_SPECS.filter((spec) =>
      allRows.some((rows) => rows.some((r) => typeof r[spec.key] === 'number' && Number.isFinite(r[spec.key]))),
    );
    return present.length > 0 ? present : [METRIC_SPECS[0]!];
  }, [histories]);

  const activeSpec =
    availableSpecs.find((s) => s.key === metric) ?? availableSpecs[0] ?? METRIC_SPECS[0]!;
  const activeMetric = activeSpec.key;

  const allValidKeys = useMemo(
    () =>
      Object.keys(histories).filter((k) => {
        const rows = histories[k];
        return (
          rows !== undefined &&
          rows.length > 0 &&
          rows.some((r) => typeof r[activeMetric] === 'number' && Number.isFinite(r[activeMetric]))
        );
      }),
    [histories, activeMetric],
  );

  const { keys, data, yRange } = useMemo(() => {
    const activeKeys = showAllModels
      ? allValidKeys
      : selectedModelId && allValidKeys.includes(selectedModelId)
        ? [selectedModelId]
        : [];

    const epochSet = new Set<number>();
    const byModel = new Map<string, Map<number, number>>();
    let minVal = Infinity;
    let maxVal = -Infinity;

    for (const key of activeKeys) {
      const m = new Map<number, number>();
      for (const row of histories[key] ?? []) {
        const val = row[activeMetric];
        if (typeof val === 'number' && Number.isFinite(val)) {
          epochSet.add(row.epoch);
          m.set(row.epoch, val);
          if (val < minVal) minVal = val;
          if (val > maxVal) maxVal = val;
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

    let computedRange: [number, number] | null = null;
    if (Number.isFinite(minVal) && Number.isFinite(maxVal)) {
      if (activeSpec.unitBound) {
        const yMin =
          activeMetric === 'val_r2'
            ? minVal < 0.95
              ? Math.max(-0.1, Math.floor(minVal * 20) / 20)
              : 0.95
            : Math.max(0, Math.floor(minVal * 20) / 20);
        computedRange = [yMin, 1.0];
      } else {
        const span = Math.max(maxVal - minVal, Math.abs(maxVal) * 0.05, 1e-6);
        const yMin = minVal >= 0 ? Math.max(0, minVal - span * 0.06) : minVal - span * 0.06;
        const yMax = maxVal + span * 0.08;
        computedRange = [yMin, yMax];
      }
    }

    return {
      keys: activeKeys,
      data: (epochs.length ? cols : [[]]) as uPlot.AlignedData,
      yRange: computedRange,
    };
  }, [allValidKeys, histories, selectedModelId, showAllModels, activeMetric, activeSpec.unitBound]);

  const structureKey = `${activeMetric}::${keys.join('|')}::${selectedModelId ?? ''}::${yRange?.[0] ?? ''}::${yRange?.[1] ?? ''}::${chartHeight}`;

  const buildOptions = useCallback(
    (width: number, height: number): uPlot.Options => ({
      width,
      height,
      scales: {
        x: createNumericXScale(),
        y: yRange ? createStaticYScale(yRange[0], yRange[1]) : { auto: true },
      },
      axes: [
        { ...baseAxisStyle(), label: 'Эпоха' },
        {
          ...baseAxisStyle(),
          label: activeSpec.axisLabel,
          size: 60,
          values: (_, vals) => vals.map((v) => v.toFixed(activeSpec.axisDecimals)),
        },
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
            value: (_, v) => (v == null ? '—' : v.toFixed(activeSpec.decimals)),
          } satisfies uPlot.Series;
        }),
      ],
    }),
    [keys, selectedModelId, yRange, activeSpec],
  );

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
        <h2>Кривые обучения</h2>
        <div className="analytics-card-controls">
          <select
            className="analytics-metric-select"
            aria-label="Метрика кривой обучения"
            value={activeMetric}
            onChange={(e) => setMetric(e.target.value as HistoryMetricKey)}
          >
            {availableSpecs.map((spec) => (
              <option key={spec.key} value={spec.key}>
                {spec.label}
              </option>
            ))}
          </select>
          {controlledShowAll === undefined && allValidKeys.length > 1 ? (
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
      {keys.length === 0 ? (
        <div className="muted analytics-empty-box">
          {allValidKeys.length === 0
            ? 'Нет данных истории обучения (history.json)'
            : `У выбранной модели нет данных по метрике «${activeSpec.label}» — включите «Все модели» или выберите другую метрику`}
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
