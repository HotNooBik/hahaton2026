import { memo, useCallback, useMemo } from 'react';
import type uPlot from 'uplot';

import type { PredictResponse } from '@/api/types';
import { UPlotChart } from '@/components/charts/UPlotChart';
import {
  baseAxisStyle,
  CHART_COLORS,
  createNumericXScale,
  createStaticYScale,
} from '@/components/charts/uplotTheme';
import { resolveXRange } from '@/domain/sparamMetrics';
import { useSimulatorStore } from '@/store/simulatorStore';

export interface SParamChartsProps {
  prediction: PredictResponse | null;
  comparePrediction: PredictResponse | null;
  compact?: boolean;
  chartMode?: 'both' | 'mag' | 'phase';
  magHeightOverride?: number;
  phaseHeightOverride?: number;
  onTzClick?: (tz: { side: 'left' | 'right'; index: number; freq_ghz: number; depth_db: number }) => void;
}

function drawDiamond(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  r: number,
  fill: string | null,
  stroke?: string,
  lineWidth = 1.5,
) {
  ctx.beginPath();
  ctx.moveTo(cx, cy - r);
  ctx.lineTo(cx + r, cy);
  ctx.lineTo(cx, cy + r);
  ctx.lineTo(cx - r, cy);
  ctx.closePath();
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lineWidth;
    ctx.stroke();
  }
}

export const SParamCharts = memo(function SParamCharts({
  prediction,
  comparePrediction,
  compact = false,
  chartMode = 'both',
  magHeightOverride,
  phaseHeightOverride,
  onTzClick,
}: SParamChartsProps) {
  const visibleS = useSimulatorStore((s) => s.visibleS);
  const showTz = useSimulatorStore((s) => s.showTz);
  const zoomMode = useSimulatorStore((s) => s.zoomMode);
  const customXRange = useSimulatorStore((s) => s.customXRange);
  const highlightedTz = useSimulatorStore((s) => s.highlightedTz);
  const setCustomXRange = useSimulatorStore((s) => s.setCustomXRange);
  const setZoomMode = useSimulatorStore((s) => s.setZoomMode);
  const setHighlightedTz = useSimulatorStore((s) => s.setHighlightedTz);
  const setTzDrawerOpen = useSimulatorStore((s) => s.setTzDrawerOpen);

  const magHeight = magHeightOverride ?? (compact ? 300 : 410);
  const phaseHeight = phaseHeightOverride ?? (compact ? 230 : 300);
  const showMag = chartMode !== 'phase';
  const showPhase = chartMode !== 'mag';

  const xRange = useMemo(
    () => resolveXRange(zoomMode, prediction?.f_ghz, customXRange),
    [zoomMode, prediction?.f_ghz, customXRange],
  );

  const cmpId = comparePrediction?.model_id ?? '';
  const structureKey = `${visibleS.s21}-${visibleS.s11}-${visibleS.s22}-${cmpId}`;

  const buildMagOptions = useCallback(
    (width: number, height: number): uPlot.Options => {
      const series: uPlot.Series[] = [
        {
          label: 'f (ГГц)',
          value: (_, v) => (v == null ? '—' : `${v.toFixed(4)} ГГц`),
        },
      ];
      if (visibleS.s21) {
        series.push({
          label: '|S₂₁| (дБ)',
          stroke: CHART_COLORS.s21,
          width: 2.2,
          value: (_, v) => (v == null ? '—' : `${v.toFixed(2)} дБ`),
        });
      }
      if (visibleS.s11) {
        series.push({
          label: '|S₁₁| (дБ)',
          stroke: CHART_COLORS.s11,
          width: 1.6,
          value: (_, v) => (v == null ? '—' : `${v.toFixed(2)} дБ`),
        });
      }
      if (visibleS.s22) {
        series.push({
          label: '|S₂₂| (дБ)',
          stroke: CHART_COLORS.s22,
          width: 1.4,
          dash: [3, 3],
          value: (_, v) => (v == null ? '—' : `${v.toFixed(2)} дБ`),
        });
      }
      if (cmpId) {
        if (visibleS.s21) {
          series.push({
            label: `|S₂₁| (${cmpId})`,
            stroke: CHART_COLORS.compareS21,
            width: 1.7,
            dash: [6, 4],
            value: (_, v) => (v == null ? '—' : `${v.toFixed(2)} дБ`),
          });
        }
        if (visibleS.s11) {
          series.push({
            label: `|S₁₁| (${cmpId})`,
            stroke: CHART_COLORS.compareS11,
            width: 1.3,
            dash: [6, 4],
            value: (_, v) => (v == null ? '—' : `${v.toFixed(2)} дБ`),
          });
        }
        if (visibleS.s22) {
          series.push({
            label: `|S₂₂| (${cmpId})`,
            stroke: CHART_COLORS.compareS22,
            width: 1.3,
            dash: [6, 4],
            value: (_, v) => (v == null ? '—' : `${v.toFixed(2)} дБ`),
          });
        }
      }

      return {
        width,
        height,
        cursor: { sync: { key: 'sim-sparams', setSeries: false } },
        scales: {
          x: createNumericXScale(),
          y: createStaticYScale(-90, 3),
        },
        axes: [
          {
            ...baseAxisStyle(),
            label: 'Частота (ГГц)',
            values: (_, vals) => vals.map((v) => v.toFixed(3)),
          },
          {
            ...baseAxisStyle(),
            label: 'Модуль (дБ)',
            size: 54,
          },
        ],
        series,
      };
    },
    [visibleS.s21, visibleS.s11, visibleS.s22, cmpId],
  );

  const buildPhaseOptions = useCallback(
    (width: number, height: number): uPlot.Options => {
      const series: uPlot.Series[] = [
        {
          label: 'f (ГГц)',
          value: (_, v) => (v == null ? '—' : `${v.toFixed(4)} ГГц`),
        },
      ];
      if (visibleS.s21) {
        series.push({
          label: '∠S₂₁ (°)',
          stroke: CHART_COLORS.s21,
          width: 1.9,
          spanGaps: false,
          value: (_, v) => (v == null ? '—' : `${v.toFixed(1)}°`),
        });
      }
      if (visibleS.s11) {
        series.push({
          label: '∠S₁₁ (°)',
          stroke: CHART_COLORS.s11,
          width: 1.4,
          spanGaps: false,
          value: (_, v) => (v == null ? '—' : `${v.toFixed(1)}°`),
        });
      }
      if (visibleS.s22) {
        series.push({
          label: '∠S₂₂ (°)',
          stroke: CHART_COLORS.s22,
          width: 1.3,
          dash: [3, 3],
          spanGaps: false,
          value: (_, v) => (v == null ? '—' : `${v.toFixed(1)}°`),
        });
      }
      if (cmpId) {
        if (visibleS.s21) {
          series.push({
            label: `∠S₂₁ (${cmpId})`,
            stroke: CHART_COLORS.compareS21,
            width: 1.5,
            dash: [6, 4],
            spanGaps: false,
            value: (_, v) => (v == null ? '—' : `${v.toFixed(1)}°`),
          });
        }
        if (visibleS.s11) {
          series.push({
            label: `∠S₁₁ (${cmpId})`,
            stroke: CHART_COLORS.compareS11,
            width: 1.2,
            dash: [6, 4],
            spanGaps: false,
            value: (_, v) => (v == null ? '—' : `${v.toFixed(1)}°`),
          });
        }
        if (visibleS.s22) {
          series.push({
            label: `∠S₂₂ (${cmpId})`,
            stroke: CHART_COLORS.compareS22,
            width: 1.2,
            dash: [6, 4],
            spanGaps: false,
            value: (_, v) => (v == null ? '—' : `${v.toFixed(1)}°`),
          });
        }
      }

      return {
        width,
        height,
        cursor: { sync: { key: 'sim-sparams', setSeries: false } },
        scales: {
          x: createNumericXScale(),
          y: createStaticYScale(-185, 185),
        },
        axes: [
          {
            ...baseAxisStyle(),
            label: 'Частота (ГГц)',
            values: (_, vals) => vals.map((v) => v.toFixed(3)),
          },
          {
            ...baseAxisStyle(),
            label: 'Фаза (°)',
            size: 54,
          },
        ],
        series,
      };
    },
    [visibleS.s21, visibleS.s11, visibleS.s22, cmpId],
  );

  const magData = useMemo<uPlot.AlignedData>(() => {
    if (!prediction) return [[]];
    const cols: (number[] | Float32Array | (number | null)[])[] = [prediction.f_ghz];
    if (visibleS.s21) cols.push(prediction.s21_db);
    if (visibleS.s11) cols.push(prediction.s11_db);
    if (visibleS.s22) cols.push(prediction.s22_db);
    if (comparePrediction) {
      if (visibleS.s21) cols.push(comparePrediction.s21_db);
      if (visibleS.s11) cols.push(comparePrediction.s11_db);
      if (visibleS.s22) cols.push(comparePrediction.s22_db);
    }
    return cols as uPlot.AlignedData;
  }, [prediction, comparePrediction, visibleS.s21, visibleS.s11, visibleS.s22]);

  const phaseData = useMemo<uPlot.AlignedData>(() => {
    if (!prediction) return [[]];
    const cols: (number[] | (number | null)[])[] = [prediction.f_ghz];
    if (visibleS.s21) cols.push(prediction.s21_phase_deg);
    if (visibleS.s11) cols.push(prediction.s11_phase_deg);
    if (visibleS.s22) cols.push(prediction.s22_phase_deg);
    if (comparePrediction) {
      if (visibleS.s21) cols.push(comparePrediction.s21_phase_deg);
      if (visibleS.s11) cols.push(comparePrediction.s11_phase_deg);
      if (visibleS.s22) cols.push(comparePrediction.s22_phase_deg);
    }
    return cols as uPlot.AlignedData;
  }, [prediction, comparePrediction, visibleS.s21, visibleS.s11, visibleS.s22]);

  const drawMagOverlay = useCallback(
    (u: uPlot) => {
      if (!prediction) return;
      const dpr = window.devicePixelRatio || 1;
      const { ctx, bbox } = u;

      ctx.save();
      ctx.beginPath();
      ctx.rect(bbox.left, bbox.top, bbox.width, bbox.height);
      ctx.clip();

      // Вертикальная линия центральной частоты f0
      const f0Px = u.valToPos(prediction.f0_ghz, 'x', true);
      if (Number.isFinite(f0Px)) {
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.5)';
        ctx.lineWidth = 1 * dpr;
        ctx.setLineDash([4 * dpr, 4 * dpr]);
        ctx.beginPath();
        ctx.moveTo(f0Px, bbox.top);
        ctx.lineTo(f0Px, bbox.top + bbox.height);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = 'rgba(148, 163, 184, 0.85)';
        ctx.font = `${10.5 * dpr}px ui-monospace, monospace`;
        ctx.fillText(`f₀ ${prediction.f0_ghz.toFixed(2)}`, f0Px + 4 * dpr, bbox.top + 13 * dpr);
      }

      if (showTz && visibleS.s21) {
        // Маркеры TZ модели сравнения (полые ромбы)
        if (comparePrediction) {
          for (const side of ['left', 'right'] as const) {
            for (const tz of comparePrediction.transmission_zeros[side]) {
              const px = u.valToPos(tz.freq_ghz, 'x', true);
              const py = u.valToPos(tz.depth_db, 'y', true);
              if (Number.isFinite(px) && Number.isFinite(py)) {
                drawDiamond(ctx, px, py, 5 * dpr, null, '#fde68a', 1.5 * dpr);
              }
            }
          }
        }

        // Основные маркеры TZ
        for (const side of ['left', 'right'] as const) {
          for (const tz of prediction.transmission_zeros[side]) {
            const px = u.valToPos(tz.freq_ghz, 'x', true);
            const py = u.valToPos(tz.depth_db, 'y', true);
            if (!Number.isFinite(px) || !Number.isFinite(py)) continue;

            const isHi =
              highlightedTz !== null &&
              highlightedTz.side === side &&
              highlightedTz.index === tz.index;

            if (isHi) {
              ctx.strokeStyle = 'rgba(245, 158, 11, 0.75)';
              ctx.lineWidth = 1.4 * dpr;
              ctx.setLineDash([4 * dpr, 3 * dpr]);
              ctx.beginPath();
              ctx.moveTo(px, bbox.top);
              ctx.lineTo(px, bbox.top + bbox.height);
              ctx.stroke();
              ctx.setLineDash([]);

              ctx.beginPath();
              ctx.arc(px, py, 10 * dpr, 0, Math.PI * 2);
              ctx.strokeStyle = 'rgba(251, 191, 36, 0.9)';
              ctx.lineWidth = 2 * dpr;
              ctx.stroke();

              drawDiamond(ctx, px, py, 6.5 * dpr, '#fbbf24', '#070d19', 1.6 * dpr);
            } else {
              drawDiamond(ctx, px, py, 5 * dpr, '#f59e0b', '#070d19', 1.2 * dpr);
            }
          }
        }
      }

      ctx.restore();
    },
    [prediction, comparePrediction, showTz, visibleS.s21, highlightedTz],
  );

  const handleUserZoom = useCallback(
    (min: number, max: number) => {
      setCustomXRange([min, max]);
    },
    [setCustomXRange],
  );

  const handleResetZoom = useCallback(() => {
    setZoomMode('full');
  }, [setZoomMode]);

  const handleMagPlotClick = useCallback(
    (u: uPlot, ev: MouseEvent) => {
      if (!prediction || !showTz || !visibleS.s21) return;
      const rect = u.over.getBoundingClientRect();
      const cx = ev.clientX - rect.left;
      const cy = ev.clientY - rect.top;

      let bestDist = 14;
      let best: { side: 'left' | 'right'; index: number; freq_ghz: number; depth_db: number } | null = null;

      for (const side of ['left', 'right'] as const) {
        for (const tz of prediction.transmission_zeros[side]) {
          const px = u.valToPos(tz.freq_ghz, 'x', false);
          const py = u.valToPos(tz.depth_db, 'y', false);
          if (!Number.isFinite(px) || !Number.isFinite(py)) continue;
          const dist = Math.hypot(cx - px, cy - py);
          if (dist <= bestDist) {
            bestDist = dist;
            best = { side, index: tz.index, freq_ghz: tz.freq_ghz, depth_db: tz.depth_db };
          }
        }
      }

      if (best) {
        setHighlightedTz(best);
        if (onTzClick) {
          onTzClick(best);
        } else {
          setTzDrawerOpen(true);
        }
      }
    },
    [prediction, showTz, visibleS.s21, setHighlightedTz, onTzClick, setTzDrawerOpen],
  );

  if (!prediction) {
    return (
      <div className="stack" style={{ gap: 10 }}>
        {showMag ? <div className="skeleton" style={{ height: magHeight + 36 }} /> : null}
        {showPhase ? <div className="skeleton" style={{ height: phaseHeight + 36 }} /> : null}
      </div>
    );
  }

  const overlayKey = `${showTz}-${visibleS.s21}-${highlightedTz?.side ?? ''}-${highlightedTz?.index ?? ''}`;

  return (
    <div className="stack" style={{ gap: 10 }}>
      {showMag ? (
        <div className="plot-card">
          <div className="plot-card-header">
            <span className="plot-card-title">АЧХ |S| (дБ) · выделите область для зума, двойной клик — сброс</span>
            <span className="muted mono" style={{ fontSize: 11 }}>
              {xRange[0].toFixed(3)}–{xRange[1].toFixed(3)} ГГц
            </span>
          </div>
          <UPlotChart
            structureKey={`mag-${structureKey}`}
            buildOptions={buildMagOptions}
            data={magData}
            height={magHeight}
            xRange={xRange}
            resetScalesOnDataChange={false}
            onDrawOverlay={drawMagOverlay}
            overlayVersion={overlayKey}
            onUserZoom={handleUserZoom}
            onResetZoom={handleResetZoom}
            onPlotClick={handleMagPlotClick}
          />
        </div>
      ) : null}

      {showPhase ? (
        <div className="plot-card">
          <div className="plot-card-header">
            <span className="plot-card-title">ФЧХ ∠S (°) без скачков ±180°</span>
            <span className="muted mono" style={{ fontSize: 11 }}>
              синхронный курсор с АЧХ
            </span>
          </div>
          <UPlotChart
            structureKey={`phase-${structureKey}`}
            buildOptions={buildPhaseOptions}
            data={phaseData}
            height={phaseHeight}
            xRange={xRange}
            resetScalesOnDataChange={false}
            onUserZoom={handleUserZoom}
            onResetZoom={handleResetZoom}
          />
        </div>
      ) : null}
    </div>
  );
});
