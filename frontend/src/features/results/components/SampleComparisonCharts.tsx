import { memo, useCallback, useMemo, useState } from 'react';
import type uPlot from 'uplot';

import type { EvalSampleDetail, TransmissionZero } from '@/api/types';
import { UPlotChart } from '@/components/charts/UPlotChart';
import {
  baseAxisStyle,
  CHART_COLORS,
  createNumericXScale,
  createStaticYScale,
} from '@/components/charts/uplotTheme';
import { Badge } from '@/components/ui/Badge';
import {
  findNearestTzDiffMhz,
  resolveXRange,
  type TzSide,
  type VisibleSParams,
  type ZoomMode,
} from '@/domain/sparamMetrics';

interface SampleComparisonChartsProps {
  detail: EvalSampleDetail;
  visibleS: VisibleSParams;
  showTz: boolean;
  zoomMode: ZoomMode;
  customXRange: [number, number] | null;
  onUserZoom: (min: number, max: number) => void;
  onResetZoom: () => void;
}

interface HoveredCompareTz {
  kind: 'true' | 'pred';
  side: TzSide;
  index: number;
}

function drawDiamond(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  r: number,
  fill: string,
  stroke: string,
  lineWidth: number,
) {
  ctx.beginPath();
  ctx.moveTo(cx, cy - r);
  ctx.lineTo(cx + r, cy);
  ctx.lineTo(cx, cy + r);
  ctx.lineTo(cx - r, cy);
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = lineWidth;
  ctx.stroke();
}

function drawCircle(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  r: number,
  fill: string,
  stroke: string,
  lineWidth: number,
) {
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = lineWidth;
  ctx.stroke();
}

export const SampleComparisonCharts = memo(function SampleComparisonCharts({
  detail,
  visibleS,
  showTz,
  zoomMode,
  customXRange,
  onUserZoom,
  onResetZoom,
}: SampleComparisonChartsProps) {
  const [hoveredTz, setHoveredTz] = useState<HoveredCompareTz | null>(null);
  const hasTrue = detail.has_ground_truth !== false && detail.true !== null;

  const xRange = useMemo(
    () => resolveXRange(zoomMode, detail.f_ghz, customXRange),
    [zoomMode, detail.f_ghz, customXRange],
  );

  const structureKey = `${hasTrue ? 'gt' : 'pred'}-${visibleS.s21}-${visibleS.s11}-${visibleS.s22}`;

  const buildMagOptions = useCallback(
    (width: number, height: number): uPlot.Options => {
      const series: uPlot.Series[] = [{ label: 'f (ГГц)', value: (_, v) => (v == null ? '—' : `${v.toFixed(4)}`) }];
      if (hasTrue) {
        if (visibleS.s21) {
          series.push(
            { label: '|S₂₁| true', stroke: CHART_COLORS.s21, width: 2.2 },
            { label: '|S₂₁| pred', stroke: '#f59e0b', width: 1.8, dash: [6, 4] },
          );
        }
        if (visibleS.s11) {
          series.push(
            { label: '|S₁₁| true', stroke: CHART_COLORS.s11, width: 1.6 },
            { label: '|S₁₁| pred', stroke: '#fb7185', width: 1.4, dash: [6, 4] },
          );
        }
        if (visibleS.s22) {
          series.push(
            { label: '|S₂₂| true', stroke: CHART_COLORS.s22, width: 1.4 },
            { label: '|S₂₂| pred', stroke: '#d8b4fe', width: 1.3, dash: [6, 4] },
          );
        }
      } else {
        if (visibleS.s21) series.push({ label: '|S₂₁| pred', stroke: CHART_COLORS.s21, width: 2.2 });
        if (visibleS.s11) series.push({ label: '|S₁₁| pred', stroke: CHART_COLORS.s11, width: 1.6 });
        if (visibleS.s22) series.push({ label: '|S₂₂| pred', stroke: CHART_COLORS.s22, width: 1.5 });
      }
      return {
        width,
        height,
        cursor: { sync: { key: 'results-sample', setSeries: false } },
        scales: { x: createNumericXScale(), y: createStaticYScale(-90, 3) },
        axes: [
          { ...baseAxisStyle(), label: 'Частота (ГГц)', values: (_, vals) => vals.map((v) => v.toFixed(3)) },
          { ...baseAxisStyle(), label: 'Модуль (дБ)', size: 54 },
        ],
        series,
      };
    },
    [hasTrue, visibleS.s21, visibleS.s11, visibleS.s22],
  );

  const buildPhaseOptions = useCallback(
    (width: number, height: number): uPlot.Options => {
      const series: uPlot.Series[] = [{ label: 'f (ГГц)', value: (_, v) => (v == null ? '—' : `${v.toFixed(4)}`) }];
      if (hasTrue) {
        if (visibleS.s21) {
          series.push(
            { label: '∠S₂₁ true', stroke: CHART_COLORS.s21, width: 1.9, spanGaps: false },
            { label: '∠S₂₁ pred', stroke: '#f59e0b', width: 1.6, dash: [6, 4], spanGaps: false },
          );
        }
        if (visibleS.s11) {
          series.push(
            { label: '∠S₁₁ true', stroke: CHART_COLORS.s11, width: 1.4, spanGaps: false },
            { label: '∠S₁₁ pred', stroke: '#fb7185', width: 1.3, dash: [6, 4], spanGaps: false },
          );
        }
        if (visibleS.s22) {
          series.push(
            { label: '∠S₂₂ true', stroke: CHART_COLORS.s22, width: 1.3, spanGaps: false },
            { label: '∠S₂₂ pred', stroke: '#d8b4fe', width: 1.2, dash: [6, 4], spanGaps: false },
          );
        }
      } else {
        if (visibleS.s21) series.push({ label: '∠S₂₁ pred', stroke: CHART_COLORS.s21, width: 1.9, spanGaps: false });
        if (visibleS.s11) series.push({ label: '∠S₁₁ pred', stroke: CHART_COLORS.s11, width: 1.5, spanGaps: false });
        if (visibleS.s22) series.push({ label: '∠S₂₂ pred', stroke: CHART_COLORS.s22, width: 1.4, spanGaps: false });
      }
      return {
        width,
        height,
        cursor: { sync: { key: 'results-sample', setSeries: false } },
        scales: { x: createNumericXScale(), y: createStaticYScale(-185, 185) },
        axes: [
          { ...baseAxisStyle(), label: 'Частота (ГГц)', values: (_, vals) => vals.map((v) => v.toFixed(3)) },
          { ...baseAxisStyle(), label: 'Фаза (°)', size: 54 },
        ],
        series,
      };
    },
    [hasTrue, visibleS.s21, visibleS.s11, visibleS.s22],
  );

  const buildErrOptions = useCallback(
    (width: number, height: number): uPlot.Options => {
      const series: uPlot.Series[] = [{ label: 'f (ГГц)', value: (_, v) => (v == null ? '—' : `${v.toFixed(4)}`) }];
      if (visibleS.s21) series.push({ label: '|ΔS₂₁|', stroke: CHART_COLORS.s21, width: 1.6 });
      if (visibleS.s11) series.push({ label: '|ΔS₁₁|', stroke: CHART_COLORS.s11, width: 1.4 });
      if (visibleS.s22) series.push({ label: '|ΔS₂₂|', stroke: CHART_COLORS.s22, width: 1.4 });
      series.push({ label: 'RMS |ΔS|', stroke: '#f59e0b', width: 1.9 });
      return {
        width,
        height,
        cursor: { sync: { key: 'results-sample', setSeries: false } },
        scales: { x: createNumericXScale(), y: { auto: true } },
        axes: [
          { ...baseAxisStyle(), label: 'Частота (ГГц)', values: (_, vals) => vals.map((v) => v.toFixed(3)) },
          { ...baseAxisStyle(), label: '|ΔS|', size: 54 },
        ],
        series,
      };
    },
    [visibleS.s21, visibleS.s11, visibleS.s22],
  );

  const magData = useMemo<uPlot.AlignedData>(() => {
    const cols: number[][] = [detail.f_ghz];
    if (hasTrue && detail.true) {
      if (visibleS.s21) cols.push(detail.true.s21_db, detail.pred.s21_db);
      if (visibleS.s11) cols.push(detail.true.s11_db, detail.pred.s11_db);
      if (visibleS.s22) cols.push(detail.true.s22_db, detail.pred.s22_db);
    } else {
      if (visibleS.s21) cols.push(detail.pred.s21_db);
      if (visibleS.s11) cols.push(detail.pred.s11_db);
      if (visibleS.s22) cols.push(detail.pred.s22_db);
    }
    return cols as uPlot.AlignedData;
  }, [detail, hasTrue, visibleS]);

  const phaseData = useMemo<uPlot.AlignedData>(() => {
    const cols: (number[] | (number | null)[])[] = [detail.f_ghz];
    if (hasTrue && detail.true) {
      if (visibleS.s21) cols.push(detail.true.s21_phase_deg, detail.pred.s21_phase_deg);
      if (visibleS.s11) cols.push(detail.true.s11_phase_deg, detail.pred.s11_phase_deg);
      if (visibleS.s22) cols.push(detail.true.s22_phase_deg, detail.pred.s22_phase_deg);
    } else {
      if (visibleS.s21) cols.push(detail.pred.s21_phase_deg);
      if (visibleS.s11) cols.push(detail.pred.s11_phase_deg);
      if (visibleS.s22) cols.push(detail.pred.s22_phase_deg);
    }
    return cols as uPlot.AlignedData;
  }, [detail, hasTrue, visibleS]);

  const errData = useMemo<uPlot.AlignedData>(() => {
    if (!hasTrue || !detail.complex_error) return [[]];
    const cols: number[][] = [detail.f_ghz];
    if (visibleS.s21) cols.push(detail.complex_error.s21);
    if (visibleS.s11) cols.push(detail.complex_error.s11);
    if (visibleS.s22) cols.push(detail.complex_error.s22);
    cols.push(detail.complex_error.rms);
    return cols as uPlot.AlignedData;
  }, [detail, hasTrue, visibleS]);

  const drawMagOverlay = useCallback(
    (u: uPlot) => {
      const dpr = window.devicePixelRatio || 1;
      const { ctx, bbox } = u;
      ctx.save();
      ctx.beginPath();
      ctx.rect(bbox.left, bbox.top, bbox.width, bbox.height);
      ctx.clip();

      const drawVLine = (freqGhz: number, stroke: string, dash: number[], width: number) => {
        const px = u.valToPos(freqGhz, 'x', true);
        if (!Number.isFinite(px)) return;
        ctx.strokeStyle = stroke;
        ctx.lineWidth = width * dpr;
        ctx.setLineDash(dash.map((d) => d * dpr));
        ctx.beginPath();
        ctx.moveTo(px, bbox.top);
        ctx.lineTo(px, bbox.top + bbox.height);
        ctx.stroke();
        ctx.setLineDash([]);
      };

      drawVLine(detail.f0_ghz, 'rgba(148,163,184,0.5)', [4, 4], 1);
      const f0Px = u.valToPos(detail.f0_ghz, 'x', true);
      if (Number.isFinite(f0Px)) {
        ctx.fillStyle = 'rgba(148, 163, 184, 0.85)';
        ctx.font = `${10.5 * dpr}px ui-monospace, monospace`;
        ctx.fillText(`f₀ ${detail.f0_ghz.toFixed(2)}`, f0Px + 4 * dpr, bbox.top + 13 * dpr);
      }

      if (showTz && visibleS.s21) {
        for (const side of ['left', 'right'] as const) {
          if (hasTrue && detail.true) {
            for (const tz of detail.true.transmission_zeros[side]) {
              const isHi =
                hoveredTz?.kind === 'true' && hoveredTz.side === side && hoveredTz.index === tz.index;
              drawVLine(
                tz.freq_ghz,
                isHi ? 'rgba(56,189,248,0.85)' : 'rgba(56,189,248,0.42)',
                [6, 3, 2, 3],
                isHi ? 1.5 : 1,
              );
              const px = u.valToPos(tz.freq_ghz, 'x', true);
              const py = u.valToPos(tz.depth_db, 'y', true);
              if (!Number.isFinite(px) || !Number.isFinite(py)) continue;
              if (isHi) {
                ctx.beginPath();
                ctx.arc(px, py, 10 * dpr, 0, Math.PI * 2);
                ctx.strokeStyle = 'rgba(56, 189, 248, 0.9)';
                ctx.lineWidth = 2 * dpr;
                ctx.stroke();
              }
              drawCircle(ctx, px, py, (isHi ? 6 : 4.6) * dpr, '#38bdf8', '#070d19', 1.4 * dpr);
            }
          }

          for (const tz of detail.pred.transmission_zeros[side]) {
            const isHi =
              hoveredTz?.kind === 'pred' && hoveredTz.side === side && hoveredTz.index === tz.index;
            drawVLine(
              tz.freq_ghz,
              isHi ? 'rgba(251,191,36,0.92)' : 'rgba(245,158,11,0.52)',
              [2, 3],
              isHi ? 1.6 : 1.1,
            );
            const px = u.valToPos(tz.freq_ghz, 'x', true);
            const py = u.valToPos(tz.depth_db, 'y', true);
            if (!Number.isFinite(px) || !Number.isFinite(py)) continue;
            if (isHi) {
              ctx.beginPath();
              ctx.arc(px, py, 10.5 * dpr, 0, Math.PI * 2);
              ctx.strokeStyle = 'rgba(251, 191, 36, 0.92)';
              ctx.lineWidth = 2 * dpr;
              ctx.stroke();
            }
            drawDiamond(ctx, px, py, (isHi ? 7 : 5.5) * dpr, '#f59e0b', '#070d19', 1.4 * dpr);
          }
        }
      }
      ctx.setLineDash([]);
      ctx.restore();
    },
    [detail, hasTrue, showTz, visibleS.s21, hoveredTz],
  );

  const drawPhaseOverlay = useCallback(
    (u: uPlot) => {
      const dpr = window.devicePixelRatio || 1;
      const { ctx, bbox } = u;
      ctx.save();
      ctx.beginPath();
      ctx.rect(bbox.left, bbox.top, bbox.width, bbox.height);
      ctx.clip();

      const drawVLine = (freqGhz: number, stroke: string, dash: number[], width: number) => {
        const px = u.valToPos(freqGhz, 'x', true);
        if (!Number.isFinite(px)) return;
        ctx.strokeStyle = stroke;
        ctx.lineWidth = width * dpr;
        ctx.setLineDash(dash.map((d) => d * dpr));
        ctx.beginPath();
        ctx.moveTo(px, bbox.top);
        ctx.lineTo(px, bbox.top + bbox.height);
        ctx.stroke();
        ctx.setLineDash([]);
      };

      drawVLine(detail.f0_ghz, 'rgba(148,163,184,0.45)', [4, 4], 1);

      if (showTz && visibleS.s21) {
        for (const side of ['left', 'right'] as const) {
          if (hasTrue && detail.true) {
            for (const tz of detail.true.transmission_zeros[side]) {
              const isHi =
                hoveredTz?.kind === 'true' && hoveredTz.side === side && hoveredTz.index === tz.index;
              drawVLine(
                tz.freq_ghz,
                isHi ? 'rgba(56,189,248,0.85)' : 'rgba(56,189,248,0.38)',
                [6, 3, 2, 3],
                isHi ? 1.5 : 1,
              );
              const phaseVal = detail.true.s21_phase_deg[tz.index];
              if (typeof phaseVal === 'number' && Number.isFinite(phaseVal)) {
                const px = u.valToPos(tz.freq_ghz, 'x', true);
                const py = u.valToPos(phaseVal, 'y', true);
                if (Number.isFinite(px) && Number.isFinite(py)) {
                  drawCircle(ctx, px, py, (isHi ? 5.5 : 4) * dpr, '#38bdf8', '#070d19', 1.3 * dpr);
                }
              }
            }
          }

          for (const tz of detail.pred.transmission_zeros[side]) {
            const isHi =
              hoveredTz?.kind === 'pred' && hoveredTz.side === side && hoveredTz.index === tz.index;
            drawVLine(
              tz.freq_ghz,
              isHi ? 'rgba(251,191,36,0.92)' : 'rgba(245,158,11,0.48)',
              [2, 3],
              isHi ? 1.6 : 1.1,
            );
            const phaseVal = detail.pred.s21_phase_deg[tz.index];
            if (typeof phaseVal === 'number' && Number.isFinite(phaseVal)) {
              const px = u.valToPos(tz.freq_ghz, 'x', true);
              const py = u.valToPos(phaseVal, 'y', true);
              if (Number.isFinite(px) && Number.isFinite(py)) {
                drawDiamond(ctx, px, py, (isHi ? 6.5 : 4.8) * dpr, '#f59e0b', '#070d19', 1.3 * dpr);
              }
            }
          }
        }
      }

      ctx.setLineDash([]);
      ctx.restore();
    },
    [detail, hasTrue, showTz, visibleS.s21, hoveredTz],
  );

  const handleTzZoomToggle = useCallback(
    (freqGhz: number) => {
      const targetMin = freqGhz - 0.015;
      const targetMax = freqGhz + 0.015;
      if (
        customXRange &&
        Math.abs(customXRange[0] - targetMin) < 1e-4 &&
        Math.abs(customXRange[1] - targetMax) < 1e-4
      ) {
        onResetZoom();
      } else {
        onUserZoom(targetMin, targetMax);
      }
    },
    [customXRange, onResetZoom, onUserZoom],
  );

  const handleMagPlotClick = useCallback(
    (u: uPlot, ev: MouseEvent) => {
      if (!showTz || !visibleS.s21) return;
      const rect = u.over.getBoundingClientRect();
      const cx = ev.clientX - rect.left;
      const cy = ev.clientY - rect.top;

      let bestDist = 14;
      let best: { kind: 'true' | 'pred'; side: TzSide; index: number; freq_ghz: number } | null = null;

      for (const side of ['left', 'right'] as const) {
        for (const tz of detail.pred.transmission_zeros[side]) {
          const px = u.valToPos(tz.freq_ghz, 'x', false);
          const py = u.valToPos(tz.depth_db, 'y', false);
          if (!Number.isFinite(px) || !Number.isFinite(py)) continue;
          const dist = Math.hypot(cx - px, cy - py);
          if (dist <= bestDist) {
            bestDist = dist;
            best = { kind: 'pred', side, index: tz.index, freq_ghz: tz.freq_ghz };
          }
        }
        if (hasTrue && detail.true) {
          for (const tz of detail.true.transmission_zeros[side]) {
            const px = u.valToPos(tz.freq_ghz, 'x', false);
            const py = u.valToPos(tz.depth_db, 'y', false);
            if (!Number.isFinite(px) || !Number.isFinite(py)) continue;
            const dist = Math.hypot(cx - px, cy - py);
            if (dist <= bestDist) {
              bestDist = dist;
              best = { kind: 'true', side, index: tz.index, freq_ghz: tz.freq_ghz };
            }
          }
        }
      }

      if (best) {
        setHoveredTz({ kind: best.kind, side: best.side, index: best.index });
        handleTzZoomToggle(best.freq_ghz);
      }
    },
    [detail, hasTrue, showTz, visibleS.s21, handleTzZoomToggle],
  );

  const renderTzSide = (
    side: TzSide,
    title: string,
    trueList: readonly TransmissionZero[],
    predList: readonly TransmissionZero[],
  ) => (
    <div>
      <div className="tz-section-title">
        <span>{title}</span>
        <span className="mono">
          {hasTrue ? `${trueList.length} / ${predList.length}` : `${predList.length}`}
        </span>
      </div>
      <div className="stack" style={{ gap: 6 }}>
        {hasTrue ? (
          <div className="card" style={{ padding: '7px 9px', borderRadius: 8 }}>
            <div className="muted" style={{ fontSize: 10.5, marginBottom: 4 }}>
              Целевой (EM)
            </div>
            {!trueList.length ? (
              <div className="muted" style={{ fontSize: 11 }}>
                — нет —
              </div>
            ) : (
              trueList.map((tz, i) => {
                const isHi =
                  hoveredTz?.kind === 'true' && hoveredTz.side === side && hoveredTz.index === tz.index;
                return (
                  <button
                    key={`t-${tz.index}`}
                    type="button"
                    className={`cmp-tz-row mono${isHi ? ' is-active' : ''}`}
                    onMouseEnter={() => setHoveredTz({ kind: 'true', side, index: tz.index })}
                    onMouseLeave={() => setHoveredTz(null)}
                    onClick={() => handleTzZoomToggle(tz.freq_ghz)}
                    title="Клик — приблизить ±15 МГц вокруг TZ"
                  >
                    <span style={{ color: '#38bdf8' }}>
                      ● T{i + 1}: {tz.freq_ghz.toFixed(4)} ГГц
                    </span>
                    <span>{tz.depth_db.toFixed(1)} дБ</span>
                  </button>
                );
              })
            )}
          </div>
        ) : null}

        <div className="card" style={{ padding: '7px 9px', borderRadius: 8 }}>
          <div className="muted" style={{ fontSize: 10.5, marginBottom: 4 }}>
            Предсказание (модель)
          </div>
          {!predList.length ? (
            <div className="muted" style={{ fontSize: 11 }}>
              — нет —
            </div>
          ) : (
            predList.map((tz, i) => {
              const diffMhz = hasTrue ? findNearestTzDiffMhz(tz, trueList) : null;
              const isHi =
                hoveredTz?.kind === 'pred' && hoveredTz.side === side && hoveredTz.index === tz.index;
              return (
                <button
                  key={`p-${tz.index}`}
                  type="button"
                  className={`cmp-tz-row mono${isHi ? ' is-active' : ''}`}
                  onMouseEnter={() => setHoveredTz({ kind: 'pred', side, index: tz.index })}
                  onMouseLeave={() => setHoveredTz(null)}
                  onClick={() => handleTzZoomToggle(tz.freq_ghz)}
                  title="Клик — приблизить ±15 МГц вокруг TZ"
                >
                  <span style={{ color: '#f59e0b' }}>
                    ◆ P{i + 1}: {tz.freq_ghz.toFixed(4)} ГГц
                  </span>
                  <span>
                    {tz.depth_db.toFixed(1)} дБ
                    {diffMhz !== null ? ` (${diffMhz >= 0 ? '+' : ''}${diffMhz.toFixed(1)} МГц)` : ''}
                  </span>
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );

  const trueLeft = detail.true?.transmission_zeros.left ?? [];
  const trueRight = detail.true?.transmission_zeros.right ?? [];
  const predLeft = detail.pred.transmission_zeros.left;
  const predRight = detail.pred.transmission_zeros.right;

  const overlayKey = `${detail.model_id}-${detail.sample_id}-${hasTrue}-${showTz}-${visibleS.s21}-${hoveredTz?.kind ?? ''}-${hoveredTz?.side ?? ''}-${hoveredTz?.index ?? ''}`;

  return (
    <div className="charts-with-tz">
      <div className="stack" style={{ gap: 10 }}>
        <div className="plot-card">
          <div className="plot-card-header">
            <span className="plot-card-title">
              {hasTrue
                ? 'АЧХ |S| (дБ) — Целевой (сплошная) vs Предсказанный (пунктир)'
                : 'АЧХ |S| (дБ) — Прогноз модели'}
            </span>
          </div>
          <UPlotChart
            structureKey={`cmp-mag-${structureKey}`}
            buildOptions={buildMagOptions}
            data={magData}
            height={340}
            xRange={xRange}
            resetScalesOnDataChange={false}
            onDrawOverlay={drawMagOverlay}
            overlayVersion={overlayKey}
            onUserZoom={onUserZoom}
            onResetZoom={onResetZoom}
            onPlotClick={handleMagPlotClick}
          />
        </div>

        <div className="plot-card">
          <div className="plot-card-header">
            <span className="plot-card-title">
              {hasTrue ? 'ФЧХ ∠S (°) — Целевой vs Предсказанный' : 'ФЧХ ∠S (°) — Прогноз модели'}
            </span>
          </div>
          <UPlotChart
            structureKey={`cmp-phase-${structureKey}`}
            buildOptions={buildPhaseOptions}
            data={phaseData}
            height={270}
            xRange={xRange}
            resetScalesOnDataChange={false}
            onDrawOverlay={drawPhaseOverlay}
            overlayVersion={overlayKey}
            onUserZoom={onUserZoom}
            onResetZoom={onResetZoom}
          />
        </div>

        {hasTrue && detail.complex_error ? (
          <div className="plot-card">
            <div className="plot-card-header">
              <span className="plot-card-title">Линейная комплексная ошибка |S_pred(f) − S_true(f)|</span>
            </div>
            <UPlotChart
              structureKey={`cmp-err-${structureKey}`}
              buildOptions={buildErrOptions}
              data={errData}
              height={220}
              xRange={xRange}
              resetScalesOnDataChange
              onUserZoom={onUserZoom}
              onResetZoom={onResetZoom}
            />
          </div>
        ) : null}
      </div>

      <aside className="tz-panel">
        <div className="row-wrap" style={{ justifyContent: 'space-between' }}>
          <div style={{ fontSize: 13.5, fontWeight: 650 }}>
            {hasTrue ? 'Нули передачи (True / Pred)' : 'Нули передачи (прогноз)'}
          </div>
          <Badge className="mono">
            {hasTrue
              ? `${trueLeft.length + trueRight.length} / ${predLeft.length + predRight.length}`
              : `${predLeft.length + predRight.length}`}
          </Badge>
        </div>
        <div className="muted" style={{ fontSize: 11.5 }}>
          {hasTrue
            ? 'Голубой круг (●) — целевой EM; янтарный ромб (◆) — предсказание модели. Клик приближает ±15 МГц.'
            : 'Янтарный ромб (◆) — нули передачи прогноза модели. Клик приближает ±15 МГц.'}
        </div>
        {renderTzSide('left', 'Левый склон', trueLeft, predLeft)}
        {renderTzSide('right', 'Правый склон', trueRight, predRight)}
      </aside>
    </div>
  );
});
