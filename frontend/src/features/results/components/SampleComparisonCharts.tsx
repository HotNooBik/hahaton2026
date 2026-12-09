import { memo, useCallback, useMemo } from 'react';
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

export const SampleComparisonCharts = memo(function SampleComparisonCharts({
  detail,
  visibleS,
  showTz,
  zoomMode,
  customXRange,
  onUserZoom,
  onResetZoom,
}: SampleComparisonChartsProps) {
  const xRange = useMemo(
    () => resolveXRange(zoomMode, detail.f_ghz, customXRange),
    [zoomMode, detail.f_ghz, customXRange],
  );

  const structureKey = `${visibleS.s21}-${visibleS.s11}-${visibleS.s22}`;

  const buildMagOptions = useCallback(
    (width: number, height: number): uPlot.Options => {
      const series: uPlot.Series[] = [{ label: 'f (ГГц)', value: (_, v) => (v == null ? '—' : `${v.toFixed(4)}`) }];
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
    [visibleS.s21, visibleS.s11, visibleS.s22],
  );

  const buildPhaseOptions = useCallback(
    (width: number, height: number): uPlot.Options => {
      const series: uPlot.Series[] = [{ label: 'f (ГГц)', value: (_, v) => (v == null ? '—' : `${v.toFixed(4)}`) }];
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
    [visibleS.s21, visibleS.s11, visibleS.s22],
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
    if (visibleS.s21) cols.push(detail.true.s21_db, detail.pred.s21_db);
    if (visibleS.s11) cols.push(detail.true.s11_db, detail.pred.s11_db);
    if (visibleS.s22) cols.push(detail.true.s22_db, detail.pred.s22_db);
    return cols as uPlot.AlignedData;
  }, [detail, visibleS]);

  const phaseData = useMemo<uPlot.AlignedData>(() => {
    const cols: (number[] | (number | null)[])[] = [detail.f_ghz];
    if (visibleS.s21) cols.push(detail.true.s21_phase_deg, detail.pred.s21_phase_deg);
    if (visibleS.s11) cols.push(detail.true.s11_phase_deg, detail.pred.s11_phase_deg);
    if (visibleS.s22) cols.push(detail.true.s22_phase_deg, detail.pred.s22_phase_deg);
    return cols as uPlot.AlignedData;
  }, [detail, visibleS]);

  const errData = useMemo<uPlot.AlignedData>(() => {
    const cols: number[][] = [detail.f_ghz];
    if (visibleS.s21) cols.push(detail.complex_error.s21);
    if (visibleS.s11) cols.push(detail.complex_error.s11);
    if (visibleS.s22) cols.push(detail.complex_error.s22);
    cols.push(detail.complex_error.rms);
    return cols as uPlot.AlignedData;
  }, [detail, visibleS]);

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
      };

      drawVLine(detail.f0_ghz, 'rgba(148,163,184,0.55)', [4, 4], 1);

      if (showTz && visibleS.s21) {
        for (const side of ['left', 'right'] as const) {
          for (const tz of detail.true.transmission_zeros[side]) {
            drawVLine(tz.freq_ghz, 'rgba(56,189,248,0.75)', [6, 3, 2, 3], 1.1);
          }
          for (const tz of detail.pred.transmission_zeros[side]) {
            drawVLine(tz.freq_ghz, 'rgba(245,158,11,0.85)', [2, 3], 1.3);
          }
        }
      }
      ctx.setLineDash([]);
      ctx.restore();
    },
    [detail, showTz, visibleS.s21],
  );

  const renderTzSide = (
    title: string,
    trueList: readonly TransmissionZero[],
    predList: readonly TransmissionZero[],
  ) => (
    <div>
      <div className="tz-section-title">
        <span>{title}</span>
        <span className="mono">
          {trueList.length} / {predList.length}
        </span>
      </div>
      <div className="stack" style={{ gap: 6 }}>
        <div className="card" style={{ padding: '7px 9px', borderRadius: 8 }}>
          <div className="muted" style={{ fontSize: 10.5, marginBottom: 4 }}>
            Целевой (EM)
          </div>
          {!trueList.length ? (
            <div className="muted" style={{ fontSize: 11 }}>
              — нет —
            </div>
          ) : (
            trueList.map((tz, i) => (
              <div key={`t-${tz.index}`} className="row-wrap mono" style={{ justifyContent: 'space-between', fontSize: 11.5 }}>
                <span style={{ color: '#38bdf8' }}>
                  T{i + 1}: {tz.freq_ghz.toFixed(4)} ГГц
                </span>
                <span>{tz.depth_db.toFixed(1)} дБ</span>
              </div>
            ))
          )}
        </div>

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
              const diffMhz = findNearestTzDiffMhz(tz, trueList);
              return (
                <div key={`p-${tz.index}`} className="row-wrap mono" style={{ justifyContent: 'space-between', fontSize: 11.5 }}>
                  <span style={{ color: '#f59e0b' }}>
                    P{i + 1}: {tz.freq_ghz.toFixed(4)}
                  </span>
                  <span>
                    {tz.depth_db.toFixed(1)} дБ
                    {diffMhz !== null ? ` (${diffMhz >= 0 ? '+' : ''}${diffMhz.toFixed(1)} МГц)` : ''}
                  </span>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );

  const overlayKey = `${showTz}-${visibleS.s21}`;

  return (
    <div className="charts-with-tz">
      <div className="stack" style={{ gap: 10 }}>
        <div className="plot-card">
          <div className="plot-card-header">
            <span className="plot-card-title">АЧХ |S| (дБ) — Целевой (сплошная) vs Предсказанный (пунктир)</span>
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
          />
        </div>

        <div className="plot-card">
          <div className="plot-card-header">
            <span className="plot-card-title">ФЧХ ∠S (°) — Целевой vs Предсказанный</span>
          </div>
          <UPlotChart
            structureKey={`cmp-phase-${structureKey}`}
            buildOptions={buildPhaseOptions}
            data={phaseData}
            height={270}
            xRange={xRange}
            resetScalesOnDataChange={false}
            onUserZoom={onUserZoom}
            onResetZoom={onResetZoom}
          />
        </div>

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
      </div>

      <aside className="tz-panel">
        <div className="row-wrap" style={{ justifyContent: 'space-between' }}>
          <div style={{ fontSize: 13.5, fontWeight: 650 }}>Нули передачи (True / Pred)</div>
          <Badge className="mono">
            {detail.true.transmission_zeros.left.length + detail.true.transmission_zeros.right.length} /{' '}
            {detail.pred.transmission_zeros.left.length + detail.pred.transmission_zeros.right.length}
          </Badge>
        </div>
        <div className="muted" style={{ fontSize: 11.5 }}>
          Голубой штрих-пунктир — целевой EM; янтарный пунктир — предсказание модели.
        </div>
        {renderTzSide('Левый склон', detail.true.transmission_zeros.left, detail.pred.transmission_zeros.left)}
        {renderTzSide('Правый склон', detail.true.transmission_zeros.right, detail.pred.transmission_zeros.right)}
      </aside>
    </div>
  );
});
