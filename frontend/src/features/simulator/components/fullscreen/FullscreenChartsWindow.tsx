import { memo, useEffect, useRef, useState, type RefObject } from 'react';

import type { PredictResponse } from '@/api/types';
import { SParamToggleBar } from '@/components/ui/SParamToggleBar';
import { useSimulatorStore } from '@/store/simulatorStore';

import { SParamCharts } from '../SParamCharts';
import { TransmissionZerosPanel } from '../TransmissionZerosPanel';
import { DesktopWindow } from './DesktopWindow';

export interface ChartsWindowState {
  id: string;
  x: number;
  y: number;
  width: number;
  height: number;
  zIndex: number;
  minimized: boolean;
  maximized: boolean;
}

type ChartMode = 'both' | 'mag' | 'phase';

interface FullscreenChartsWindowProps {
  win: ChartsWindowState;
  focused: boolean;
  containerRef: RefObject<HTMLDivElement | null>;
  dockTargetRef?: RefObject<HTMLElement | null>;
  prediction: PredictResponse | null;
  comparePrediction: PredictResponse | null;
  isFetching?: boolean;
  onFocus: () => void;
  onMove: (x: number, y: number) => void;
  onResizeRect: (rect: { x: number; y: number; width: number; height: number }) => void;
  onMinimize: () => void;
  onToggleMaximize: () => void;
}

const MODE_OPTIONS: { id: ChartMode; label: string }[] = [
  { id: 'mag', label: 'АЧХ |S|' },
  { id: 'phase', label: 'ФЧХ ∠S' },
  { id: 'both', label: 'Оба (прокрут)' },
];

const CARD_CHROME_PX = 82;
const STACK_GAP_PX = 10;

export const FullscreenChartsWindow = memo(function FullscreenChartsWindow({
  win,
  focused,
  containerRef,
  dockTargetRef,
  prediction,
  comparePrediction,
  isFetching = false,
  onFocus,
  onMove,
  onResizeRect,
  onMinimize,
  onToggleMaximize,
}: FullscreenChartsWindowProps) {
  const [mode, setMode] = useState<ChartMode>('both');
  const [showTzPanel, setShowTzPanel] = useState(false);
  const [availHeight, setAvailHeight] = useState(0);

  const scrollAreaRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = scrollAreaRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const h = Math.floor(entry.contentRect.height);
      if (h > 0) {
        setAvailHeight(h);
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const visibleS = useSimulatorStore((s) => s.visibleS);
  const showTz = useSimulatorStore((s) => s.showTz);
  const zoomMode = useSimulatorStore((s) => s.zoomMode);
  const customXRange = useSimulatorStore((s) => s.customXRange);

  const toggleSParam = useSimulatorStore((s) => s.toggleSParam);
  const toggleShowTz = useSimulatorStore((s) => s.toggleShowTz);
  const showAllSParams = useSimulatorStore((s) => s.showAllSParams);
  const setZoomMode = useSimulatorStore((s) => s.setZoomMode);
  const setCustomXRange = useSimulatorStore((s) => s.setCustomXRange);

  let magHeightOverride: number;
  let phaseHeightOverride: number;
  if (mode === 'mag') {
    magHeightOverride = Math.max(
      210,
      availHeight > 0 ? Math.floor(availHeight - CARD_CHROME_PX) : win.maximized ? 460 : 280,
    );
    phaseHeightOverride = 190;
  } else if (mode === 'phase') {
    magHeightOverride = 230;
    phaseHeightOverride = Math.max(
      195,
      availHeight > 0 ? Math.floor(availHeight - CARD_CHROME_PX) : win.maximized ? 440 : 280,
    );
  } else {
    const usable = availHeight > 0 ? availHeight - 2 * CARD_CHROME_PX - STACK_GAP_PX : 0;
    magHeightOverride = usable > 0 ? Math.max(205, Math.floor(usable * 0.55)) : 225;
    phaseHeightOverride = usable > 0 ? Math.max(175, Math.floor(usable * 0.45)) : 185;
  }

  const leftTzCount = prediction?.transmission_zeros.left.length ?? 0;
  const rightTzCount = prediction?.transmission_zeros.right.length ?? 0;
  const isNarrowLayout = !win.maximized && win.width < 620;

  return (
    <DesktopWindow
      id={win.id}
      title="Графики АЧХ / ФЧХ"
      icon="📈"
      x={win.x}
      y={win.y}
      width={win.width}
      height={win.height}
      minWidth={380}
      minHeight={260}
      zIndex={win.zIndex}
      minimized={win.minimized}
      maximized={win.maximized}
      resizable
      focused={focused}
      containerRef={containerRef}
      dockTargetRef={dockTargetRef}
      onFocus={onFocus}
      onMove={onMove}
      onResizeRect={onResizeRect}
      onMinimize={onMinimize}
      onToggleMaximize={onToggleMaximize}
    >
      <div className="fs-charts-toolbar">
        <div className="row-wrap" style={{ justifyContent: 'space-between', gap: 8 }}>
          <div className="segmented" role="group" aria-label="Режим графиков">
            {MODE_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                className={`segmented-btn${mode === opt.id ? ' active' : ''}`}
                onClick={() => setMode(opt.id)}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <div className="row-wrap" style={{ gap: 6 }}>
            {prediction ? (
              <span className="badge mono" style={{ fontSize: 10.5 }}>
                |S₂₁| {prediction.s21_f0_db.toFixed(2)} дБ
              </span>
            ) : null}
            <button
              type="button"
              className={`pill mono${showTzPanel ? ' active' : ''}`}
              style={{ fontSize: 11, padding: '3px 8px' }}
              onClick={() => setShowTzPanel((v) => !v)}
              title="Показать или скрыть список нулей передачи (TZ)"
            >
              TZ {leftTzCount}/{rightTzCount}
            </button>
          </div>
        </div>

        <SParamToggleBar
          visibleS={visibleS}
          showTz={showTz}
          onToggleS={toggleSParam}
          onToggleTz={toggleShowTz}
          onShowAll={showAllSParams}
          zoomMode={zoomMode}
          hasCustomZoom={customXRange !== null}
          onZoomChange={setZoomMode}
          onResetCustomZoom={() => setCustomXRange(null)}
        />
      </div>

      <div className={`fs-charts-content${isNarrowLayout ? ' is-narrow' : ''}`}>
        <div ref={scrollAreaRef} className={`fs-charts-scroll${isFetching ? ' is-fetching' : ''}`}>
          <SParamCharts
            compact
            prediction={prediction}
            comparePrediction={comparePrediction}
            chartMode={mode}
            magHeightOverride={magHeightOverride}
            phaseHeightOverride={phaseHeightOverride}
            onTzClick={() => setShowTzPanel(true)}
          />
        </div>

        {isFetching ? (
          <div className="fs-charts-loading-overlay" aria-hidden="true">
            <div className="fs-charts-spinner-pill">
              <span className="fs-charts-spinner" />
              <span>Расчёт…</span>
            </div>
          </div>
        ) : null}

        {showTzPanel ? (
          <div className="fs-charts-tz-pane">
            <TransmissionZerosPanel
              prediction={prediction}
              comparePrediction={comparePrediction}
              onClose={() => setShowTzPanel(false)}
            />
          </div>
        ) : null}
      </div>
    </DesktopWindow>
  );
});
