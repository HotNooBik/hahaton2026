import { memo, type RefObject } from 'react';

import type { PredictResponse } from '@/api/types';
import { deltaCssClass, formatDeltaUm } from '@/domain/formatting';
import { useSimulatorStore } from '@/store/simulatorStore';

import { ParameterNumberInput } from '../ParameterNumberInput';
import { DesktopWindow } from './DesktopWindow';

export interface InspectorWindowState {
  id: string;
  paramName: string;
  x: number;
  y: number;
  width: number;
  height: number;
  zIndex: number;
  minimized: boolean;
  maximized: boolean;
  closing?: boolean;
}

interface FullscreenInspectorWindowProps {
  win: InspectorWindowState;
  focused: boolean;
  containerRef: RefObject<HTMLDivElement | null>;
  dockTargetRef?: RefObject<HTMLElement | null>;
  prediction: PredictResponse | null;
  onFocus: () => void;
  onMove: (x: number, y: number) => void;
  onMinimize: () => void;
  onClose?: () => void;
}

export const FullscreenInspectorWindow = memo(function FullscreenInspectorWindow({
  win,
  focused,
  containerRef,
  dockTargetRef,
  prediction,
  onFocus,
  onMove,
  onMinimize,
  onClose,
}: FullscreenInspectorWindowProps) {
  const { id: windowId, paramName } = win;

  const meta = useSimulatorStore((s) => s.paramMetas.find((m) => m.name === paramName));
  const value = useSimulatorStore((s) => s.params[paramName] ?? meta?.base_mm ?? 0);
  const baseVal = useSimulatorStore((s) => s.base[paramName] ?? meta?.base_mm ?? value);
  const setParam = useSimulatorStore((s) => s.setParam);
  const requestParamSweep = useSimulatorStore((s) => s.requestParamSweep);

  const delta = value - baseVal;
  const isOutOfBounds = meta
    ? value < meta.min_mm - 1e-6 || value > meta.max_mm + 1e-6
    : Math.abs(delta) > 0.050001;

  const clampedSliderVal = meta
    ? Math.max(meta.min_mm, Math.min(meta.max_mm, value))
    : value;

  const handleActivate = () => {
    onFocus();
    requestParamSweep(paramName);
  };

  return (
    <DesktopWindow
      id={windowId}
      title={`Инспектор: ${paramName}`}
      icon="🎛"
      x={win.x}
      y={win.y}
      width={win.width}
      height={win.height}
      minWidth={260}
      minHeight={160}
      zIndex={win.zIndex}
      minimized={win.minimized}
      maximized={false}
      closing={win.closing}
      resizable={false}
      autoHeight
      className="is-compact-inspector"
      focused={focused}
      containerRef={containerRef}
      dockTargetRef={dockTargetRef}
      onFocus={handleActivate}
      onMove={onMove}
      onMinimize={onMinimize}
      onClose={onClose}
    >
      <div className="fs-insp-body" onPointerDown={handleActivate}>
        {prediction ? (
          <div className="fs-insp-badges">
            <span className="badge mono" style={{ fontSize: 10.5 }}>
              |S₂₁| {prediction.s21_f0_db.toFixed(2)} дБ · TZ {prediction.transmission_zeros.left.length}/
              {prediction.transmission_zeros.right.length}
            </span>
          </div>
        ) : null}

        {meta ? (
          <>
            <div className="muted" style={{ fontSize: 11.5, lineHeight: 1.3 }}>
              {meta.label_ru}
            </div>

            <div className="row-wrap" style={{ justifyContent: 'space-between', fontSize: 12 }}>
              <span className="mono" style={{ fontWeight: 700 }}>
                {value.toFixed(4)} мм
              </span>
              <div className="row-wrap" style={{ gap: 6 }}>
                {isOutOfBounds ? <span className="fs-oob-pill">вне ±50</span> : null}
                <span className={`mono ${deltaCssClass(delta)}`} style={{ fontWeight: 700 }}>
                  {formatDeltaUm(delta)}
                </span>
              </div>
            </div>

            <input
              type="range"
              min={meta.min_mm}
              max={meta.max_mm}
              step={meta.step_mm}
              value={clampedSliderVal}
              aria-label={`Слайдер ${paramName}`}
              onPointerDown={handleActivate}
              onFocus={handleActivate}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                if (Number.isFinite(v)) setParam(paramName, v);
              }}
            />

            <div className="fs-insp-input-row">
              <ParameterNumberInput
                meta={meta}
                value={value}
                registryKey={win.minimized ? undefined : `fs:${windowId}`}
                onChange={(v) => setParam(paramName, v)}
                onInteract={handleActivate}
                ariaLabel={`Точное значение ${paramName}`}
              />
              <span className="muted mono" style={{ fontSize: 11, flexShrink: 0 }}>
                мм
              </span>
            </div>
          </>
        ) : (
          <div className="muted" style={{ fontSize: 12 }}>
            Параметр {paramName} не найден в конфигурации.
          </div>
        )}
      </div>
    </DesktopWindow>
  );
});
