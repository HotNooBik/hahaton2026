import { Suspense, lazy, memo, useEffect, useRef, useState, type PointerEvent } from 'react';

import type { PredictResponse } from '@/api/types';
import { ErrorBoundary } from '@/components/layout/ErrorBoundary';
import { deltaCssClass, deltaCssColor, formatDeltaUm } from '@/domain/formatting';
import { useSimulatorStore } from '@/store/simulatorStore';

import type { CameraPreset } from './Filter3DScene';

const Filter3DScene = lazy(() => import('./Filter3DScene'));

interface Filter3DViewportProps {
  compact?: boolean;
  prediction?: PredictResponse | null;
}

const PRESET_OPTIONS: { id: CameraPreset; label: string }[] = [
  { id: 'iso', label: 'Изометрия' },
  { id: 'top', label: 'Сверху' },
  { id: 'side', label: 'Сбоку' },
  { id: 'front', label: 'С торца' },
];

const HoverTooltip = memo(function HoverTooltip({ pointerPos }: { pointerPos: { x: number; y: number } }) {
  const hoveredElement = useSimulatorStore((s) => s.hoveredElement);
  const paramName = hoveredElement?.paramName ?? '';
  const hoveredMeta = useSimulatorStore((s) =>
    hoveredElement ? s.paramMetas.find((m) => m.name === hoveredElement.paramName) : undefined,
  );
  const hoveredVal = useSimulatorStore((s) => (paramName ? (s.params[paramName] ?? 0) : 0));
  const hoveredBase = useSimulatorStore((s) => (paramName ? (s.base[paramName] ?? 0) : 0));

  if (!hoveredElement) return null;

  const hoveredDelta = hoveredVal - hoveredBase;
  const hoveredPct = hoveredMeta
    ? Math.max(0, Math.min(100, ((hoveredVal - hoveredMeta.min_mm) / (hoveredMeta.max_mm - hoveredMeta.min_mm)) * 100))
    : 50;

  return (
    <div
      className="cad-tooltip"
      style={{
        left: pointerPos.x,
        top: pointerPos.y,
      }}
    >
      <div className="cad-tooltip-title">{hoveredElement.titleRu}</div>
      <div className="cad-tooltip-sub">
        <span className="mono" style={{ color: 'var(--s21)' }}>
          {hoveredElement.paramName}
        </span>
        {hoveredMeta ? ` · ${hoveredMeta.label_ru}` : ''}
      </div>
      {hoveredElement.subtitleRu ? (
        <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
          {hoveredElement.subtitleRu}
        </div>
      ) : null}

      <div className="cad-tooltip-grid">
        <span className="muted">Введено:</span>
        <span className="mono" style={{ fontWeight: 700 }}>
          {hoveredVal.toFixed(4)} мм
        </span>
        <span className="muted">Базовое:</span>
        <span className="mono">{hoveredBase.toFixed(4)} мм</span>
        <span className="muted">Отклонение Δ:</span>
        <span className={`mono ${deltaCssClass(hoveredDelta)}`} style={{ fontWeight: 700 }}>
          {formatDeltaUm(hoveredDelta)}
        </span>
      </div>

      <div className="cad-tooltip-bar" aria-hidden="true">
        <div className="cad-tooltip-bar-center" />
        <div
          className="cad-tooltip-bar-dot"
          style={{
            left: `${hoveredPct}%`,
            background: deltaCssColor(hoveredDelta),
          }}
        />
      </div>
      <div className="muted" style={{ fontSize: 10.5, marginTop: 6 }}>
        Клик — выбрать параметр для редактирования
      </div>
    </div>
  );
});

const FullscreenInspector = memo(function FullscreenInspector({
  prediction,
}: {
  prediction?: PredictResponse | null;
}) {
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const activeParam = useSimulatorStore((s) => s.activeParam);
  const activeMeta = useSimulatorStore((s) => s.paramMetas.find((m) => m.name === activeParam));
  const activeVal = useSimulatorStore((s) => s.params[activeParam] ?? activeMeta?.base_mm ?? 0);
  const activeBase = useSimulatorStore((s) => s.base[activeParam] ?? activeMeta?.base_mm ?? activeVal);
  const setParam = useSimulatorStore((s) => s.setParam);
  const requestParamSweep = useSimulatorStore((s) => s.requestParamSweep);

  const activeDelta = activeVal - activeBase;

  return (
    <div className="cad-fs-inspector">
      <div className="row-wrap" style={{ justifyContent: 'space-between', marginBottom: inspectorOpen ? 8 : 0 }}>
        <span className="mono" style={{ fontSize: 12, fontWeight: 650, color: 'var(--s21)' }}>
          Инспектор: {activeParam}
        </span>
        <div className="row-wrap" style={{ gap: 6 }}>
          {prediction ? (
            <span className="badge mono" style={{ fontSize: 10.5 }}>
              |S₂₁| {prediction.s21_f0_db.toFixed(2)} дБ · TZ {prediction.transmission_zeros.left.length}/
              {prediction.transmission_zeros.right.length}
            </span>
          ) : null}
          <button
            type="button"
            className="pill"
            style={{ padding: '2px 7px', fontSize: 11 }}
            onClick={() => setInspectorOpen((v) => !v)}
          >
            {inspectorOpen ? 'Свернуть' : 'Открыть'}
          </button>
        </div>
      </div>

      {inspectorOpen && activeMeta ? (
        <div className="stack" style={{ gap: 6 }}>
          <div className="muted" style={{ fontSize: 11 }}>
            {activeMeta.label_ru}
          </div>
          <div className="row-wrap" style={{ justifyContent: 'space-between', fontSize: 12 }}>
            <span className="mono">{activeVal.toFixed(4)} мм</span>
            <span className={`mono ${deltaCssClass(activeDelta)}`}>{formatDeltaUm(activeDelta)}</span>
          </div>
          <input
            type="range"
            min={activeMeta.min_mm}
            max={activeMeta.max_mm}
            step={activeMeta.step_mm}
            value={activeVal}
            onPointerDown={() => requestParamSweep(activeParam)}
            onFocus={() => requestParamSweep(activeParam)}
            onChange={(e) => setParam(activeParam, parseFloat(e.target.value))}
          />
          <input
            type="number"
            min={activeMeta.min_mm}
            max={activeMeta.max_mm}
            step={activeMeta.step_mm}
            value={activeVal.toFixed(4)}
            onPointerDown={() => requestParamSweep(activeParam)}
            onFocus={() => requestParamSweep(activeParam)}
            onChange={(e) => {
              const v = parseFloat(e.target.value);
              if (Number.isFinite(v)) setParam(activeParam, v);
            }}
          />
        </div>
      ) : null}
    </div>
  );
});

export const Filter3DViewport = memo(function Filter3DViewport({
  compact = false,
  prediction,
}: Filter3DViewportProps) {
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const [preset, setPreset] = useState<CameraPreset>('iso');
  const [resetNonce, setResetNonce] = useState(0);
  const [hoveringInteractive, setHoveringInteractive] = useState(false);
  const [pointerPos, setPointerPos] = useState<{ x: number; y: number }>({ x: 16, y: 16 });
  const [isNativeFs, setIsNativeFs] = useState(false);
  const [isFallbackFs, setIsFallbackFs] = useState(false);

  const exag = useSimulatorStore((s) => s.exag);
  const xray = useSimulatorStore((s) => s.xray);
  const setExag = useSimulatorStore((s) => s.setExag);
  const setXray = useSimulatorStore((s) => s.setXray);
  const setHoveredElement = useSimulatorStore((s) => s.setHoveredElement);

  const isFullscreen = isNativeFs || isFallbackFs;

  useEffect(() => {
    const onFsChange = () => {
      setIsNativeFs(document.fullscreenElement === viewportRef.current);
    };
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  useEffect(() => {
    if (!isFallbackFs) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setIsFallbackFs(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isFallbackFs]);

  const toggleFullscreen = async () => {
    const el = viewportRef.current;
    if (!el) return;

    if (isFullscreen) {
      if (document.fullscreenElement && document.exitFullscreen) {
        try {
          await document.exitFullscreen();
        } catch {
          // ignore
        }
      }
      setIsFallbackFs(false);
      return;
    }

    if (typeof el.requestFullscreen === 'function') {
      try {
        await el.requestFullscreen();
        return;
      } catch {
        // Fallback to CSS fixed fullscreen
      }
    }
    setIsFallbackFs(true);
  };

  const handlePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!hoveringInteractive) return;
    const el = viewportRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const rawX = e.clientX - rect.left + 16;
    const rawY = e.clientY - rect.top + 16;
    const maxX = Math.max(12, rect.width - 284);
    const maxY = Math.max(12, rect.height - 165);
    setPointerPos({
      x: Math.max(12, Math.min(maxX, rawX)),
      y: Math.max(12, Math.min(maxY, rawY)),
    });
  };

  const handleResetView = () => {
    setPreset('iso');
    setResetNonce((n) => n + 1);
  };

  return (
    <div
      ref={viewportRef}
      className={`cad-viewport${compact ? ' compact' : ''}${isFullscreen ? ' is-fullscreen' : ''}`}
      style={{ cursor: hoveringInteractive ? 'pointer' : 'grab' }}
      onPointerMove={handlePointerMove}
      onPointerLeave={() => {
        setHoveringInteractive(false);
        setHoveredElement(null);
      }}
    >
      <ErrorBoundary fallbackTitle="Ошибка 3D-рендера (WebGL)">
        <Suspense
          fallback={
            <div
              className="skeleton"
              style={{
                width: '100%',
                height: '100%',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: 'var(--muted)',
                fontSize: 13,
              }}
            >
              Загрузка 3D-сцены фильтра…
            </div>
          }
        >
          <Filter3DScene
            preset={preset}
            resetNonce={resetNonce}
            onHoveringChange={setHoveringInteractive}
          />
        </Suspense>
      </ErrorBoundary>

      {!isFullscreen ? (
        <div
          className="row-wrap"
          style={{ position: 'absolute', top: 10, right: 10, zIndex: 6, gap: 6 }}
        >
          {PRESET_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              className={`pill${preset === opt.id ? ' active' : ''}`}
              style={{ background: preset === opt.id ? undefined : 'rgba(7,13,25,0.78)' }}
              onClick={() => {
                setPreset(opt.id);
                setResetNonce((n) => n + 1);
              }}
            >
              {opt.label}
            </button>
          ))}
          <button
            type="button"
            className="btn btn-sm"
            style={{ background: 'rgba(7,13,25,0.85)' }}
            onClick={handleResetView}
            title="Сбросить камеру"
          >
            Сброс вида
          </button>
          <button
            type="button"
            className="btn btn-sm btn-primary"
            onClick={() => void toggleFullscreen()}
            title="Открыть 3D-модель во весь экран"
          >
            ⛶ Во весь экран
          </button>
        </div>
      ) : null}

      {isFullscreen ? (
        <div className="cad-fs-hud">
          <div className="row-wrap" style={{ gap: 6 }}>
            <span className="mono" style={{ fontSize: 12.5, fontWeight: 650, color: '#f8fafc', marginRight: 4 }}>
              3D СВЧ-фильтр (8 × 16 мм)
            </span>
            {PRESET_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                className={`pill${preset === opt.id ? ' active' : ''}`}
                onClick={() => {
                  setPreset(opt.id);
                  setResetNonce((n) => n + 1);
                }}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <div className="row-wrap" style={{ gap: 8 }}>
            <div className="segmented">
              <button
                type="button"
                className={`segmented-btn${exag === 1 ? ' active' : ''}`}
                onClick={() => setExag(1)}
              >
                1×
              </button>
              <button
                type="button"
                className={`segmented-btn${exag === 30 ? ' active' : ''}`}
                onClick={() => setExag(30)}
              >
                30×
              </button>
            </div>

            <label className="row-wrap" style={{ fontSize: 12, cursor: 'pointer', color: 'var(--fg)', gap: 5 }}>
              <input type="checkbox" checked={xray} onChange={(e) => setXray(e.target.checked)} />
              Корпус X-ray
            </label>

            <button type="button" className="btn btn-sm" onClick={handleResetView}>
              Сброс вида
            </button>

            <button type="button" className="btn btn-sm btn-primary" onClick={() => void toggleFullscreen()}>
              ✕ Выйти (Esc)
            </button>
          </div>
        </div>
      ) : null}

      <HoverTooltip pointerPos={pointerPos} />
      {isFullscreen ? <FullscreenInspector prediction={prediction} /> : null}

      <div className="cad-hint">
        ЛКМ — вращение · ПКМ — сдвиг · Колесо — зум · Наведите на элемент · Синий: −Δ · Красный: +Δ
      </div>
    </div>
  );
});
