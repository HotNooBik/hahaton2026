import {
  Suspense,
  lazy,
  memo,
  useCallback,
  useEffect,
  useRef,
  useState,
  type PointerEvent,
} from 'react';

import type { PredictResponse } from '@/api/types';
import { ErrorBoundary } from '@/components/layout/ErrorBoundary';
import { deltaCssClass, deltaCssColor, formatDeltaUm } from '@/domain/formatting';
import { useSimulatorStore } from '@/store/simulatorStore';

import type { CameraPreset } from './Filter3DScene';
import {
  FullscreenWorkspace,
  type FullscreenWorkspaceHandle,
} from './fullscreen/FullscreenWorkspace';

const Filter3DScene = lazy(() => import('./Filter3DScene'));

interface Filter3DViewportProps {
  compact?: boolean;
  prediction?: PredictResponse | null;
  comparePrediction?: PredictResponse | null;
  isFetching?: boolean;
}

const PRESET_OPTIONS: { id: CameraPreset; label: string; hotkey: string; code: string }[] = [
  { id: 'iso', label: 'Изометрия', hotkey: '⇧1', code: 'Digit1' },
  { id: 'top', label: 'Сверху', hotkey: '⇧2', code: 'Digit2' },
  { id: 'side', label: 'Сбоку', hotkey: '⇧3', code: 'Digit3' },
  { id: 'front', label: 'С торца', hotkey: '⇧4', code: 'Digit4' },
];

function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
  return target.isContentEditable;
}

const HoverTooltip = memo(function HoverTooltip({
  pointerPos,
}: {
  pointerPos: { x: number; y: number };
}) {
  const hoveredElement = useSimulatorStore((s) => s.hoveredElement);
  const paramName = hoveredElement?.paramName ?? '';
  const hoveredMeta = useSimulatorStore((s) =>
    hoveredElement ? s.paramMetas.find((m) => m.name === hoveredElement.paramName) : undefined,
  );
  const hoveredVal = useSimulatorStore((s) => (paramName ? (s.params[paramName] ?? 0) : 0));
  const hoveredBase = useSimulatorStore((s) => (paramName ? (s.base[paramName] ?? 0) : 0));

  if (!hoveredElement) return null;

  const hoveredDelta = hoveredVal - hoveredBase;
  const span = hoveredMeta ? hoveredMeta.max_mm - hoveredMeta.min_mm : 0;
  const hoveredPct =
    hoveredMeta && span > 0
      ? Math.max(0, Math.min(100, ((hoveredVal - hoveredMeta.min_mm) / span) * 100))
      : 50;
  const isOutOfBounds = Math.abs(hoveredDelta) > 0.050001;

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
          {isOutOfBounds ? (
            <span className="fs-oob-pill" style={{ marginLeft: 5 }}>
              вне ±50
            </span>
          ) : null}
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

export const Filter3DViewport = memo(function Filter3DViewport({
  compact = false,
  prediction = null,
  comparePrediction = null,
  isFetching = false,
}: Filter3DViewportProps) {
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const workspaceRef = useRef<FullscreenWorkspaceHandle | null>(null);
  const nonFsLastClickRef = useRef<{ paramName: string; timeMs: number } | null>(null);

  const [preset, setPreset] = useState<CameraPreset>('iso');
  const [resetNonce, setResetNonce] = useState(0);
  const [hoveringInteractive, setHoveringInteractive] = useState(false);
  const [pointerPos, setPointerPos] = useState<{ x: number; y: number }>({ x: 16, y: 16 });
  const [isNativeFs, setIsNativeFs] = useState(false);
  const [isFallbackFs, setIsFallbackFs] = useState(false);

  const exag = useSimulatorStore((s) => s.exag);
  const projectionMode = useSimulatorStore((s) => s.projectionMode);
  const setExag = useSimulatorStore((s) => s.setExag);
  const setProjectionMode = useSimulatorStore((s) => s.setProjectionMode);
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

  // Горячие клавиши видов камеры в полноэкранном режиме: Shift+1..4, R (сброс), O (проекция)
  useEffect(() => {
    if (!isFullscreen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (isEditableTarget(e.target) || isEditableTarget(document.activeElement)) return;

      if (e.shiftKey) {
        const matched = PRESET_OPTIONS.find((opt) => opt.code === e.code);
        if (matched) {
          e.preventDefault();
          setPreset(matched.id);
          setResetNonce((n) => n + 1);
        }
        return;
      }

      if (e.code === 'KeyR') {
        e.preventDefault();
        setPreset('iso');
        setResetNonce((n) => n + 1);
        return;
      }

      if (e.code === 'KeyO') {
        e.preventDefault();
        const store = useSimulatorStore.getState();
        store.setProjectionMode(
          store.projectionMode === 'perspective' ? 'orthographic' : 'perspective',
        );
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isFullscreen]);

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
    const tooltipW = 276;
    const tooltipH = 205;
    const rawX = e.clientX - rect.left + 16;
    const rawY = e.clientY - rect.top + 16;
    const maxX = Math.max(10, rect.width - tooltipW - 10);
    const maxY = Math.max(10, rect.height - tooltipH - 10);
    const preferredY = rawY > maxY ? e.clientY - rect.top - tooltipH - 12 : rawY;
    setPointerPos({
      x: Math.max(10, Math.min(maxX, rawX)),
      y: Math.max(10, Math.min(maxY, preferredY)),
    });
  };

  const handleResetView = () => {
    setPreset('iso');
    setResetNonce((n) => n + 1);
  };

  const handleElementClick = useCallback(
    (paramName: string) => {
      if (isFullscreen) {
        workspaceRef.current?.handleMeshClick(paramName);
        return;
      }
      const now = performance.now();
      const prev = nonFsLastClickRef.current;
      if (prev && prev.paramName === paramName && now - prev.timeMs <= 500) {
        nonFsLastClickRef.current = null;
        useSimulatorStore.getState().selectParamForEdit(paramName, { scrollToRow: true });
      } else {
        nonFsLastClickRef.current = { paramName, timeMs: now };
        useSimulatorStore.getState().selectParamForEdit(paramName, { scrollToRow: false });
      }
    },
    [isFullscreen],
  );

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
            isFullscreen={isFullscreen}
            onHoveringChange={setHoveringInteractive}
            onElementClick={handleElementClick}
          />
        </Suspense>
      </ErrorBoundary>

      {!isFullscreen ? (
        <div className="cad-compact-overlay-top">
          <div className="row-wrap cad-compact-views" style={{ gap: 6 }}>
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
          </div>

          <button
            type="button"
            className="btn btn-primary cad-fs-enter-btn"
            onClick={() => void toggleFullscreen()}
            title="Открыть 3D-модель во весь экран"
          >
            ⛶ Во весь экран
          </button>
        </div>
      ) : null}

      {isFullscreen ? (
        <div className="cad-fs-hud">
          <div className="row-wrap" style={{ gap: 8 }}>
            <div
              className="segmented"
              role="group"
              aria-label="Проекция камеры"
              title="Переключить проекцию (O)"
            >
              <button
                type="button"
                className={`segmented-btn${projectionMode === 'perspective' ? ' active' : ''}`}
                onClick={() => setProjectionMode('perspective')}
              >
                Перспектива
              </button>
              <button
                type="button"
                className={`segmented-btn${projectionMode === 'orthographic' ? ' active' : ''}`}
                onClick={() => setProjectionMode('orthographic')}
              >
                Ортогональная
              </button>
            </div>

            <div className="row-wrap" style={{ gap: 6 }}>
              {PRESET_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  className={`pill hud-preset-btn${preset === opt.id ? ' active' : ''}`}
                  title={`${opt.label} (${opt.hotkey.replace('⇧', 'Shift+')})`}
                  onClick={() => {
                    setPreset(opt.id);
                    setResetNonce((n) => n + 1);
                  }}
                >
                  <span>{opt.label}</span>
                  <kbd className="hud-kbd">{opt.hotkey}</kbd>
                </button>
              ))}
            </div>
          </div>

          <div className="row-wrap" style={{ gap: 8 }}>
            <div className="segmented" role="group" aria-label="Масштаб деформации">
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

            <button
              type="button"
              className="btn btn-sm hud-action-btn"
              title="Сбросить вид (R)"
              onClick={handleResetView}
            >
              <span>Сброс вида</span>
              <kbd className="hud-kbd">R</kbd>
            </button>

            <button type="button" className="btn btn-sm btn-primary" onClick={() => void toggleFullscreen()}>
              ✕ Выйти (Esc)
            </button>
          </div>
        </div>
      ) : null}

      <HoverTooltip pointerPos={pointerPos} />

      {isFullscreen ? (
        <FullscreenWorkspace
          ref={workspaceRef}
          viewportRef={viewportRef}
          prediction={prediction}
          comparePrediction={comparePrediction}
          isFetching={isFetching}
        />
      ) : (
        <div className="cad-hint">
          ЛКМ — вращение · ПКМ — сдвиг · Колесо — зум · Наведите на элемент · Синий: −Δ · Красный: +Δ
        </div>
      )}
    </div>
  );
});
