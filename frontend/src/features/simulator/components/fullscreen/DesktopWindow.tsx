import {
  useEffect,
  useRef,
  useState,
  type PointerEvent,
  type ReactNode,
  type RefObject,
} from 'react';

export interface DesktopWindowProps {
  id: string;
  title: string;
  icon?: string;
  x: number;
  y: number;
  width: number;
  height: number;
  minWidth?: number;
  minHeight?: number;
  zIndex: number;
  minimized: boolean;
  maximized?: boolean;
  closing?: boolean;
  resizable?: boolean;
  autoHeight?: boolean;
  focused?: boolean;
  containerRef: RefObject<HTMLDivElement | null>;
  dockTargetRef?: RefObject<HTMLElement | null>;
  onFocus: () => void;
  onMove: (x: number, y: number) => void;
  onResize?: (width: number, height: number) => void;
  onResizeRect?: (rect: { x: number; y: number; width: number; height: number }) => void;
  onMinimize: () => void;
  onToggleMaximize?: () => void;
  onClose?: () => void;
  className?: string;
  children: ReactNode;
}

interface DragState {
  pointerId: number;
  startClientX: number;
  startClientY: number;
  startX: number;
  startY: number;
}

type ResizeDir = 'n' | 's' | 'e' | 'w' | 'ne' | 'nw' | 'se' | 'sw';

const RESIZE_DIRS: readonly ResizeDir[] = ['n', 's', 'e', 'w', 'ne', 'nw', 'se', 'sw'];

interface ResizeState {
  dir: ResizeDir;
  pointerId: number;
  startClientX: number;
  startClientY: number;
  startX: number;
  startY: number;
  startW: number;
  startH: number;
}

type AnimatingState = 'idle' | 'minimizing' | 'restoring';

const SAFE_MIN_X = 8;
const SAFE_MIN_Y = 64;
const SAFE_BOTTOM_MARGIN = 76;

export function DesktopWindow({
  id,
  title,
  icon,
  x,
  y,
  width,
  height,
  minWidth = 280,
  minHeight = 180,
  zIndex,
  minimized,
  maximized = false,
  closing = false,
  resizable = false,
  autoHeight = false,
  focused = false,
  containerRef,
  dockTargetRef,
  onFocus,
  onMove,
  onResize,
  onResizeRect,
  onMinimize,
  onToggleMaximize,
  onClose,
  className,
  children,
}: DesktopWindowProps) {
  const winRef = useRef<HTMLElement | null>(null);
  const dragRef = useRef<DragState | null>(null);
  const resizeRef = useRef<ResizeState | null>(null);
  const prevMinimizedRef = useRef(minimized);

  const [isInteracting, setIsInteracting] = useState(false);
  const [animatingState, setAnimatingState] = useState<AnimatingState>('idle');
  const [isDockedHidden, setIsDockedHidden] = useState(minimized);
  const [minimizeDelta, setMinimizeDelta] = useState<{ dx: number; dy: number }>({
    dx: 0,
    dy: 240,
  });

  const latestGeomRef = useRef({ x, y, width, height, maximized });
  useEffect(() => {
    latestGeomRef.current = { x, y, width, height, maximized };
  });

  useEffect(() => {
    if (prevMinimizedRef.current === minimized) return;
    prevMinimizedRef.current = minimized;

    const computeDockDelta = () => {
      const container = containerRef.current;
      const g = latestGeomRef.current;
      if (!container) return { dx: 0, dy: 240 };

      const cRect = container.getBoundingClientRect();
      let targetCenterX = cRect.width - 140;
      let targetCenterY = cRect.height - 24;

      if (dockTargetRef?.current) {
        const dRect = dockTargetRef.current.getBoundingClientRect();
        if (dRect.width > 0 || dRect.height > 0) {
          targetCenterX = dRect.left - cRect.left + dRect.width / 2;
          targetCenterY = dRect.top - cRect.top + dRect.height / 2;
        }
      }

      const measuredH =
        winRef.current && winRef.current.offsetHeight > 0
          ? winRef.current.offsetHeight
          : g.height;
      const winCenterX = g.maximized ? cRect.width / 2 : g.x + g.width / 2;
      const winCenterY = g.maximized ? (68 + cRect.height - 58) / 2 : g.y + measuredH / 2;

      return {
        dx: Math.round(targetCenterX - winCenterX),
        dy: Math.round(targetCenterY - winCenterY),
      };
    };

    let raf1 = 0;
    let raf2 = 0;
    let timer = 0;

    if (minimized) {
      raf1 = window.requestAnimationFrame(() => {
        setMinimizeDelta(computeDockDelta());
        setAnimatingState('minimizing');
      });
      timer = window.setTimeout(() => {
        setIsDockedHidden(true);
        setAnimatingState('idle');
      }, 210);
    } else {
      raf1 = window.requestAnimationFrame(() => {
        setMinimizeDelta(computeDockDelta());
        setAnimatingState('restoring');
        raf2 = window.requestAnimationFrame(() => {
          setIsDockedHidden(false);
        });
      });
      timer = window.setTimeout(() => {
        setAnimatingState('idle');
      }, 230);
    }

    return () => {
      if (raf1) window.cancelAnimationFrame(raf1);
      if (raf2) window.cancelAnimationFrame(raf2);
      if (timer) window.clearTimeout(timer);
    };
  }, [minimized, containerRef, dockTargetRef]);

  const handleTitlePointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    onFocus();
    if (maximized) return;
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      pointerId: e.pointerId,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startX: x,
      startY: y,
    };
    setIsInteracting(true);
  };

  const handleTitlePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;

    const dx = e.clientX - drag.startClientX;
    const dy = e.clientY - drag.startClientY;

    const container = containerRef.current;
    const cWidth = container ? container.clientWidth : window.innerWidth;
    const cHeight = container ? container.clientHeight : window.innerHeight;

    const actualHeight =
      autoHeight && winRef.current && winRef.current.offsetHeight > 0
        ? winRef.current.offsetHeight
        : height;
    const maxX = Math.max(SAFE_MIN_X, cWidth - width - SAFE_MIN_X);
    const maxY = Math.max(SAFE_MIN_Y, cHeight - SAFE_BOTTOM_MARGIN - actualHeight);

    const nextX = Math.max(SAFE_MIN_X, Math.min(maxX, drag.startX + dx));
    const nextY = Math.max(SAFE_MIN_Y, Math.min(maxY, drag.startY + dy));

    onMove(Math.round(nextX), Math.round(nextY));
  };

  const handleTitlePointerEnd = (e: PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    dragRef.current = null;
    setIsInteracting(false);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const handleResizePointerDown = (dir: ResizeDir, e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || maximized || !resizable) return;
    e.stopPropagation();
    onFocus();
    e.currentTarget.setPointerCapture(e.pointerId);
    resizeRef.current = {
      dir,
      pointerId: e.pointerId,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startX: x,
      startY: y,
      startW: width,
      startH: height,
    };
    setIsInteracting(true);
  };

  const handleResizePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    const res = resizeRef.current;
    if (!res || res.pointerId !== e.pointerId) return;

    const dx = e.clientX - res.startClientX;
    const dy = e.clientY - res.startClientY;

    const container = containerRef.current;
    const cWidth = container ? container.clientWidth : window.innerWidth;
    const cHeight = container ? container.clientHeight : window.innerHeight;

    const maxRight = cWidth - SAFE_MIN_X;
    const maxBottom = cHeight - SAFE_BOTTOM_MARGIN;

    let nextX = res.startX;
    let nextY = res.startY;
    let nextW = res.startW;
    let nextH = res.startH;

    if (res.dir.includes('e')) {
      const maxW = Math.max(minWidth, maxRight - res.startX);
      nextW = Math.max(minWidth, Math.min(maxW, res.startW + dx));
    }
    if (res.dir.includes('s')) {
      const maxH = Math.max(minHeight, maxBottom - res.startY);
      nextH = Math.max(minHeight, Math.min(maxH, res.startH + dy));
    }
    if (res.dir.includes('w')) {
      const fixedRight = res.startX + res.startW;
      const candX = res.startX + dx;
      const clampedX = Math.max(SAFE_MIN_X, Math.min(fixedRight - minWidth, candX));
      nextX = clampedX;
      nextW = fixedRight - clampedX;
    }
    if (res.dir.includes('n')) {
      const fixedBottom = res.startY + res.startH;
      const candY = res.startY + dy;
      const clampedY = Math.max(SAFE_MIN_Y, Math.min(fixedBottom - minHeight, candY));
      nextY = clampedY;
      nextH = fixedBottom - clampedY;
    }

    const rX = Math.round(nextX);
    const rY = Math.round(nextY);
    const rW = Math.round(nextW);
    const rH = Math.round(nextH);

    if (onResizeRect) {
      onResizeRect({ x: rX, y: rY, width: rW, height: rH });
    } else {
      if (rX !== x || rY !== y) onMove(rX, rY);
      onResize?.(rW, rH);
    }
  };

  const handleResizePointerEnd = (e: PointerEvent<HTMLDivElement>) => {
    const res = resizeRef.current;
    if (!res || res.pointerId !== e.pointerId) return;
    resizeRef.current = null;
    setIsInteracting(false);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const isMinimizedTransform =
    animatingState === 'minimizing' || isDockedHidden;

  const transformStyle = isMinimizedTransform
    ? `translate3d(${minimizeDelta.dx}px, ${minimizeDelta.dy}px, 0) scale(0.18)`
    : 'translate3d(0, 0, 0) scale(1)';

  const dockClass = isDockedHidden
    ? animatingState === 'restoring'
      ? ' is-restore-prep'
      : ' is-docked'
    : '';

  const winClassName = [
    'desktop-win',
    focused ? 'is-focused' : '',
    maximized ? 'is-maximized' : '',
    isInteracting ? 'is-interacting' : '',
    animatingState === 'minimizing' ? 'is-minimizing' : '',
    closing ? 'is-closing' : '',
    dockClass.trim(),
    className ?? '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <section
      ref={winRef}
      data-window-id={id}
      className={winClassName}
      style={{
        left: x,
        top: y,
        width,
        height: autoHeight && !maximized ? undefined : height,
        zIndex,
        transform: isMinimizedTransform || animatingState === 'restoring' ? transformStyle : undefined,
      }}
      onPointerDown={() => onFocus()}
    >
      <div
        className="desktop-win-titlebar"
        onPointerDown={handleTitlePointerDown}
        onPointerMove={handleTitlePointerMove}
        onPointerUp={handleTitlePointerEnd}
        onPointerCancel={handleTitlePointerEnd}
        onDoubleClick={
          onToggleMaximize
            ? (e) => {
                e.stopPropagation();
                onToggleMaximize();
              }
            : undefined
        }
      >
        <div className="desktop-win-title-left">
          {icon ? <span className="desktop-win-icon">{icon}</span> : null}
          <span className="desktop-win-title">{title}</span>
        </div>

        <div
          className="desktop-win-controls"
          onPointerDown={(e) => e.stopPropagation()}
          onDoubleClick={(e) => e.stopPropagation()}
        >
          <button
            type="button"
            className="desktop-win-btn"
            title="Свернуть"
            aria-label="Свернуть"
            onClick={(e) => {
              e.stopPropagation();
              onMinimize();
            }}
          >
            —
          </button>
          {onToggleMaximize ? (
            <button
              type="button"
              className="desktop-win-btn"
              title={maximized ? 'Восстановить' : 'Развернуть'}
              aria-label={maximized ? 'Восстановить' : 'Развернуть'}
              onClick={(e) => {
                e.stopPropagation();
                onToggleMaximize();
              }}
            >
              {maximized ? '❐' : '□'}
            </button>
          ) : null}
          {onClose ? (
            <button
              type="button"
              className="desktop-win-btn is-close"
              title="Закрыть"
              aria-label="Закрыть"
              onClick={(e) => {
                e.stopPropagation();
                onClose();
              }}
            >
              ✕
            </button>
          ) : null}
        </div>
      </div>

      <div className="desktop-win-body">{children}</div>

      {resizable && !maximized
        ? RESIZE_DIRS.map((dir) => (
            <div
              key={dir}
              className={`desktop-resize-handle is-${dir}${dir.length === 2 ? ' is-corner' : ''}`}
              title="Изменить размер"
              onPointerDown={(e) => handleResizePointerDown(dir, e)}
              onPointerMove={handleResizePointerMove}
              onPointerUp={handleResizePointerEnd}
              onPointerCancel={handleResizePointerEnd}
            />
          ))
        : null}
    </section>
  );
}
