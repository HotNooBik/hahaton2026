import { useEffect, useRef } from 'react';
import uPlot from 'uplot';
import 'uplot/dist/uPlot.min.css';

interface UPlotChartProps {
  /** Ключ структуры графика (набор серий/осей): пересоздаёт uPlot только при его смене. */
  structureKey: string;
  /** Фабрика опций uPlot для заданной ширины и высоты. */
  buildOptions: (width: number, height: number) => uPlot.Options;
  /** Выровненные данные `[x, ...ys]`. */
  data: uPlot.AlignedData;
  /** Высота области построения (без легенды). */
  height: number;
  /** Диапазон по оси X (ГГц и т.п.). При изменении вызывает `u.setScale('x', ...)`. */
  xRange?: [number, number] | null;
  /** Сбрасывать ли масштабы при обновлении data (для живого симулятора должно быть `false`). */
  resetScalesOnDataChange?: boolean;
  /** Дополнительная отрисовка поверх канваса (маркеры TZ, линия f0). */
  onDrawOverlay?: (u: uPlot) => void;
  /** Значение, при изменении которого вызывается `u.redraw(false)` для обновления оверлея без пересоздания графика. */
  overlayVersion?: unknown;
  /** Колбэк пользовательского drag-зума по оси X. */
  onUserZoom?: (min: number, max: number) => void;
  /** Колбэк двойного клика по графику (сброс зума). */
  onResetZoom?: () => void;
}

export function UPlotChart({
  structureKey,
  buildOptions,
  data,
  height,
  xRange = null,
  resetScalesOnDataChange = false,
  onDrawOverlay,
  overlayVersion,
  onUserZoom,
  onResetZoom,
}: UPlotChartProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const plotRef = useRef<uPlot | null>(null);

  const buildOptionsRef = useRef(buildOptions);
  const dataRef = useRef(data);
  const xRangeRef = useRef(xRange);
  const drawOverlayRef = useRef(onDrawOverlay);
  const onUserZoomRef = useRef(onUserZoom);
  const onResetZoomRef = useRef(onResetZoom);

  useEffect(() => {
    buildOptionsRef.current = buildOptions;
    dataRef.current = data;
    xRangeRef.current = xRange;
    drawOverlayRef.current = onDrawOverlay;
    onUserZoomRef.current = onUserZoom;
    onResetZoomRef.current = onResetZoom;
  });

  // Создаём/пересоздаём экземпляр uPlot только при смене structureKey или height
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const initialWidth = Math.max(host.clientWidth || 0, 320);
    const rawOpts = buildOptionsRef.current(initialWidth, height);

    const existingDraw = rawOpts.hooks?.draw ?? [];
    const existingSetSelect = rawOpts.hooks?.setSelect ?? [];

    const mergedOpts: uPlot.Options = {
      ...rawOpts,
      width: initialWidth,
      height,
      cursor: {
        ...rawOpts.cursor,
        drag: onUserZoomRef.current
          ? { x: true, y: false, setScale: false, dist: 6, ...(rawOpts.cursor?.drag ?? {}) }
          : rawOpts.cursor?.drag,
      },
      hooks: {
        ...rawOpts.hooks,
        draw: [
          ...existingDraw,
          (u: uPlot) => {
            drawOverlayRef.current?.(u);
          },
        ],
        setSelect: [
          ...existingSetSelect,
          (u: uPlot) => {
            if (!onUserZoomRef.current) return;
            const { left, width } = u.select;
            if (width <= 4) return;
            const minVal = u.posToVal(left, 'x');
            const maxVal = u.posToVal(left + width, 'x');
            u.setSelect({ left: 0, top: 0, width: 0, height: 0 }, false);
            if (Number.isFinite(minVal) && Number.isFinite(maxVal) && maxVal > minVal) {
              onUserZoomRef.current(minVal, maxVal);
            }
          },
        ],
      },
    };

    const u = new uPlot(mergedOpts, dataRef.current, host);
    plotRef.current = u;

    const initialXRange = xRangeRef.current;
    if (initialXRange) {
      u.setScale('x', { min: initialXRange[0], max: initialXRange[1] });
    }

    const handleDblClick = () => {
      onResetZoomRef.current?.();
    };
    u.over.addEventListener('dblclick', handleDblClick);

    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const nextWidth = Math.floor(entry.contentRect.width);
      if (nextWidth > 0 && plotRef.current) {
        plotRef.current.setSize({ width: nextWidth, height });
      }
    });
    ro.observe(host);

    return () => {
      ro.disconnect();
      u.over.removeEventListener('dblclick', handleDblClick);
      u.destroy();
      plotRef.current = null;
    };
  }, [structureKey, height]);

  // Живое обновление данных без потери текущего масштаба
  useEffect(() => {
    const u = plotRef.current;
    if (!u) return;
    if (resetScalesOnDataChange) {
      u.setData(data, true);
      if (xRangeRef.current) {
        u.setScale('x', { min: xRangeRef.current[0], max: xRangeRef.current[1] });
      }
      return;
    }
    u.setData(data, false);
    const xScale = u.scales.x;
    if (xScale?.min != null && xScale?.max != null) {
      u.redraw(true, false);
    } else if (xRangeRef.current) {
      u.setScale('x', { min: xRangeRef.current[0], max: xRangeRef.current[1] });
    } else {
      u.setData(data, true);
    }
  }, [data, resetScalesOnDataChange]);

  // Синхронизация программного диапазона X (Full / Passband / TZ click / drag-zoom)
  const xMin = xRange ? xRange[0] : null;
  const xMax = xRange ? xRange[1] : null;
  useEffect(() => {
    const u = plotRef.current;
    if (!u || xMin === null || xMax === null) return;
    u.setScale('x', { min: xMin, max: xMax });
  }, [xMin, xMax]);

  // Перерисовка оверлея (например, при наведении на ноль передачи в списке)
  const prevOverlayVersionRef = useRef(overlayVersion);
  useEffect(() => {
    if (Object.is(prevOverlayVersionRef.current, overlayVersion)) return;
    prevOverlayVersionRef.current = overlayVersion;
    const u = plotRef.current;
    if (!u) return;
    u.redraw(false);
  }, [overlayVersion]);

  return <div ref={hostRef} className="plot-host" />;
}
