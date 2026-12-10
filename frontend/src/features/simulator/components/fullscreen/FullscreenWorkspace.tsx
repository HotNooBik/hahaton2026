import {
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
  type Ref,
  type RefObject,
} from 'react';

import type { PredictResponse } from '@/api/types';
import { useSimulatorStore } from '@/store/simulatorStore';

import { useParamKeyboardControl } from '../../hooks/useParamKeyboardControl';
import {
  FullscreenAllParamsWindow,
  type AllParamsWindowState,
} from './FullscreenAllParamsWindow';
import { FullscreenChartsWindow, type ChartsWindowState } from './FullscreenChartsWindow';
import {
  FullscreenInspectorWindow,
  type InspectorWindowState,
} from './FullscreenInspectorWindow';
import './fullscreenWorkspace.css';

export interface FullscreenWorkspaceHandle {
  handleMeshClick: (paramName: string) => void;
}

interface FullscreenWorkspaceProps {
  ref?: Ref<FullscreenWorkspaceHandle>;
  viewportRef: RefObject<HTMLDivElement | null>;
  prediction: PredictResponse | null;
  comparePrediction: PredictResponse | null;
  isFetching?: boolean;
}

interface WorkspaceState {
  chartsWin: ChartsWindowState;
  paramsWin: AllParamsWindowState;
  inspectors: InspectorWindowState[];
  focusedInspectorId: string | null;
  focusedWindowId: string | null;
  nextZ: number;
  nextInspSeq: number;
}

interface LastMeshClick {
  paramName: string;
  timeMs: number;
  targetId: string;
  prevParamName: string;
  prevMinimized: boolean;
}

const DOUBLE_CLICK_MS = 500;

function computeDefaultRightLayout(w: number, h: number) {
  const bottomSafe = 76;
  const availH = Math.max(360, h - 64 - bottomSafe);
  const rightW = Math.max(420, Math.min(640, Math.floor(w * 0.44)));
  const rightX = Math.max(8, w - rightW - 8);
  const inspW = Math.min(rightW, 286);
  const inspH = 166;
  const chartsH = Math.max(250, Math.min(Math.floor(availH * 0.64), availH - inspH - 12));
  const inspX = Math.max(8, w - inspW - 8);
  const inspY = Math.max(64 + chartsH + 8, h - bottomSafe - inspH);

  const paramsW = Math.max(640, Math.min(1040, Math.floor(w * 0.66)));
  const paramsH = Math.max(440, Math.min(720, Math.floor(availH * 0.86)));
  const paramsX = Math.max(12, Math.floor((w - paramsW) / 2));
  const paramsY = Math.max(66, Math.floor(64 + (availH - paramsH) / 2));

  return { rightX, rightW, chartsH, inspX, inspY, inspW, inspH, paramsX, paramsY, paramsW, paramsH };
}

function createInitialWorkspaceState(): WorkspaceState {
  const store = useSimulatorStore.getState();
  const initialParam = store.selectedParam || store.activeParam || 'cavity_l1';

  const w = typeof window !== 'undefined' ? window.innerWidth : 1280;
  const h = typeof window !== 'undefined' ? window.innerHeight : 800;
  const layout = computeDefaultRightLayout(w, h);

  return {
    chartsWin: {
      id: 'charts',
      x: layout.rightX,
      y: 64,
      width: layout.rightW,
      height: layout.chartsH,
      zIndex: 15,
      minimized: false,
      maximized: false,
    },
    paramsWin: {
      id: 'all-params',
      x: layout.paramsX,
      y: layout.paramsY,
      width: layout.paramsW,
      height: layout.paramsH,
      zIndex: 14,
      minimized: true,
      maximized: false,
    },
    inspectors: [
      {
        id: 'insp-1',
        paramName: initialParam,
        x: layout.inspX,
        y: layout.inspY,
        width: layout.inspW,
        height: layout.inspH,
        zIndex: 16,
        minimized: false,
        maximized: false,
      },
    ],
    focusedInspectorId: 'insp-1',
    focusedWindowId: 'insp-1',
    nextZ: 17,
    nextInspSeq: 2,
  };
}

function clampRect(
  x: number,
  y: number,
  width: number,
  height: number,
  cW: number,
  cH: number,
): { x: number; y: number; width: number; height: number } {
  const safeW = Math.min(width, Math.max(260, cW - 16));
  const safeH = Math.min(height, Math.max(160, cH - 140));
  const maxX = Math.max(8, cW - safeW - 8);
  const maxY = Math.max(64, cH - 76 - safeH);
  return {
    x: Math.max(8, Math.min(maxX, x)),
    y: Math.max(64, Math.min(maxY, y)),
    width: safeW,
    height: safeH,
  };
}

function pickNextInspectorId(
  inspectors: InspectorWindowState[],
  excludeId: string,
): string | null {
  const candidates = inspectors.filter((w) => w.id !== excludeId && !w.closing);
  if (candidates.length === 0) return null;
  const open = candidates.filter((w) => !w.minimized);
  const pool = open.length > 0 ? open : candidates;
  const sorted = [...pool].sort((a, b) => b.zIndex - a.zIndex);
  return sorted[0]?.id ?? null;
}

export function FullscreenWorkspace({
  ref,
  viewportRef,
  prediction,
  comparePrediction,
  isFetching = false,
}: FullscreenWorkspaceProps) {
  const paramCount = useSimulatorStore((s) => s.paramMetas.length);
  const [workspace, setWorkspace] = useState<WorkspaceState>(createInitialWorkspaceState);

  const dockRef = useRef<HTMLDivElement | null>(null);
  const workspaceRef = useRef<WorkspaceState>(workspace);
  const lastClickRef = useRef<LastMeshClick | null>(null);
  const hasUserInteractedRef = useRef(false);
  const closeTimersRef = useRef<Set<number>>(new Set());

  useEffect(() => {
    workspaceRef.current = workspace;
  }, [workspace]);

  const activeInspectors = workspace.inspectors.filter((w) => !w.closing);
  const focusedInspector =
    activeInspectors.find((w) => w.id === workspace.focusedInspectorId) ??
    activeInspectors[0] ??
    null;

  const focusedParamRef = useRef<string | null>(focusedInspector?.paramName ?? null);
  useEffect(() => {
    focusedParamRef.current = focusedInspector?.paramName ?? null;
  }, [focusedInspector?.paramName]);

  useEffect(() => {
    const closeTimers = closeTimersRef.current;
    return () => {
      for (const t of closeTimers) {
        window.clearTimeout(t);
      }
      closeTimers.clear();
    };
  }, []);

  // Sync default right-corner layout on fullscreen enter/expand, or clamp after user interaction
  useEffect(() => {
    const syncToContainer = () => {
      const container = viewportRef.current;
      const cW = container && container.clientWidth > 0 ? container.clientWidth : window.innerWidth;
      const cH = container && container.clientHeight > 0 ? container.clientHeight : window.innerHeight;
      if (cW <= 0 || cH <= 0) return;

      if (!hasUserInteractedRef.current) {
        const layout = computeDefaultRightLayout(cW, cH);
        setWorkspace((prev) => ({
          ...prev,
          chartsWin: {
            ...prev.chartsWin,
            x: layout.rightX,
            y: 64,
            width: layout.rightW,
            height: layout.chartsH,
          },
          paramsWin: {
            ...prev.paramsWin,
            x: layout.paramsX,
            y: layout.paramsY,
            width: layout.paramsW,
            height: layout.paramsH,
          },
          inspectors: prev.inspectors.map((w, idx) =>
            idx === 0
              ? {
                  ...w,
                  x: layout.inspX,
                  y: layout.inspY,
                  width: layout.inspW,
                  height: layout.inspH,
                }
              : {
                  ...w,
                  ...clampRect(w.x, w.y, w.width, w.height, cW, cH),
                },
          ),
        }));
        return;
      }

      setWorkspace((prev) => ({
        ...prev,
        chartsWin: {
          ...prev.chartsWin,
          ...clampRect(
            prev.chartsWin.x,
            prev.chartsWin.y,
            prev.chartsWin.width,
            prev.chartsWin.height,
            cW,
            cH,
          ),
        },
        paramsWin: {
          ...prev.paramsWin,
          ...clampRect(
            prev.paramsWin.x,
            prev.paramsWin.y,
            prev.paramsWin.width,
            prev.paramsWin.height,
            cW,
            cH,
          ),
        },
        inspectors: prev.inspectors.map((w) => ({
          ...w,
          ...clampRect(w.x, w.y, w.width, w.height, cW, cH),
        })),
      }));
    };

    const rafId = window.requestAnimationFrame(syncToContainer);
    const ro =
      typeof ResizeObserver !== 'undefined' && viewportRef.current
        ? new ResizeObserver(() => syncToContainer())
        : null;
    if (ro && viewportRef.current) {
      ro.observe(viewportRef.current);
    }
    window.addEventListener('resize', syncToContainer);

    return () => {
      window.cancelAnimationFrame(rafId);
      ro?.disconnect();
      window.removeEventListener('resize', syncToContainer);
    };
  }, [viewportRef]);

  // Keyboard ↑↓←→ and direct digit typing for the focused inspector or all-params window
  useParamKeyboardControl({
    enabled: true,
    getTargetParam: () => {
      const ws = workspaceRef.current;
      if (ws.focusedWindowId === ws.paramsWin.id && !ws.paramsWin.minimized) {
        return useSimulatorStore.getState().selectedParam;
      }
      return focusedParamRef.current ?? useSimulatorStore.getState().selectedParam;
    },
    getPreferredInputKey: () => {
      const ws = workspaceRef.current;
      if (ws.focusedWindowId === ws.paramsWin.id && !ws.paramsWin.minimized) {
        const sel = useSimulatorStore.getState().selectedParam;
        return sel ? `fs-all:${sel}` : undefined;
      }
      return focusedInspector && !focusedInspector.minimized
        ? `fs:${focusedInspector.id}`
        : undefined;
    },
  });

  // Ctrl + Wheel fine-tuning for the focused inspector
  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;

    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey) return;
      e.preventDefault();
      e.stopPropagation();
      const store = useSimulatorStore.getState();
      const targetParam =
        focusedParamRef.current ?? store.selectedParam ?? store.activeParam;
      if (!targetParam) return;
      const deltaSteps = e.deltaY < 0 ? 1 : -1;
      store.stepParam(targetParam, deltaSteps);
    };

    el.addEventListener('wheel', onWheel, { capture: true, passive: false });
    return () => el.removeEventListener('wheel', onWheel, { capture: true });
  }, [viewportRef]);

  const applyImmediateSingleClick = (paramName: string) => {
    const container = viewportRef.current;
    const cW = container ? container.clientWidth : window.innerWidth;
    const cH = container ? container.clientHeight : window.innerHeight;
    const layout = computeDefaultRightLayout(cW, cH);

    setWorkspace((prev) => {
      const nextZ = prev.nextZ + 1;
      const active = prev.inspectors.filter((w) => !w.closing);
      const existing = active.find((w) => w.paramName === paramName);
      if (existing) {
        return {
          ...prev,
          inspectors: prev.inspectors.map((w) =>
            w.id === existing.id ? { ...w, minimized: false, zIndex: nextZ } : w,
          ),
          focusedInspectorId: existing.id,
          focusedWindowId: existing.id,
          nextZ,
        };
      }

      const target =
        active.find((w) => w.id === prev.focusedInspectorId) ?? active[0];

      if (!target) {
        const newId = `insp-${prev.nextInspSeq}`;
        const rect = clampRect(layout.inspX, layout.inspY, layout.inspW, layout.inspH, cW, cH);
        return {
          ...prev,
          inspectors: [
            ...prev.inspectors,
            {
              id: newId,
              paramName,
              ...rect,
              zIndex: nextZ,
              minimized: false,
              maximized: false,
            },
          ],
          focusedInspectorId: newId,
          focusedWindowId: newId,
          nextZ,
          nextInspSeq: prev.nextInspSeq + 1,
        };
      }

      return {
        ...prev,
        inspectors: prev.inspectors.map((w) =>
          w.id === target.id
            ? { ...w, paramName, minimized: false, zIndex: nextZ }
            : w,
        ),
        focusedInspectorId: target.id,
        focusedWindowId: target.id,
        nextZ,
      };
    });
  };

  const applyDoubleClickRollbackAndSpawn = (
    paramName: string,
    prevClick: LastMeshClick,
  ) => {
    const container = viewportRef.current;
    const cW = container ? container.clientWidth : window.innerWidth;
    const cH = container ? container.clientHeight : window.innerHeight;
    const layout = computeDefaultRightLayout(cW, cH);

    setWorkspace((prev) => {
      const nextZ = prev.nextZ + 1;
      const active = prev.inspectors.filter((w) => !w.closing);

      if (prevClick.prevParamName === paramName) {
        const same = active.find((w) => w.id === prevClick.targetId);
        if (same) {
          return {
            ...prev,
            inspectors: prev.inspectors.map((w) =>
              w.id === same.id ? { ...w, minimized: false, zIndex: nextZ } : w,
            ),
            focusedInspectorId: same.id,
            focusedWindowId: same.id,
            nextZ,
          };
        }
      }

      if (active.length === 1 && prevClick.prevMinimized) {
        const single = active[0];
        if (single) {
          return {
            ...prev,
            inspectors: prev.inspectors.map((w) =>
              w.id === single.id
                ? { ...w, paramName, minimized: false, zIndex: nextZ }
                : w,
            ),
            focusedInspectorId: single.id,
            focusedWindowId: single.id,
            nextZ,
          };
        }
      }

      const reverted = prev.inspectors.map((w) =>
        w.id === prevClick.targetId
          ? { ...w, paramName: prevClick.prevParamName }
          : w,
      );

      const existing = reverted.find(
        (w) => !w.closing && w.id !== prevClick.targetId && w.paramName === paramName,
      );
      if (existing) {
        return {
          ...prev,
          inspectors: reverted.map((w) =>
            w.id === existing.id ? { ...w, minimized: false, zIndex: nextZ } : w,
          ),
          focusedInspectorId: existing.id,
          focusedWindowId: existing.id,
          nextZ,
        };
      }

      const activeReverted = reverted.filter((w) => !w.closing);
      const anchor =
        reverted.find((w) => w.id === prevClick.targetId && !w.closing) ??
        activeReverted[activeReverted.length - 1];

      let rawX = layout.inspX;
      let rawY = layout.inspY;
      if (anchor) {
        const candX = anchor.x - 32;
        const candY = anchor.y - 32;
        if (candX >= 16 && candY >= 72) {
          rawX = candX;
          rawY = candY;
        } else {
          const idx = activeReverted.length % 5;
          rawX = Math.max(16, layout.inspX - idx * 28);
          rawY = Math.max(72, 76 + idx * 28);
        }
      }

      const rect = clampRect(rawX, rawY, layout.inspW, layout.inspH, cW, cH);
      const newId = `insp-${prev.nextInspSeq}`;

      return {
        ...prev,
        inspectors: [
          ...reverted,
          {
            id: newId,
            paramName,
            ...rect,
            zIndex: nextZ,
            minimized: false,
            maximized: false,
          },
        ],
        focusedInspectorId: newId,
        focusedWindowId: newId,
        nextZ,
        nextInspSeq: prev.nextInspSeq + 1,
      };
    });
  };

  useImperativeHandle(ref, () => ({
    handleMeshClick: (paramName: string) => {
      const now = performance.now();
      const prevClick = lastClickRef.current;

      if (
        prevClick &&
        prevClick.paramName === paramName &&
        now - prevClick.timeMs <= DOUBLE_CLICK_MS
      ) {
        lastClickRef.current = null;
        hasUserInteractedRef.current = true;
        useSimulatorStore.getState().selectParamForEdit(paramName);
        applyDoubleClickRollbackAndSpawn(paramName, prevClick);
        return;
      }

      // 0 ms optimistic single-click update
      useSimulatorStore.getState().selectParamForEdit(paramName);
      const snap = workspaceRef.current;
      const snapActive = snap.inspectors.filter((w) => !w.closing);
      const snapExisting = snapActive.find((w) => w.paramName === paramName);
      const snapTarget =
        snapActive.find((w) => w.id === snap.focusedInspectorId) ?? snapActive[0];

      if (!snapExisting && snapTarget) {
        lastClickRef.current = {
          paramName,
          timeMs: now,
          targetId: snapTarget.id,
          prevParamName: snapTarget.paramName,
          prevMinimized: snapTarget.minimized,
        };
      } else {
        lastClickRef.current = null;
      }

      applyImmediateSingleClick(paramName);
    },
  }));

  const focusCharts = () => {
    lastClickRef.current = null;
    setWorkspace((prev) => ({
      ...prev,
      chartsWin: { ...prev.chartsWin, zIndex: prev.nextZ + 1 },
      focusedWindowId: prev.chartsWin.id,
      nextZ: prev.nextZ + 1,
    }));
  };

  const restoreCharts = () => {
    lastClickRef.current = null;
    setWorkspace((prev) => ({
      ...prev,
      chartsWin: { ...prev.chartsWin, minimized: false, zIndex: prev.nextZ + 1 },
      focusedWindowId: prev.chartsWin.id,
      nextZ: prev.nextZ + 1,
    }));
  };

  const focusParamsWin = () => {
    lastClickRef.current = null;
    setWorkspace((prev) => ({
      ...prev,
      paramsWin: { ...prev.paramsWin, zIndex: prev.nextZ + 1 },
      focusedWindowId: prev.paramsWin.id,
      nextZ: prev.nextZ + 1,
    }));
  };

  const restoreParamsWin = () => {
    lastClickRef.current = null;
    setWorkspace((prev) => ({
      ...prev,
      paramsWin: { ...prev.paramsWin, minimized: false, zIndex: prev.nextZ + 1 },
      focusedWindowId: prev.paramsWin.id,
      nextZ: prev.nextZ + 1,
    }));
  };

  const focusInspector = (id: string) => {
    lastClickRef.current = null;
    setWorkspace((prev) => {
      const win = prev.inspectors.find((w) => w.id === id);
      if (!win || win.closing) return prev;
      return {
        ...prev,
        inspectors: prev.inspectors.map((w) =>
          w.id === id ? { ...w, zIndex: prev.nextZ + 1 } : w,
        ),
        focusedInspectorId: id,
        focusedWindowId: id,
        nextZ: prev.nextZ + 1,
      };
    });
  };

  const restoreInspector = (id: string) => {
    lastClickRef.current = null;
    const target = workspace.inspectors.find((w) => w.id === id);
    if (target) {
      useSimulatorStore.getState().requestParamSweep(target.paramName);
    }
    setWorkspace((prev) => ({
      ...prev,
      inspectors: prev.inspectors.map((w) =>
        w.id === id ? { ...w, minimized: false, zIndex: prev.nextZ + 1 } : w,
      ),
      focusedInspectorId: id,
      focusedWindowId: id,
      nextZ: prev.nextZ + 1,
    }));
  };

  const closeInspector = (id: string) => {
    lastClickRef.current = null;
    setWorkspace((prev) => {
      const remaining = prev.inspectors.filter((w) => w.id !== id && !w.closing);
      if (remaining.length === 0) return prev;
      const nextFocused =
        prev.focusedInspectorId === id
          ? pickNextInspectorId(prev.inspectors, id)
          : prev.focusedInspectorId;
      return {
        ...prev,
        inspectors: prev.inspectors.map((w) =>
          w.id === id ? { ...w, closing: true } : w,
        ),
        focusedInspectorId: nextFocused,
        focusedWindowId:
          prev.focusedWindowId === id ? nextFocused : prev.focusedWindowId,
      };
    });

    const t = window.setTimeout(() => {
      closeTimersRef.current.delete(t);
      setWorkspace((prev) => ({
        ...prev,
        inspectors: prev.inspectors.filter((w) => w.id !== id),
      }));
    }, 170);
    closeTimersRef.current.add(t);
  };

  const minimizeInspector = (id: string) => {
    lastClickRef.current = null;
    hasUserInteractedRef.current = true;
    const count = activeInspectors.length;
    if (count > 2) {
      closeInspector(id);
      return;
    }

    setWorkspace((prev) => {
      const nextFocused =
        prev.focusedInspectorId === id
          ? pickNextInspectorId(prev.inspectors, id) ?? id
          : prev.focusedInspectorId;
      return {
        ...prev,
        inspectors: prev.inspectors.map((w) =>
          w.id === id ? { ...w, minimized: true } : w,
        ),
        focusedInspectorId: nextFocused,
      };
    });
  };

  const minimizedInspectors = activeInspectors.filter((w) => w.minimized);
  const canCloseInspectors = activeInspectors.length >= 2;

  return (
    <>
      <div className="cad-fs-workspace">
        <FullscreenChartsWindow
          win={workspace.chartsWin}
          focused={workspace.focusedWindowId === workspace.chartsWin.id}
          containerRef={viewportRef}
          dockTargetRef={dockRef}
          prediction={prediction}
          comparePrediction={comparePrediction}
          isFetching={isFetching}
          onFocus={focusCharts}
          onMove={(x, y) => {
            lastClickRef.current = null;
            hasUserInteractedRef.current = true;
            setWorkspace((prev) => ({
              ...prev,
              chartsWin: { ...prev.chartsWin, x, y },
            }));
          }}
          onResizeRect={(rect) => {
            lastClickRef.current = null;
            hasUserInteractedRef.current = true;
            setWorkspace((prev) => ({
              ...prev,
              chartsWin: { ...prev.chartsWin, ...rect },
            }));
          }}
          onMinimize={() => {
            lastClickRef.current = null;
            hasUserInteractedRef.current = true;
            setWorkspace((prev) => ({
              ...prev,
              chartsWin: { ...prev.chartsWin, minimized: true },
            }));
          }}
          onToggleMaximize={() => {
            lastClickRef.current = null;
            hasUserInteractedRef.current = true;
            setWorkspace((prev) => ({
              ...prev,
              chartsWin: {
                ...prev.chartsWin,
                maximized: !prev.chartsWin.maximized,
                zIndex: prev.nextZ + 1,
              },
              focusedWindowId: prev.chartsWin.id,
              nextZ: prev.nextZ + 1,
            }));
          }}
        />

        <FullscreenAllParamsWindow
          win={workspace.paramsWin}
          focused={workspace.focusedWindowId === workspace.paramsWin.id}
          containerRef={viewportRef}
          dockTargetRef={dockRef}
          onFocus={focusParamsWin}
          onMove={(x, y) => {
            lastClickRef.current = null;
            hasUserInteractedRef.current = true;
            setWorkspace((prev) => ({
              ...prev,
              paramsWin: { ...prev.paramsWin, x, y },
            }));
          }}
          onResizeRect={(rect) => {
            lastClickRef.current = null;
            hasUserInteractedRef.current = true;
            setWorkspace((prev) => ({
              ...prev,
              paramsWin: { ...prev.paramsWin, ...rect },
            }));
          }}
          onMinimize={() => {
            lastClickRef.current = null;
            hasUserInteractedRef.current = true;
            setWorkspace((prev) => ({
              ...prev,
              paramsWin: { ...prev.paramsWin, minimized: true },
            }));
          }}
          onToggleMaximize={() => {
            lastClickRef.current = null;
            hasUserInteractedRef.current = true;
            setWorkspace((prev) => ({
              ...prev,
              paramsWin: {
                ...prev.paramsWin,
                maximized: !prev.paramsWin.maximized,
                zIndex: prev.nextZ + 1,
              },
              focusedWindowId: prev.paramsWin.id,
              nextZ: prev.nextZ + 1,
            }));
          }}
        />

        {workspace.inspectors.map((win) => (
          <FullscreenInspectorWindow
            key={win.id}
            win={win}
            focused={focusedInspector?.id === win.id}
            containerRef={viewportRef}
            dockTargetRef={dockRef}
            prediction={prediction}
            onFocus={() => focusInspector(win.id)}
            onMove={(x, y) => {
              lastClickRef.current = null;
              hasUserInteractedRef.current = true;
              setWorkspace((prev) => ({
                ...prev,
                inspectors: prev.inspectors.map((w) =>
                  w.id === win.id ? { ...w, x, y } : w,
                ),
              }));
            }}
            onMinimize={() => minimizeInspector(win.id)}
            onClose={canCloseInspectors ? () => closeInspector(win.id) : undefined}
          />
        ))}
      </div>

      <div className="cad-fs-bottom-bar">
        <div className="cad-fs-bottom-left">
          {isFetching ? (
            <div className="cad-fs-loading-toast toast-card toast-loading" role="status" aria-live="polite">
              <span className="spinner" aria-hidden="true" />
              <span className="toast-title">Расчёт S-параметров…</span>
            </div>
          ) : null}
          <div className="cad-fs-hint" aria-label="Подсказки управления в полноэкранном режиме">
            <div className="cad-fs-hint-row">
              <span className="cad-fs-hint-item">
                <kbd className="fs-kbd">ЛКМ</kbd> вращение
              </span>
              <span className="cad-fs-hint-sep">·</span>
              <span className="cad-fs-hint-item">
                <kbd className="fs-kbd">ПКМ</kbd> сдвиг
              </span>
              <span className="cad-fs-hint-sep">·</span>
              <span className="cad-fs-hint-item">
                <kbd className="fs-kbd">Колесо</kbd> зум
              </span>
              <span className="cad-fs-hint-sep">·</span>
              <span className="cad-fs-hint-item">
                <kbd className="fs-kbd">Клик</kbd> выбрать параметр
              </span>
              <span className="cad-fs-hint-sep">·</span>
              <span className="cad-fs-hint-item">
                <kbd className="fs-kbd">2× клик</kbd> новое окно инспектора
              </span>
            </div>
            <div className="cad-fs-hint-row">
              <span className="cad-fs-hint-item">
                <kbd className="fs-kbd">↑↓←→</kbd> / <kbd className="fs-kbd">Ctrl+Колесо</kbd> шаг
              </span>
              <span className="cad-fs-hint-sep">·</span>
              <span className="cad-fs-hint-item">
                <kbd className="fs-kbd">0–9</kbd> ввод числа
              </span>
              <span className="cad-fs-hint-sep">·</span>
              <span className="cad-fs-hint-item">
                <kbd className="fs-kbd">Shift+1..4</kbd> виды камеры
              </span>
              <span className="cad-fs-hint-sep">·</span>
              <span className="cad-fs-hint-item">
                <kbd className="fs-kbd">R</kbd> сброс вида
              </span>
              <span className="cad-fs-hint-sep">·</span>
              <span className="cad-fs-hint-item">
                <kbd className="fs-kbd">O</kbd> проекция
              </span>
            </div>
          </div>
        </div>

        <div ref={dockRef} className="cad-fs-dock">
          {workspace.paramsWin.minimized ? (
            <button
              type="button"
              className="cad-dock-tab"
              onClick={restoreParamsWin}
              title={`Развернуть большое окно со всеми (${paramCount}) параметрами фильтра`}
            >
              <span>📋</span>
              <span>Все параметры ({paramCount})</span>
            </button>
          ) : null}

          {workspace.chartsWin.minimized ? (
            <button
              type="button"
              className="cad-dock-tab"
              onClick={restoreCharts}
              title="Развернуть графики АЧХ / ФЧХ"
            >
              <span>📈</span>
              <span>Графики АЧХ / ФЧХ</span>
            </button>
          ) : null}

          {minimizedInspectors.map((win) => (
            <button
              key={win.id}
              type="button"
              className="cad-dock-tab"
              onClick={() => restoreInspector(win.id)}
              title={`Развернуть инспектор: ${win.paramName}`}
            >
              <span>🎛</span>
              <span className="mono">Инспектор: {win.paramName}</span>
            </button>
          ))}
        </div>
      </div>
    </>
  );
}
