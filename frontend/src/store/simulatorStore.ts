import { create } from 'zustand';

import type { AppConfig, ModelEntry, ParameterMeta, ParamName, ParamValues } from '@/api/types';
import type { HoveredElementInfo } from '@/domain/filterGeometry';
import type { HighlightedTz, SParamKey, VisibleSParams, ZoomMode } from '@/domain/sparamMetrics';

export type LayoutMode = 'overview' | 'live';
export type GeometryTab = '3d' | '2d' | 'both';

const LAYOUT_STORAGE_KEY = 'sim_layout_mode';
const SPLIT_STORAGE_KEY = 'sim_split_ratio';

function readStoredLayoutMode(): LayoutMode {
  try {
    const v = window.localStorage.getItem(LAYOUT_STORAGE_KEY);
    if (v === 'overview' || v === 'live') return v;
  } catch {
    // ignore storage errors
  }
  return 'overview';
}

function readStoredSplitRatio(): number {
  try {
    const raw = window.localStorage.getItem(SPLIT_STORAGE_KEY);
    if (raw !== null) {
      const n = parseFloat(raw);
      if (Number.isFinite(n)) return Math.max(0.28, Math.min(0.62, n));
    }
  } catch {
    // ignore storage errors
  }
  return 0.42;
}

export interface SimulatorState {
  initialized: boolean;
  fGhz: number[];
  params: ParamValues;
  base: ParamValues;
  paramMetas: ParameterMeta[];
  paramOrder: string[];
  activeParam: ParamName;
  sweepParam: ParamName | null;
  sweepSeq: number;
  hoveredElement: HoveredElementInfo | null;
  layoutMode: LayoutMode;
  splitRatio: number;
  geometryTab: GeometryTab;
  exag: 1 | 30;
  xray: boolean;
  selectedModelId: string | null;
  compareModelId: string;
  modelVersions: Record<string, string>;
  autoPredict: boolean;
  visibleS: VisibleSParams;
  showTz: boolean;
  zoomMode: ZoomMode;
  customXRange: [number, number] | null;
  highlightedTz: HighlightedTz;

  initFromConfig: (config: AppConfig, searchParams: URLSearchParams) => void;
  setParam: (name: ParamName, value: number) => void;
  resetToBase: () => void;
  randomizeParams: () => void;
  setActiveParam: (name: ParamName) => void;
  requestParamSweep: (name: ParamName) => void;
  setHoveredElement: (el: HoveredElementInfo | null) => void;
  setLayoutMode: (mode: LayoutMode) => void;
  setSplitRatio: (ratio: number) => void;
  setGeometryTab: (tab: GeometryTab) => void;
  setExag: (exag: 1 | 30) => void;
  setXray: (xray: boolean) => void;
  setSelectedModelId: (id: string | null) => void;
  setCompareModelId: (id: string) => void;
  setModelVersions: (models: ModelEntry[]) => void;
  setAutoPredict: (auto: boolean) => void;
  toggleSParam: (key: SParamKey) => void;
  toggleShowTz: () => void;
  showAllSParams: () => void;
  setZoomMode: (mode: ZoomMode) => void;
  setCustomXRange: (range: [number, number] | null) => void;
  setHighlightedTz: (tz: HighlightedTz) => void;
}

export const useSimulatorStore = create<SimulatorState>((set, get) => ({
  initialized: false,
  fGhz: [],
  params: {},
  base: {},
  paramMetas: [],
  paramOrder: [],
  activeParam: 'cavity_l1',
  sweepParam: null,
  sweepSeq: 0,
  hoveredElement: null,
  layoutMode: readStoredLayoutMode(),
  splitRatio: readStoredSplitRatio(),
  geometryTab: '3d',
  exag: 30,
  xray: true,
  selectedModelId: null,
  compareModelId: '',
  modelVersions: {},
  autoPredict: true,
  visibleS: { s21: true, s11: true, s22: true },
  showTz: true,
  zoomMode: 'full',
  customXRange: null,
  highlightedTz: null,

  initFromConfig: (config, searchParams) => {
    const base: ParamValues = {};
    const params: ParamValues = {};

    for (const meta of config.parameters) {
      base[meta.name] = meta.base_mm;
      const raw = searchParams.get(meta.name);
      const qv = raw !== null ? parseFloat(raw) : NaN;
      if (Number.isFinite(qv)) {
        params[meta.name] = Math.max(meta.min_mm, Math.min(meta.max_mm, qv));
      } else {
        params[meta.name] = meta.base_mm;
      }
    }

    const reqModel = searchParams.get('model_id');
    const validIds = new Set(config.models.map((m) => m.model_id));
    const currentSel = get().selectedModelId;
    let nextModelId: string | null = config.default_model_id || config.models[0]?.model_id || null;
    if (reqModel && validIds.has(reqModel)) {
      nextModelId = reqModel;
    } else if (currentSel && validIds.has(currentSel)) {
      nextModelId = currentSel;
    }

    const versions: Record<string, string> = {};
    for (const m of config.models) {
      versions[m.model_id] = m.version ?? '';
    }

    set({
      initialized: true,
      fGhz: config.f_ghz,
      base,
      params,
      paramMetas: config.parameters,
      paramOrder: config.parameter_names,
      selectedModelId: nextModelId,
      modelVersions: versions,
      activeParam: config.parameters[0]?.name ?? 'cavity_l1',
      sweepParam: null,
    });
  },

  setParam: (name, value) => {
    const meta = get().paramMetas.find((m) => m.name === name);
    if (!Number.isFinite(value)) return;
    const clamped = meta ? Math.max(meta.min_mm, Math.min(meta.max_mm, value)) : value;
    set((state) => ({
      params: { ...state.params, [name]: clamped },
      activeParam: name,
      sweepParam: name,
    }));
  },

  resetToBase: () => {
    set((state) => ({
      params: { ...state.base },
      sweepParam: null,
      highlightedTz: null,
    }));
  },

  randomizeParams: () => {
    const { paramMetas } = get();
    const next: ParamValues = {};
    for (const meta of paramMetas) {
      const span = meta.max_mm - meta.min_mm;
      const raw = meta.min_mm + Math.random() * span;
      const snapped = meta.min_mm + Math.round((raw - meta.min_mm) / meta.step_mm) * meta.step_mm;
      next[meta.name] = Math.max(meta.min_mm, Math.min(meta.max_mm, Number(snapped.toFixed(6))));
    }
    set({ params: next, sweepParam: null, highlightedTz: null });
  },

  setActiveParam: (name) => set({ activeParam: name }),
  requestParamSweep: (name) =>
    set((state) => ({
      activeParam: name,
      sweepParam: name,
      sweepSeq: state.sweepSeq + 1,
    })),
  setHoveredElement: (el) => set({ hoveredElement: el }),

  setLayoutMode: (mode) => {
    try {
      window.localStorage.setItem(LAYOUT_STORAGE_KEY, mode);
    } catch {
      // ignore
    }
    set({ layoutMode: mode });
  },

  setSplitRatio: (ratio) => {
    const clamped = Math.max(0.28, Math.min(0.62, ratio));
    try {
      window.localStorage.setItem(SPLIT_STORAGE_KEY, String(clamped));
    } catch {
      // ignore
    }
    set({ splitRatio: clamped });
  },

  setGeometryTab: (tab) => set({ geometryTab: tab }),
  setExag: (exag) => set({ exag }),
  setXray: (xray) => set({ xray }),
  setSelectedModelId: (id) => set({ selectedModelId: id }),
  setCompareModelId: (id) => set({ compareModelId: id }),
  setModelVersions: (models) => {
    const versions: Record<string, string> = {};
    for (const m of models) {
      versions[m.model_id] = m.version ?? '';
    }
    set({ modelVersions: versions });
  },
  setAutoPredict: (auto) => set({ autoPredict: auto }),

  toggleSParam: (key) => {
    set((state) => {
      const nextVal = !state.visibleS[key];
      const activeCount = (Object.values(state.visibleS) as boolean[]).filter(Boolean).length;
      if (!nextVal && activeCount <= 1) return state;
      return {
        visibleS: { ...state.visibleS, [key]: nextVal },
      };
    });
  },

  toggleShowTz: () => set((state) => ({ showTz: !state.showTz })),

  showAllSParams: () =>
    set({
      visibleS: { s21: true, s11: true, s22: true },
      showTz: true,
    }),

  setZoomMode: (mode) => set({ zoomMode: mode, customXRange: null }),
  setCustomXRange: (range) => set({ customXRange: range }),
  setHighlightedTz: (tz) => set({ highlightedTz: tz }),
}));
