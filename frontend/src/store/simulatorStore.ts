import { create } from 'zustand';

import { DEFAULT_FILTER_ID } from '@/api/endpoints';
import type {
  AppConfig,
  FilterSpec,
  FilterTopology,
  ModelEntry,
  ParameterMeta,
  ParamName,
  ParamValues,
} from '@/api/types';
import type { HoveredElementInfo } from '@/domain/filterGeometry';
import type { HighlightedTz, SParamKey, VisibleSParams, ZoomMode } from '@/domain/sparamMetrics';

export type ProjectionMode = 'perspective' | 'orthographic';

const SPLIT_STORAGE_KEY = 'sim_split_ratio';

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

function roundTo4(v: number): number {
  return Math.max(0, Math.round(v * 10000) / 10000);
}

export interface SimulatorState {
  initialized: boolean;
  filterId: string;
  filterSpec: FilterSpec | null;
  topology: FilterTopology | null;
  f0Ghz: number;
  bandwidthMhz: number;
  fGhz: number[];
  params: ParamValues;
  base: ParamValues;
  paramMetas: ParameterMeta[];
  paramOrder: string[];
  activeParam: ParamName;
  selectedParam: ParamName | null;
  sweepParam: ParamName | null;
  sweepSeq: number;
  focusParamNonce: number;
  hoveredElement: HoveredElementInfo | null;
  splitRatio: number;
  projectionMode: ProjectionMode;
  exag: 1 | 30;
  tzDrawerOpen: boolean;
  selectedModelId: string | null;
  compareModelId: string;
  modelVersions: Record<string, string>;
  autoPredict: boolean;
  visibleS: VisibleSParams;
  showTz: boolean;
  zoomMode: ZoomMode;
  customXRange: [number, number] | null;
  highlightedTz: HighlightedTz;

  initFromConfig: (config: AppConfig, searchParams: URLSearchParams, filterId?: string | null) => void;
  setParam: (name: ParamName, value: number) => void;
  stepParam: (name: ParamName, deltaSteps: number) => void;
  resetToBase: () => void;
  randomizeParams: () => void;
  setActiveParam: (name: ParamName) => void;
  selectParamForEdit: (name: ParamName, opts?: { scrollToRow?: boolean }) => void;
  requestParamSweep: (name: ParamName) => void;
  setHoveredElement: (el: HoveredElementInfo | null) => void;
  setSplitRatio: (ratio: number) => void;
  setProjectionMode: (mode: ProjectionMode) => void;
  setExag: (exag: 1 | 30) => void;
  setTzDrawerOpen: (open: boolean) => void;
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
  filterId: DEFAULT_FILTER_ID,
  filterSpec: null,
  topology: null,
  f0Ghz: 12.73,
  bandwidthMhz: 100,
  fGhz: [],
  params: {},
  base: {},
  paramMetas: [],
  paramOrder: [],
  activeParam: 'cavity_l1',
  selectedParam: null,
  sweepParam: null,
  sweepSeq: 0,
  focusParamNonce: 0,
  hoveredElement: null,
  splitRatio: readStoredSplitRatio(),
  projectionMode: 'perspective',
  exag: 30,
  tzDrawerOpen: false,
  selectedModelId: null,
  compareModelId: '',
  modelVersions: {},
  autoPredict: true,
  visibleS: { s21: true, s11: true, s22: true },
  showTz: true,
  zoomMode: 'full',
  customXRange: null,
  highlightedTz: null,

  initFromConfig: (config, searchParams, filterIdOverride) => {
    const resolvedFilterId = filterIdOverride?.trim() || config.filter_id || DEFAULT_FILTER_ID;
    const prevState = get();
    const isFilterChanged = !prevState.initialized || prevState.filterId !== resolvedFilterId;

    const base: ParamValues = {};
    const params: ParamValues = {};

    for (const meta of config.parameters) {
      base[meta.name] = meta.base_mm;
      const raw = searchParams.get(meta.name);
      const qv = raw !== null ? parseFloat(raw) : NaN;
      if (Number.isFinite(qv) && qv >= 0) {
        params[meta.name] = roundTo4(qv);
      } else {
        params[meta.name] = meta.base_mm;
      }
    }

    const reqModel = searchParams.get('model_id');
    const validIds = new Set(config.models.map((m) => m.model_id));
    const currentSel = isFilterChanged ? null : prevState.selectedModelId;
    let nextModelId: string | null = config.default_model_id || config.models[0]?.model_id || null;
    if (nextModelId && !validIds.has(nextModelId)) {
      nextModelId = config.models[0]?.model_id ?? null;
    }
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
      filterId: resolvedFilterId,
      filterSpec: config.filter ?? null,
      topology: config.topology ?? null,
      f0Ghz: config.f0_ghz ?? 12.73,
      bandwidthMhz: config.bandwidth_mhz ?? 100,
      fGhz: config.f_ghz,
      base,
      params,
      paramMetas: config.parameters,
      paramOrder: config.parameter_names,
      selectedModelId: nextModelId,
      compareModelId: isFilterChanged ? '' : prevState.compareModelId,
      modelVersions: versions,
      activeParam: config.parameters[0]?.name ?? 'cavity_l1',
      selectedParam: null,
      sweepParam: null,
      tzDrawerOpen: false,
      hoveredElement: isFilterChanged ? null : prevState.hoveredElement,
      customXRange: isFilterChanged ? null : prevState.customXRange,
      highlightedTz: isFilterChanged ? null : prevState.highlightedTz,
    });
  },

  setParam: (name, value) => {
    if (!Number.isFinite(value)) return;
    const nextVal = roundTo4(value);
    set((state) => ({
      params: { ...state.params, [name]: nextVal },
      activeParam: name,
      selectedParam: name,
      sweepParam: name,
    }));
  },

  stepParam: (name, deltaSteps) => {
    const state = get();
    const meta = state.paramMetas.find((m) => m.name === name);
    const step = meta?.step_mm ?? 0.0005;
    const cur = state.params[name] ?? meta?.base_mm ?? 0;
    const nextVal = roundTo4(cur + deltaSteps * step);
    set({
      params: { ...state.params, [name]: nextVal },
      activeParam: name,
      selectedParam: name,
      sweepParam: name,
    });
  },

  resetToBase: () => {
    set((state) => ({
      params: { ...state.base },
      sweepParam: null,
      selectedParam: null,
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
      next[meta.name] = Math.max(meta.min_mm, Math.min(meta.max_mm, roundTo4(snapped)));
    }
    set({ params: next, sweepParam: null, selectedParam: null, highlightedTz: null });
  },

  setActiveParam: (name) => set({ activeParam: name }),

  selectParamForEdit: (name, opts) =>
    set((state) => ({
      activeParam: name,
      selectedParam: name,
      sweepParam: name,
      sweepSeq: state.sweepSeq + 1,
      focusParamNonce: opts?.scrollToRow ? state.focusParamNonce + 1 : state.focusParamNonce,
    })),

  requestParamSweep: (name) =>
    set((state) => ({
      activeParam: name,
      selectedParam: name,
      sweepParam: name,
      sweepSeq: state.sweepSeq + 1,
    })),

  setHoveredElement: (el) => set({ hoveredElement: el }),

  setSplitRatio: (ratio) => {
    const clamped = Math.max(0.28, Math.min(0.62, ratio));
    try {
      window.localStorage.setItem(SPLIT_STORAGE_KEY, String(clamped));
    } catch {
      // ignore
    }
    set({ splitRatio: clamped });
  },

  setProjectionMode: (mode) => set({ projectionMode: mode }),
  setExag: (exag) => set({ exag }),
  setTzDrawerOpen: (open) => set({ tzDrawerOpen: open }),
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
