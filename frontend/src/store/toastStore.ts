import { create } from 'zustand';

export type ToastKind = 'loading' | 'success' | 'info' | 'error';

export interface ToastItem {
  id: string;
  key?: string;
  kind: ToastKind;
  title: string;
  detail?: string;
  shownAt: number;
}

interface ToastState {
  toasts: ToastItem[];
  upsertLoading: (key: string, title: string, detail?: string, delayMs?: number) => void;
  clearLoading: (key: string) => void;
  notify: (kind: Exclude<ToastKind, 'loading'>, title: string, detail?: string, durationMs?: number) => void;
  dismiss: (id: string) => void;
}

const DEFAULT_SHOW_DELAY_MS = 120;
const MIN_VISIBLE_MS = 250;
const MAX_TOASTS = 4;

const showTimers = new Map<string, number>();
const hideTimers = new Map<string, number>();
const autoDismissTimers = new Map<string, number>();
const pendingMeta = new Map<string, { title: string; detail?: string }>();
let seq = 0;

function clearTimer(map: Map<string, number>, key: string) {
  const tid = map.get(key);
  if (tid !== undefined) {
    window.clearTimeout(tid);
    map.delete(key);
  }
}

export const useToastStore = create<ToastState>((set, get) => ({
  toasts: [],

  upsertLoading: (key, title, detail, delayMs = DEFAULT_SHOW_DELAY_MS) => {
    clearTimer(hideTimers, key);

    const existing = get().toasts.find((t) => t.key === key);
    if (existing) {
      if (existing.title !== title || existing.detail !== detail) {
        set((state) => ({
          toasts: state.toasts.map((t) => (t.key === key ? { ...t, title, detail } : t)),
        }));
      }
      return;
    }

    pendingMeta.set(key, { title, detail });
    if (showTimers.has(key)) return;

    const timer = window.setTimeout(() => {
      showTimers.delete(key);
      const meta = pendingMeta.get(key);
      pendingMeta.delete(key);
      if (!meta) return;

      const id = `loading:${key}`;
      set((state) => {
        const filtered = state.toasts.filter((t) => t.key !== key);
        const next: ToastItem = {
          id,
          key,
          kind: 'loading',
          title: meta.title,
          detail: meta.detail,
          shownAt: Date.now(),
        };
        return { toasts: [...filtered, next].slice(-MAX_TOASTS) };
      });
    }, Math.max(0, delayMs));

    showTimers.set(key, timer);
  },

  clearLoading: (key) => {
    clearTimer(showTimers, key);
    pendingMeta.delete(key);

    const existing = get().toasts.find((t) => t.key === key);
    if (!existing) return;

    const elapsed = Date.now() - existing.shownAt;
    const remaining = Math.max(0, MIN_VISIBLE_MS - elapsed);
    if (remaining === 0) {
      set((state) => ({ toasts: state.toasts.filter((t) => t.key !== key) }));
      return;
    }

    clearTimer(hideTimers, key);
    const timer = window.setTimeout(() => {
      hideTimers.delete(key);
      set((state) => ({ toasts: state.toasts.filter((t) => t.key !== key) }));
    }, remaining);
    hideTimers.set(key, timer);
  },

  notify: (kind, title, detail, durationMs) => {
    const id = `toast:${++seq}`;
    const timeoutMs = durationMs ?? (kind === 'error' ? 4500 : 2400);
    const item: ToastItem = {
      id,
      kind,
      title,
      detail,
      shownAt: Date.now(),
    };

    set((state) => ({ toasts: [...state.toasts, item].slice(-MAX_TOASTS) }));

    const timer = window.setTimeout(() => {
      autoDismissTimers.delete(id);
      set((state) => ({ toasts: state.toasts.filter((t) => t.id !== id) }));
    }, timeoutMs);
    autoDismissTimers.set(id, timer);
  },

  dismiss: (id) => {
    clearTimer(autoDismissTimers, id);
    const target = get().toasts.find((t) => t.id === id);
    if (target?.key) {
      clearTimer(showTimers, target.key);
      clearTimer(hideTimers, target.key);
      pendingMeta.delete(target.key);
    }
    set((state) => ({ toasts: state.toasts.filter((t) => t.id !== id) }));
  },
}));
