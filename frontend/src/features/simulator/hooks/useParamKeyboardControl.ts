import { useEffect, useRef } from 'react';

import { useSimulatorStore } from '@/store/simulatorStore';

import { focusAndSeedParamInput } from './paramInputRegistry';

interface UseParamKeyboardControlOptions {
  enabled: boolean;
  getTargetParam: () => string | null;
  getPreferredInputKey?: () => string | undefined;
}

function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
  return target.isContentEditable;
}

export function useParamKeyboardControl({
  enabled,
  getTargetParam,
  getPreferredInputKey,
}: UseParamKeyboardControlOptions): void {
  const getTargetParamRef = useRef(getTargetParam);
  const getPreferredInputKeyRef = useRef(getPreferredInputKey);

  useEffect(() => {
    getTargetParamRef.current = getTargetParam;
    getPreferredInputKeyRef.current = getPreferredInputKey;
  });

  useEffect(() => {
    if (!enabled) return;

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (isEditableTarget(e.target) || isEditableTarget(document.activeElement)) return;

      const targetParam = getTargetParamRef.current();
      if (!targetParam) return;

      const store = useSimulatorStore.getState();
      if (!store.initialized) return;

      if (e.key === 'ArrowUp' || e.key === 'ArrowRight') {
        e.preventDefault();
        store.stepParam(targetParam, 1);
        return;
      }
      if (e.key === 'ArrowDown' || e.key === 'ArrowLeft') {
        e.preventDefault();
        store.stepParam(targetParam, -1);
        return;
      }

      if (/^[0-9.,]$/.test(e.key)) {
        const ch = e.key === ',' ? '.' : e.key;
        const ok = focusAndSeedParamInput(
          targetParam,
          ch,
          getPreferredInputKeyRef.current?.(),
        );
        if (ok) {
          e.preventDefault();
        }
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [enabled]);
}
