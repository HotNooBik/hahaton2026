import {
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type KeyboardEvent,
} from 'react';

import type { ParameterMeta } from '@/api/types';

import { registerParamInput } from '../hooks/paramInputRegistry';

interface ParameterNumberInputProps {
  meta: ParameterMeta;
  value: number;
  registryKey?: string;
  onChange: (value: number) => void;
  onInteract?: () => void;
  ariaLabel?: string;
  className?: string;
}

const DRAFT_PATTERN = /^\d*([.,]\d{0,4})?$/;

function formatFixed4(v: number): string {
  return Number.isFinite(v) ? v.toFixed(4) : '0.0000';
}

function roundTo4(v: number): number {
  return Math.max(0, Math.round(v * 10000) / 10000);
}

export function ParameterNumberInput({
  meta,
  value,
  registryKey,
  onChange,
  onInteract,
  ariaLabel,
  className,
}: ParameterNumberInputProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const onChangeRef = useRef(onChange);
  const onInteractRef = useRef(onInteract);

  useEffect(() => {
    onChangeRef.current = onChange;
    onInteractRef.current = onInteract;
  });

  const [focused, setFocused] = useState(false);
  const [draft, setDraft] = useState(() => formatFixed4(value));

  const isOutOfBounds = value < meta.min_mm - 1e-6 || value > meta.max_mm + 1e-6;
  const displayValue = focused ? draft : formatFixed4(value);

  useEffect(() => {
    if (!registryKey) return;
    return registerParamInput(registryKey, {
      focus: () => {
        inputRef.current?.focus();
      },
      startTyping: (char: string) => {
        const normalized = char === ',' ? '.' : char;
        const nextDraft = normalized === '.' ? '0.' : normalized;
        setFocused(true);
        setDraft(nextDraft);
        onInteractRef.current?.();
        const parsed = parseFloat(nextDraft);
        if (Number.isFinite(parsed) && !nextDraft.endsWith('.')) {
          onChangeRef.current(roundTo4(parsed));
        }
      },
    });
  }, [registryKey]);

  const handleChange = (e: ChangeEvent<HTMLInputElement>) => {
    const raw = e.target.value;
    if (!DRAFT_PATTERN.test(raw)) return;
    setDraft(raw);
    const normalized = raw.replace(',', '.');
    if (normalized === '' || normalized.endsWith('.')) return;
    const parsed = parseFloat(normalized);
    if (Number.isFinite(parsed)) {
      onInteract?.();
      onChange(roundTo4(parsed));
    }
  };

  const commitDraft = () => {
    const normalized = draft.replace(',', '.');
    const parsed = parseFloat(normalized);
    if (Number.isFinite(parsed) && normalized !== '') {
      const rounded = roundTo4(parsed);
      setDraft(formatFixed4(rounded));
      onChange(rounded);
    } else {
      setDraft(formatFixed4(value));
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
      e.preventDefault();
      e.stopPropagation();
      const dir = e.key === 'ArrowUp' ? 1 : -1;
      const baseNum = parseFloat(draft.replace(',', '.'));
      const cur = Number.isFinite(baseNum) ? baseNum : value;
      const next = roundTo4(cur + dir * meta.step_mm);
      setDraft(formatFixed4(next));
      onInteract?.();
      onChange(next);
      return;
    }
    if (e.key === 'Enter') {
      commitDraft();
      inputRef.current?.blur();
      return;
    }
    if (e.key === 'Escape') {
      setDraft(formatFixed4(value));
      inputRef.current?.blur();
    }
  };

  const combinedClass = ['param-num-input', isOutOfBounds ? 'is-oob' : '', className ?? '']
    .filter(Boolean)
    .join(' ');

  return (
    <input
      ref={inputRef}
      type="text"
      inputMode="decimal"
      aria-label={ariaLabel ?? `${meta.name} value`}
      className={combinedClass}
      value={displayValue}
      onPointerDown={() => {
        onInteract?.();
      }}
      onFocus={() => {
        setDraft(formatFixed4(value));
        setFocused(true);
        onInteract?.();
      }}
      onBlur={() => {
        commitDraft();
        setFocused(false);
      }}
      onChange={handleChange}
      onKeyDown={handleKeyDown}
    />
  );
}
