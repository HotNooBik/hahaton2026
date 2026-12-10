import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';

import type { ParameterGroup, ParameterMeta } from '@/api/types';
import { deltaCssClass, formatDeltaUm } from '@/domain/formatting';
import { useSimulatorStore } from '@/store/simulatorStore';

import { ExportParamsButton } from './ExportParamsButton';
import { ParameterNumberInput } from './ParameterNumberInput';

interface ParameterPanelProps {
  isFetching: boolean;
  onRunPredict: () => void;
  compact?: boolean;
}

type GroupFilter = 'all' | ParameterGroup;

const GROUPS_ORDER: readonly ParameterGroup[] = ['cavities', 'main_irises', 'cross_irises'];

function DiceIcon() {
  return (
    <svg
      width="15"
      height="15"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <rect x="3" y="3" width="18" height="18" rx="3" />
      <circle cx="8.5" cy="8.5" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="15.5" cy="8.5" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="12" cy="12" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="8.5" cy="15.5" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="15.5" cy="15.5" r="1.2" fill="currentColor" stroke="none" />
    </svg>
  );
}

interface ParameterRowProps {
  meta: ParameterMeta;
  registerRowRef: (name: string, el: HTMLDivElement | null) => void;
}

const ParameterRow = memo(function ParameterRow({ meta, registerRowRef }: ParameterRowProps) {
  const val = useSimulatorStore((s) => s.params[meta.name] ?? meta.base_mm);
  const baseVal = useSimulatorStore((s) => s.base[meta.name] ?? meta.base_mm);
  const isActive = useSimulatorStore(
    (s) => s.activeParam === meta.name || s.selectedParam === meta.name,
  );
  const isSelected = useSimulatorStore((s) => s.selectedParam === meta.name);
  const setParam = useSimulatorStore((s) => s.setParam);
  const setActiveParam = useSimulatorStore((s) => s.setActiveParam);
  const selectParamForEdit = useSimulatorStore((s) => s.selectParamForEdit);

  const dMm = val - baseVal;
  const isOob = val < meta.min_mm - 1e-6 || val > meta.max_mm + 1e-6;
  const sliderVal = Math.max(meta.min_mm, Math.min(meta.max_mm, val));

  return (
    <div
      ref={(el) => registerRowRef(meta.name, el)}
      className={`param-row${isActive ? ' active' : ''}${isSelected ? ' is-selected' : ''}${isOob ? ' is-oob' : ''}`}
      onMouseEnter={() => {
        setActiveParam(meta.name);
      }}
      onPointerDown={() => {
        selectParamForEdit(meta.name);
      }}
      onFocus={() => {
        selectParamForEdit(meta.name);
      }}
    >
      <div className="param-meta" title={meta.label_ru}>
        <div className="param-name">
          {meta.name}
          <span className={`param-delta ${deltaCssClass(dMm)}`}>{formatDeltaUm(dMm)}</span>
          {isOob ? (
            <span
              className="param-oob-badge"
              title={`Вне диапазона [${meta.min_mm.toFixed(3)}, ${meta.max_mm.toFixed(3)}] мм (экстраполяция)`}
            >
              OOB
            </span>
          ) : null}
        </div>
        <div className="param-desc">{meta.label_ru}</div>
      </div>

      <input
        type="range"
        aria-label={`${meta.name} slider`}
        min={meta.min_mm}
        max={meta.max_mm}
        step={meta.step_mm}
        value={sliderVal}
        onPointerDown={() => {
          selectParamForEdit(meta.name);
        }}
        onChange={(e) => {
          setParam(meta.name, parseFloat(e.target.value));
        }}
      />

      <ParameterNumberInput
        meta={meta}
        value={val}
        registryKey={`panel:${meta.name}`}
        onInteract={() => {
          selectParamForEdit(meta.name);
        }}
        onChange={(v) => {
          setParam(meta.name, v);
        }}
      />
    </div>
  );
});

export const ParameterPanel = memo(function ParameterPanel({
  isFetching,
  onRunPredict,
  compact = false,
}: ParameterPanelProps) {
  const initialized = useSimulatorStore((s) => s.initialized);
  const paramMetas = useSimulatorStore((s) => s.paramMetas);
  const autoPredict = useSimulatorStore((s) => s.autoPredict);
  const resetToBase = useSimulatorStore((s) => s.resetToBase);
  const randomizeParams = useSimulatorStore((s) => s.randomizeParams);
  const setAutoPredict = useSimulatorStore((s) => s.setAutoPredict);

  const [groupFilter, setGroupFilter] = useState<GroupFilter>('all');
  const rowRefs = useRef<Record<string, HTMLDivElement | null>>({});

  useEffect(() => {
    return useSimulatorStore.subscribe((state, prevState) => {
      if (state.focusParamNonce === prevState.focusParamNonce) return;
      const targetName = state.selectedParam ?? state.activeParam;
      const rowEl = rowRefs.current[targetName];
      if (rowEl) {
        rowEl.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      }
    });
  }, []);

  const grouped = useMemo(() => {
    const map: Record<ParameterGroup, ParameterMeta[]> = {
      cavities: [],
      main_irises: [],
      cross_irises: [],
    };
    for (const meta of paramMetas) {
      map[meta.group].push(meta);
    }
    return map;
  }, [paramMetas]);

  const groupTabs = useMemo<{ key: GroupFilter; label: string }[]>(() => {
    const tabs: { key: GroupFilter; label: string }[] = [
      { key: 'all', label: `Все (${paramMetas.length})` },
      { key: 'cavities', label: `Полости (${grouped.cavities.length})` },
      { key: 'main_irises', label: `Осн. (${grouped.main_irises.length})` },
    ];
    if (grouped.cross_irises.length > 0) {
      tabs.push({ key: 'cross_irises', label: `Перекр. (${grouped.cross_irises.length})` });
    }
    return tabs;
  }, [paramMetas.length, grouped]);

  const handleReset = () => {
    resetToBase();
    if (!autoPredict) onRunPredict();
  };

  const handleRandom = () => {
    randomizeParams();
    if (!autoPredict) onRunPredict();
  };

  const registerRowRef = useCallback((name: string, el: HTMLDivElement | null) => {
    rowRefs.current[name] = el;
  }, []);

  const visibleGroups = groupFilter === 'all' ? GROUPS_ORDER : [groupFilter];

  return (
    <div className="card">
      <div className="section-header" style={{ marginBottom: 8 }}>
        <h2>Управление геометрическими параметрами ({paramMetas.length})</h2>
        {isFetching ? (
          <span className="badge mono" style={{ color: 'var(--s21)', borderColor: 'rgba(56,189,248,0.4)' }}>
            <span className="spinner" /> расчёт…
          </span>
        ) : null}
      </div>

      <div className="param-toolbar-row">
        <div className="row-wrap" style={{ gap: 6 }}>
          <div className="param-auto-group">
            <input
              type="checkbox"
              className="param-auto-checkbox"
              checked={autoPredict}
              aria-label="Режим авто-расчёта"
              title={autoPredict ? 'Выключить авто-расчёт' : 'Включить авто-расчёт'}
              onChange={(e) => setAutoPredict(e.target.checked)}
            />
            {autoPredict ? (
              <button
                type="button"
                className="btn btn-sm param-auto-inactive-btn"
                disabled
                title="Включён автоматический расчёт при изменении параметров"
              >
                Авто-расчёт
              </button>
            ) : (
              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={!initialized || isFetching}
                onClick={onRunPredict}
              >
                ▶ Запустить инференс
              </button>
            )}
          </div>
          <button type="button" className="btn btn-sm" disabled={!initialized} onClick={handleReset}>
            Базовые
          </button>
          <button
            type="button"
            className="btn btn-sm param-dice-btn"
            disabled={!initialized}
            onClick={handleRandom}
            title="Случайные параметры"
            aria-label="Случайные параметры"
          >
            <DiceIcon />
          </button>
          <ExportParamsButton align="left" />
        </div>

        <div className="param-group-pills">
          {groupTabs.map((tab) => (
            <button
              key={tab.key}
              type="button"
              className={`pill${groupFilter === tab.key ? ' active' : ''}`}
              onClick={() => setGroupFilter(tab.key)}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {!initialized ? (
        <div className="stack" style={{ gap: 8 }}>
          {Array.from({ length: 6 }).map((_, idx) => (
            <div key={idx} className="skeleton" style={{ height: 42 }} />
          ))}
        </div>
      ) : (
        <div className="stack" style={{ gap: compact ? 8 : 10 }}>
          {visibleGroups.map((gKey) => {
            const items = grouped[gKey];
            if (!items.length) return null;
            const groupTitle = items[0]?.group_label_ru ?? gKey;

            return (
              <div key={gKey} className="param-group">
                <div className="param-group-title">
                  <span>{groupTitle}</span>
                  <span className="muted" style={{ fontWeight: 400 }}>
                    ±0.050 мм
                  </span>
                </div>

                {items.map((meta) => (
                  <ParameterRow
                    key={meta.name}
                    meta={meta}
                    registerRowRef={registerRowRef}
                  />
                ))}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
});
