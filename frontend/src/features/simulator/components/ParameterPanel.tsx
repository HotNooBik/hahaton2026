import { memo, useEffect, useMemo, useRef, useState } from 'react';

import type { ParameterGroup, ParameterMeta } from '@/api/types';
import { deltaCssClass, formatDeltaUm } from '@/domain/formatting';
import { useSimulatorStore } from '@/store/simulatorStore';

interface ParameterPanelProps {
  isFetching: boolean;
  onRunPredict: () => void;
  compact?: boolean;
}

type GroupFilter = 'all' | ParameterGroup;

const GROUP_TABS: { key: GroupFilter; label: string }[] = [
  { key: 'all', label: 'Все (17)' },
  { key: 'cavities', label: 'Полости (6)' },
  { key: 'main_irises', label: 'Осн. (7)' },
  { key: 'cross_irises', label: 'Перекр. (4)' },
];

const GROUPS_ORDER: readonly ParameterGroup[] = ['cavities', 'main_irises', 'cross_irises'];

interface ParameterRowProps {
  meta: ParameterMeta;
  onHoverRow: (name: string) => void;
  registerRowRef: (name: string, el: HTMLDivElement | null) => void;
}

const ParameterRow = memo(function ParameterRow({ meta, onHoverRow, registerRowRef }: ParameterRowProps) {
  const val = useSimulatorStore((s) => s.params[meta.name] ?? meta.base_mm);
  const baseVal = useSimulatorStore((s) => s.base[meta.name] ?? meta.base_mm);
  const isActive = useSimulatorStore((s) => s.activeParam === meta.name);
  const setParam = useSimulatorStore((s) => s.setParam);
  const setActiveParam = useSimulatorStore((s) => s.setActiveParam);
  const requestParamSweep = useSimulatorStore((s) => s.requestParamSweep);

  const dMm = val - baseVal;

  return (
    <div
      ref={(el) => registerRowRef(meta.name, el)}
      className={`param-row${isActive ? ' active' : ''}`}
      onMouseEnter={() => {
        onHoverRow(meta.name);
        setActiveParam(meta.name);
      }}
      onPointerDown={() => {
        onHoverRow(meta.name);
        requestParamSweep(meta.name);
      }}
      onFocus={() => {
        onHoverRow(meta.name);
        requestParamSweep(meta.name);
      }}
    >
      <div className="param-meta" title={meta.label_ru}>
        <div className="param-name">
          {meta.name}
          <span className={`param-delta ${deltaCssClass(dMm)}`}>{formatDeltaUm(dMm)}</span>
        </div>
        <div className="param-desc">{meta.label_ru}</div>
      </div>

      <input
        type="range"
        aria-label={`${meta.name} slider`}
        min={meta.min_mm}
        max={meta.max_mm}
        step={meta.step_mm}
        value={val}
        onChange={(e) => {
          onHoverRow(meta.name);
          setParam(meta.name, parseFloat(e.target.value));
        }}
      />

      <input
        type="number"
        aria-label={`${meta.name} value`}
        min={meta.min_mm}
        max={meta.max_mm}
        step={meta.step_mm}
        value={val.toFixed(4)}
        onChange={(e) => {
          const v = parseFloat(e.target.value);
          if (Number.isFinite(v)) {
            onHoverRow(meta.name);
            setParam(meta.name, v);
          }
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
  const localActiveRef = useRef<string | null>(null);

  useEffect(() => {
    return useSimulatorStore.subscribe((state, prevState) => {
      if (state.activeParam === prevState.activeParam) return;
      if (state.activeParam === localActiveRef.current) return;
      localActiveRef.current = state.activeParam;
      const rowEl = rowRefs.current[state.activeParam];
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

  const handleReset = () => {
    resetToBase();
    if (!autoPredict) onRunPredict();
  };

  const handleRandom = () => {
    randomizeParams();
    if (!autoPredict) onRunPredict();
  };

  const handleHoverRow = (name: string) => {
    localActiveRef.current = name;
  };

  const registerRowRef = (name: string, el: HTMLDivElement | null) => {
    rowRefs.current[name] = el;
  };

  const visibleGroups = groupFilter === 'all' ? GROUPS_ORDER : [groupFilter];

  return (
    <div className="card">
      <div className="section-header" style={{ marginBottom: 8 }}>
        <h2>Управление 17 геометрическими параметрами</h2>
        {isFetching ? (
          <span className="badge mono" style={{ color: 'var(--s21)', borderColor: 'rgba(56,189,248,0.4)' }}>
            <span className="spinner" /> расчёт…
          </span>
        ) : null}
      </div>

      <div className="row-wrap" style={{ marginBottom: 8 }}>
        <button
          type="button"
          className="btn btn-primary btn-sm"
          disabled={!initialized || isFetching}
          onClick={onRunPredict}
        >
          ▶ Запустить инференс
        </button>
        <button type="button" className="btn btn-sm" disabled={!initialized} onClick={handleReset}>
          Базовые
        </button>
        <button type="button" className="btn btn-sm" disabled={!initialized} onClick={handleRandom}>
          Случайный
        </button>
        <label className="row-wrap" style={{ fontSize: 12, cursor: 'pointer', marginLeft: 'auto', gap: 5 }}>
          <input
            type="checkbox"
            checked={autoPredict}
            onChange={(e) => setAutoPredict(e.target.checked)}
          />
          Авто-расчёт
        </label>
      </div>

      <div className="row-wrap" style={{ marginBottom: 10, gap: 6 }}>
        {GROUP_TABS.map((tab) => (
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
                    onHoverRow={handleHoverRow}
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
