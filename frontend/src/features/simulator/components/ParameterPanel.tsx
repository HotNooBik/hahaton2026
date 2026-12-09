import { useEffect, useMemo, useRef, useState } from 'react';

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

export function ParameterPanel({ isFetching, onRunPredict, compact = false }: ParameterPanelProps) {
  const initialized = useSimulatorStore((s) => s.initialized);
  const paramMetas = useSimulatorStore((s) => s.paramMetas);
  const params = useSimulatorStore((s) => s.params);
  const base = useSimulatorStore((s) => s.base);
  const activeParam = useSimulatorStore((s) => s.activeParam);
  const autoPredict = useSimulatorStore((s) => s.autoPredict);
  const setParam = useSimulatorStore((s) => s.setParam);
  const setActiveParam = useSimulatorStore((s) => s.setActiveParam);
  const resetToBase = useSimulatorStore((s) => s.resetToBase);
  const randomizeParams = useSimulatorStore((s) => s.randomizeParams);
  const setAutoPredict = useSimulatorStore((s) => s.setAutoPredict);

  const [groupFilter, setGroupFilter] = useState<GroupFilter>('all');
  const rowRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const localActiveRef = useRef<string | null>(null);

  useEffect(() => {
    if (activeParam === localActiveRef.current) return;
    localActiveRef.current = activeParam;
    const rowEl = rowRefs.current[activeParam];
    if (rowEl) {
      rowEl.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }
  }, [activeParam]);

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

                {items.map((meta) => {
                  const val = params[meta.name] ?? meta.base_mm;
                  const baseVal = base[meta.name] ?? meta.base_mm;
                  const dMm = val - baseVal;
                  const isActive = activeParam === meta.name;

                  return (
                    <div
                      key={meta.name}
                      ref={(el) => {
                        rowRefs.current[meta.name] = el;
                      }}
                      className={`param-row${isActive ? ' active' : ''}`}
                      onMouseEnter={() => {
                        localActiveRef.current = meta.name;
                        setActiveParam(meta.name);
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
                        onChange={(e) => setParam(meta.name, parseFloat(e.target.value))}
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
                          if (Number.isFinite(v)) setParam(meta.name, v);
                        }}
                      />
                    </div>
                  );
                })}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
