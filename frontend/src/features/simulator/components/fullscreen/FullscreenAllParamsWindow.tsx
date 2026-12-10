import { memo, useMemo, useState, type RefObject } from 'react';

import type { ParameterGroup, ParameterMeta } from '@/api/types';
import { deltaCssClass, formatDeltaUm } from '@/domain/formatting';
import { useSimulatorStore } from '@/store/simulatorStore';

import { ExportParamsButton } from '../ExportParamsButton';
import { ParameterNumberInput } from '../ParameterNumberInput';
import { DesktopWindow } from './DesktopWindow';

export interface AllParamsWindowState {
  id: string;
  x: number;
  y: number;
  width: number;
  height: number;
  zIndex: number;
  minimized: boolean;
  maximized: boolean;
}

interface FullscreenAllParamsWindowProps {
  win: AllParamsWindowState;
  focused: boolean;
  containerRef: RefObject<HTMLDivElement | null>;
  dockTargetRef?: RefObject<HTMLElement | null>;
  onFocus: () => void;
  onMove: (x: number, y: number) => void;
  onResizeRect: (rect: { x: number; y: number; width: number; height: number }) => void;
  onMinimize: () => void;
  onToggleMaximize: () => void;
}

type GroupFilter = 'all' | ParameterGroup;

const GROUPS_ORDER: readonly ParameterGroup[] = ['cavities', 'main_irises', 'cross_irises'];

interface AllParamItemProps {
  meta: ParameterMeta;
  minimized: boolean;
  onWindowFocus: () => void;
}

const AllParamItem = memo(function AllParamItem({
  meta,
  minimized,
  onWindowFocus,
}: AllParamItemProps) {
  const val = useSimulatorStore((s) => s.params[meta.name] ?? meta.base_mm);
  const baseVal = useSimulatorStore((s) => s.base[meta.name] ?? meta.base_mm);
  const isSelected = useSimulatorStore((s) => s.selectedParam === meta.name);
  const isActive = useSimulatorStore(
    (s) => s.activeParam === meta.name || s.selectedParam === meta.name,
  );
  const setParam = useSimulatorStore((s) => s.setParam);
  const setActiveParam = useSimulatorStore((s) => s.setActiveParam);
  const selectParamForEdit = useSimulatorStore((s) => s.selectParamForEdit);

  const deltaMm = val - baseVal;
  const isOob = val < meta.min_mm - 1e-6 || val > meta.max_mm + 1e-6;
  const sliderVal = Math.max(meta.min_mm, Math.min(meta.max_mm, val));

  const handleSelect = () => {
    onWindowFocus();
    selectParamForEdit(meta.name);
  };

  return (
    <div
      className={`fs-all-param-card${isActive ? ' is-active' : ''}${isSelected ? ' is-selected' : ''}${isOob ? ' is-oob' : ''}`}
      onMouseEnter={() => setActiveParam(meta.name)}
      onPointerDown={handleSelect}
    >
      <div className="fs-all-param-head">
        <div className="fs-all-param-title">
          <span className="mono fs-all-param-code">{meta.name}</span>
          <span className="fs-all-param-desc" title={meta.label_ru}>
            {meta.label_ru}
          </span>
        </div>
        <div className="fs-all-param-metrics">
          {isOob ? (
            <span
              className="fs-oob-pill"
              title={`Вне базового диапазона [${meta.min_mm.toFixed(3)}, ${meta.max_mm.toFixed(3)}] мм`}
            >
              вне ±50
            </span>
          ) : null}
          <span className={`mono fs-all-param-delta ${deltaCssClass(deltaMm)}`}>
            {formatDeltaUm(deltaMm)}
          </span>
        </div>
      </div>

      <div className="fs-all-param-controls">
        <input
          type="range"
          min={meta.min_mm}
          max={meta.max_mm}
          step={meta.step_mm}
          value={sliderVal}
          aria-label={`Слайдер ${meta.name}`}
          onPointerDown={handleSelect}
          onFocus={handleSelect}
          onChange={(e) => {
            const v = parseFloat(e.target.value);
            if (Number.isFinite(v)) setParam(meta.name, v);
          }}
        />
        <ParameterNumberInput
          meta={meta}
          value={val}
          registryKey={minimized ? undefined : `fs-all:${meta.name}`}
          onInteract={handleSelect}
          onChange={(v) => setParam(meta.name, v)}
          ariaLabel={`Значение ${meta.name}`}
        />
        <span className="muted mono fs-all-param-base" title="Базовое значение">
          баз. {baseVal.toFixed(4)}
        </span>
      </div>
    </div>
  );
});

export const FullscreenAllParamsWindow = memo(function FullscreenAllParamsWindow({
  win,
  focused,
  containerRef,
  dockTargetRef,
  onFocus,
  onMove,
  onResizeRect,
  onMinimize,
  onToggleMaximize,
}: FullscreenAllParamsWindowProps) {
  const [groupFilter, setGroupFilter] = useState<GroupFilter>('all');

  const initialized = useSimulatorStore((s) => s.initialized);
  const paramMetas = useSimulatorStore((s) => s.paramMetas);
  const params = useSimulatorStore((s) => s.params);
  const base = useSimulatorStore((s) => s.base);
  const resetToBase = useSimulatorStore((s) => s.resetToBase);
  const randomizeParams = useSimulatorStore((s) => s.randomizeParams);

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
      { key: 'main_irises', label: `Осн. диафрагмы (${grouped.main_irises.length})` },
    ];
    if (grouped.cross_irises.length > 0) {
      tabs.push({ key: 'cross_irises', label: `Перекр. диафрагмы (${grouped.cross_irises.length})` });
    }
    return tabs;
  }, [paramMetas.length, grouped]);

  const modifiedCount = useMemo(() => {
    let count = 0;
    for (const meta of paramMetas) {
      const v = params[meta.name] ?? meta.base_mm;
      const b = base[meta.name] ?? meta.base_mm;
      if (Math.abs(v - b) >= 5e-5) count++;
    }
    return count;
  }, [paramMetas, params, base]);

  const visibleGroups = groupFilter === 'all' ? GROUPS_ORDER : [groupFilter];

  return (
    <DesktopWindow
      id={win.id}
      title={`Все параметры фильтра (${paramMetas.length})`}
      icon="📋"
      x={win.x}
      y={win.y}
      width={win.width}
      height={win.height}
      minWidth={520}
      minHeight={360}
      zIndex={win.zIndex}
      minimized={win.minimized}
      maximized={win.maximized}
      resizable
      focused={focused}
      containerRef={containerRef}
      dockTargetRef={dockTargetRef}
      onFocus={onFocus}
      onMove={onMove}
      onResizeRect={onResizeRect}
      onMinimize={onMinimize}
      onToggleMaximize={onToggleMaximize}
    >
      <div className="fs-all-params-body" onPointerDown={onFocus}>
        <div className="fs-all-params-toolbar">
          <div className="row-wrap" style={{ gap: 6 }}>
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

          <div className="row-wrap" style={{ gap: 6 }}>
            <span className="badge mono" style={{ fontSize: 11 }}>
              Изменено: {modifiedCount}/{paramMetas.length}
            </span>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!initialized}
              onClick={resetToBase}
            >
              Базовые
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!initialized}
              onClick={randomizeParams}
            >
              Случайный
            </button>
            <ExportParamsButton align="right" />
          </div>
        </div>

        <div className="fs-all-params-scroll">
          {!initialized ? (
            <div className="muted" style={{ padding: 20, textAlign: 'center', fontSize: 13 }}>
              Загрузка параметров фильтра…
            </div>
          ) : (
            visibleGroups.map((gKey) => {
              const items = grouped[gKey];
              if (!items.length) return null;
              const groupTitle = items[0]?.group_label_ru ?? gKey;
              return (
                <section key={gKey} className="fs-all-params-group">
                  <div className="fs-all-params-group-head">
                    <span>{groupTitle}</span>
                    <span className="muted mono" style={{ fontSize: 11 }}>
                      слайдер ±50 мкм · ввод произвольный
                    </span>
                  </div>
                  <div className="fs-all-params-grid">
                    {items.map((meta) => (
                      <AllParamItem
                        key={meta.name}
                        meta={meta}
                        minimized={win.minimized}
                        onWindowFocus={onFocus}
                      />
                    ))}
                  </div>
                </section>
              );
            })
          )}
        </div>
      </div>
    </DesktopWindow>
  );
});
