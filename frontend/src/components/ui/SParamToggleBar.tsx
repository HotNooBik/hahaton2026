import type { SParamKey, VisibleSParams, ZoomMode } from '@/domain/sparamMetrics';

interface SParamToggleBarProps {
  visibleS: VisibleSParams;
  showTz: boolean;
  onToggleS: (key: SParamKey) => void;
  onToggleTz: () => void;
  onShowAll: () => void;
  zoomMode?: ZoomMode;
  hasCustomZoom?: boolean;
  onZoomChange?: (mode: ZoomMode) => void;
  onResetCustomZoom?: () => void;
  tzLabel?: string;
}

const S_ITEMS: { key: SParamKey; label: string; color: string }[] = [
  { key: 's21', label: 'S₂₁', color: '#38bdf8' },
  { key: 's11', label: 'S₁₁', color: '#f43f5e' },
  { key: 's22', label: 'S₂₂', color: '#a855f7' },
];

export function SParamToggleBar({
  visibleS,
  showTz,
  onToggleS,
  onToggleTz,
  onShowAll,
  zoomMode,
  hasCustomZoom = false,
  onZoomChange,
  onResetCustomZoom,
  tzLabel = 'TZ',
}: SParamToggleBarProps) {
  return (
    <div className="row-wrap" style={{ justifyContent: 'space-between', width: '100%' }}>
      <div className="s-toggle-bar">
        {S_ITEMS.map(({ key, label, color }) => (
          <button
            key={key}
            type="button"
            data-sparam={key}
            className={`s-toggle${visibleS[key] ? ' active' : ''}`}
            onClick={() => onToggleS(key)}
          >
            <span className="s-dot" style={{ background: color }} />
            {label}
          </button>
        ))}
        <button type="button" className="pill" onClick={onShowAll}>
          Все
        </button>
        <button
          type="button"
          data-sparam="tz"
          className={`s-toggle${showTz ? ' active' : ''}`}
          onClick={onToggleTz}
        >
          <span className="s-dot" style={{ background: '#f59e0b' }} />
          {tzLabel}
        </button>
      </div>

      {onZoomChange && zoomMode ? (
        <div className="row-wrap" style={{ gap: 6 }}>
          <button
            type="button"
            className={`pill${!hasCustomZoom && zoomMode === 'full' ? ' active' : ''}`}
            onClick={() => onZoomChange('full')}
          >
            Весь диапазон (12.63–12.83 ГГц)
          </button>
          <button
            type="button"
            className={`pill${!hasCustomZoom && zoomMode === 'passband' ? ' active' : ''}`}
            onClick={() => onZoomChange('passband')}
          >
            Полоса (12.67–12.79 ГГц)
          </button>
          {hasCustomZoom && onResetCustomZoom ? (
            <button type="button" className="pill active" onClick={onResetCustomZoom}>
              ↺ Сброс зума
            </button>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
