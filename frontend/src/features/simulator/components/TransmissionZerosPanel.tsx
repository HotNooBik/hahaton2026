import { memo } from 'react';

import type { PredictResponse, TransmissionZero } from '@/api/types';
import { findNearestTzDiffMhz, type TzSide } from '@/domain/sparamMetrics';
import { useSimulatorStore } from '@/store/simulatorStore';

interface TransmissionZerosPanelProps {
  prediction: PredictResponse | null;
  comparePrediction: PredictResponse | null;
  onClose?: () => void;
}

export const TransmissionZerosPanel = memo(function TransmissionZerosPanel({
  prediction,
  comparePrediction,
  onClose,
}: TransmissionZerosPanelProps) {
  const highlightedTz = useSimulatorStore((s) => s.highlightedTz);
  const customXRange = useSimulatorStore((s) => s.customXRange);
  const setHighlightedTz = useSimulatorStore((s) => s.setHighlightedTz);
  const setCustomXRange = useSimulatorStore((s) => s.setCustomXRange);

  const leftList = prediction?.transmission_zeros.left ?? [];
  const rightList = prediction?.transmission_zeros.right ?? [];
  const f0 = prediction?.f0_ghz ?? 12.73;

  const handleClickTz = (tz: TransmissionZero) => {
    const targetMin = tz.freq_ghz - 0.015;
    const targetMax = tz.freq_ghz + 0.015;
    if (
      customXRange &&
      Math.abs(customXRange[0] - targetMin) < 1e-4 &&
      Math.abs(customXRange[1] - targetMax) < 1e-4
    ) {
      setCustomXRange(null);
    } else {
      setCustomXRange([targetMin, targetMax]);
    }
  };

  const renderSection = (side: TzSide, title: string, list: readonly TransmissionZero[], cmpList: readonly TransmissionZero[]) => {
    const prefix = side === 'left' ? 'L' : 'R';
    return (
      <div>
        <div className="tz-section-title">
          <span>{title}</span>
          <span className="mono">{list.length}</span>
        </div>

        {!list.length ? (
          <div className="muted" style={{ fontSize: 11.5, padding: '6px 8px', border: '1px dashed var(--border)', borderRadius: 7 }}>
            Нули передачи не обнаружены
          </div>
        ) : (
          <div className="tz-list">
            {list.map((tz, i) => {
              const offsetMhz = (tz.freq_ghz - f0) * 1000.0;
              const cmpDiffMhz = comparePrediction ? findNearestTzDiffMhz(tz, cmpList) : null;
              const isActive =
                highlightedTz !== null && highlightedTz.side === side && highlightedTz.index === tz.index;

              return (
                <button
                  key={`${side}-${tz.index}`}
                  type="button"
                  className={`tz-item${isActive ? ' is-active' : ''}`}
                  onMouseEnter={() =>
                    setHighlightedTz({ side, index: tz.index, freq_ghz: tz.freq_ghz, depth_db: tz.depth_db })
                  }
                  onMouseLeave={() => setHighlightedTz(null)}
                  onClick={() => handleClickTz(tz)}
                  title="Клик — приблизить график к этому нулю передачи"
                >
                  <div className="tz-item-top">
                    <div className="row-wrap" style={{ gap: 6 }}>
                      <span className="tz-badge">
                        {prefix}
                        {i + 1}
                      </span>
                      <span className="mono" style={{ fontWeight: 700, fontSize: 12.5 }}>
                        {tz.freq_ghz.toFixed(4)} ГГц
                      </span>
                    </div>
                    <span className="mono" style={{ fontSize: 12, fontWeight: 650, color: '#fbbf24' }}>
                      {tz.depth_db.toFixed(1)} дБ
                    </span>
                  </div>

                  <div className="tz-item-meta">
                    <span>
                      от f₀: {offsetMhz >= 0 ? '+' : ''}
                      {offsetMhz.toFixed(2)} МГц
                    </span>
                    {cmpDiffMhz !== null ? (
                      <span style={{ color: '#cbd5e1' }}>
                        Δcmp: {cmpDiffMhz >= 0 ? '+' : ''}
                        {cmpDiffMhz.toFixed(2)} МГц
                      </span>
                    ) : null}
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </div>
    );
  };

  return (
    <aside className="tz-panel" aria-label="Список нулей передачи">
      <div className="tz-panel-header">
        <div className="tz-panel-title">Нули передачи (TZ)</div>
        {onClose ? (
          <button
            type="button"
            className="btn btn-sm"
            onClick={onClose}
            title="Свернуть панель нулей передачи"
          >
            Свернуть ▸
          </button>
        ) : null}
      </div>

      <div className="muted" style={{ fontSize: 11.5 }}>
        Наведение подсвечивает точку на АЧХ; клик приближает ±15 МГц вокруг TZ.
      </div>

      {!prediction ? (
        <div className="stack" style={{ gap: 8 }}>
          <div className="skeleton" style={{ height: 64 }} />
          <div className="skeleton" style={{ height: 64 }} />
        </div>
      ) : (
        <div className="stack" style={{ gap: 12 }}>
          {renderSection(
            'left',
            'Левый склон (12.680–12.715 ГГц)',
            leftList,
            comparePrediction?.transmission_zeros.left ?? [],
          )}
          {renderSection(
            'right',
            'Правый склон (12.745–12.780 ГГц)',
            rightList,
            comparePrediction?.transmission_zeros.right ?? [],
          )}
        </div>
      )}
    </aside>
  );
});
