import { useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react';

interface SplitPaneProps {
  ratio: number;
  onRatioChange: (nextRatio: number) => void;
  defaultRatio?: number;
  minRatio?: number;
  maxRatio?: number;
  left: ReactNode;
  right: ReactNode;
}

export function SplitPane({
  ratio,
  onRatioChange,
  defaultRatio = 0.42,
  minRatio = 0.28,
  maxRatio = 0.62,
  left,
  right,
}: SplitPaneProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const clamp = (val: number) => Math.max(minRatio, Math.min(maxRatio, val));

  const updateFromClientX = (clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const next = (clientX - rect.left) / rect.width;
    onRatioChange(clamp(next));
  };

  const handlePointerDown = (e: PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
    updateFromClientX(e.clientX);
  };

  const handlePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    updateFromClientX(e.clientX);
  };

  const handlePointerUp = (e: PointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setDragging(false);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      onRatioChange(clamp(ratio - 0.02));
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      onRatioChange(clamp(ratio + 0.02));
    }
  };

  const leftPct = `${(clamp(ratio) * 100).toFixed(2)}%`;

  return (
    <div ref={containerRef} className="split-pane">
      <div className="split-pane-left" style={{ width: leftPct }}>
        {left}
      </div>

      <div
        role="separator"
        aria-orientation="vertical"
        aria-label="Изменить ширину панелей"
        aria-valuenow={Math.round(ratio * 100)}
        aria-valuemin={Math.round(minRatio * 100)}
        aria-valuemax={Math.round(maxRatio * 100)}
        tabIndex={0}
        className={`split-divider${dragging ? ' is-dragging' : ''}`}
        title="Потяните для изменения ширины · Двойной клик сбрасывает"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onDoubleClick={() => onRatioChange(defaultRatio)}
        onKeyDown={handleKeyDown}
      >
        <div className="split-divider-bar" />
      </div>

      <div className="split-pane-right" style={{ flex: 1 }}>
        {right}
      </div>
    </div>
  );
}
