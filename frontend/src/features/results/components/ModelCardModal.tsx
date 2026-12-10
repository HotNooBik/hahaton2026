import { Suspense, lazy, useEffect } from 'react';

import { ErrorBoundary } from '@/components/layout/ErrorBoundary';

const ModelCardView = lazy(() => import('./ModelCardView'));

interface ModelCardModalProps {
  isOpen: boolean;
  modelName: string;
  modelId: string | null;
  markdown: string | null;
  isLoading?: boolean;
  onClose: () => void;
}

export function ModelCardModal({
  isOpen,
  modelName,
  modelId,
  markdown,
  isLoading = false,
  onClose,
}: ModelCardModalProps) {
  useEffect(() => {
    if (!isOpen) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  return (
    <div
      className="results-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={`Карточка модели ${modelName}`}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="results-modal model-card-modal">
        <div className="results-modal-header">
          <div>
            <h2 className="results-modal-title">
              Карточка модели: {modelName} · <code className="mono">MODEL_CARD.md</code>
            </h2>
            {modelId && modelId !== modelName ? (
              <div className="results-modal-subtitle mono">{modelId}</div>
            ) : null}
          </div>
          <button type="button" className="btn btn-sm" onClick={onClose}>
            ✕ Закрыть (Esc)
          </button>
        </div>

        <div className="results-modal-body">
          {isLoading && !markdown ? (
            <div className="skeleton" style={{ height: 280 }} />
          ) : (
            <ErrorBoundary fallbackTitle="Ошибка отображения MODEL_CARD.md">
              <Suspense fallback={<div className="skeleton" style={{ height: 280 }} />}>
                <ModelCardView markdown={markdown} />
              </Suspense>
            </ErrorBoundary>
          )}
        </div>
      </div>
    </div>
  );
}
