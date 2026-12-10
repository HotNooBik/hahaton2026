import { useEffect, useRef, useState } from 'react';

import type { ErrorHistogramSet, HistoryRow } from '@/api/types';

import { ErrorHistogramChart } from './ErrorHistogramChart';
import { TrainingCurvesChart } from './TrainingCurvesChart';

type AnalyticsChartKey = 'training' | 'histogram';

interface ModelAnalyticsModalProps {
  isOpen: boolean;
  modelName: string;
  foldName: string | null;
  histories: Record<string, HistoryRow[]>;
  errorHistograms: Record<string, ErrorHistogramSet>;
  fallbackHistograms: ErrorHistogramSet | null;
  selectedModelId: string | null;
  onClose: () => void;
}

function ModelAnalyticsModalBody({
  modelName,
  foldName,
  histories,
  errorHistograms,
  fallbackHistograms,
  selectedModelId,
  onClose,
}: Omit<ModelAnalyticsModalProps, 'isOpen'>) {
  const [expandedChart, setExpandedChart] = useState<AnalyticsChartKey | null>(null);
  const [showAllModels, setShowAllModels] = useState(false);
  const bodyRef = useRef<HTMLDivElement | null>(null);
  const [expandedHeight, setExpandedHeight] = useState(520);

  const canCompareMultiple =
    Object.keys(histories).length > 1 || Object.keys(errorHistograms).length > 1;

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (expandedChart !== null) {
          setExpandedChart(null);
        } else {
          onClose();
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [expandedChart, onClose]);

  useEffect(() => {
    const el = bodyRef.current;
    if (!el || expandedChart === null) return;
    const updateHeight = () => {
      // Reserve space for modal body padding, card padding/header, surface padding, and uPlot legend
      const reservePx = showAllModels ? 236 : 172;
      const next = Math.max(240, Math.floor(el.clientHeight - reservePx));
      setExpandedHeight(next);
    };
    updateHeight();
    const ro = new ResizeObserver(updateHeight);
    ro.observe(el);
    return () => ro.disconnect();
  }, [expandedChart, showAllModels]);

  const isFullscreen = expandedChart !== null;

  return (
    <div
      className={`results-modal-backdrop${isFullscreen ? ' is-analytics-fullscreen' : ''}`}
      role="dialog"
      aria-modal="true"
      aria-label={`Графики модели ${modelName}`}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className={`results-modal model-analytics-modal${isFullscreen ? ' is-fullscreen' : ''}`}>
        <div className="results-modal-header">
          <div>
            <h2 className="results-modal-title">Аналитика модели: {modelName}</h2>
            <div className="results-modal-subtitle">
              {foldName ? `Фолд: ${foldName} · ` : ''}
              {isFullscreen
                ? 'Полноэкранный режим графика (Esc — вернуться к обоим)'
                : 'Выберите график кликом или переключателем справа, чтобы раскрыть во весь экран'}
            </div>
          </div>

          <div className="row-wrap" style={{ gap: 8 }}>
            {canCompareMultiple ? (
              <button
                type="button"
                className={`pill${showAllModels ? ' active' : ''}`}
                onClick={() => setShowAllModels((v) => !v)}
                title="Сравнить все модели на обоих графиках"
              >
                {showAllModels ? 'Все модели ✓' : 'Все модели'}
              </button>
            ) : null}
            <div className="analytics-mode-tabs" role="tablist" aria-label="Режим отображения графиков">
              <button
                type="button"
                role="tab"
                aria-selected={expandedChart === null}
                className={`pill${expandedChart === null ? ' active' : ''}`}
                onClick={() => setExpandedChart(null)}
              >
                Оба графика
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={expandedChart === 'training'}
                className={`pill${expandedChart === 'training' ? ' active' : ''}`}
                onClick={() => setExpandedChart('training')}
              >
                Кривые обучения
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={expandedChart === 'histogram'}
                className={`pill${expandedChart === 'histogram' ? ' active' : ''}`}
                onClick={() => setExpandedChart('histogram')}
              >
                Распределение ошибок
              </button>
            </div>
            <button type="button" className="btn btn-sm" onClick={onClose}>
              ✕ Закрыть
            </button>
          </div>
        </div>

        <div ref={bodyRef} className="results-modal-body analytics-modal-body">
          {expandedChart === null ? (
            <div className="analytics-modal-grid">
              <TrainingCurvesChart
                histories={histories}
                selectedModelId={selectedModelId}
                chartHeight={310}
                isExpanded={false}
                showAllModels={showAllModels}
                onToggleExpand={() => setExpandedChart('training')}
              />
              <ErrorHistogramChart
                errorHistograms={errorHistograms}
                fallbackHistograms={fallbackHistograms}
                selectedModelId={selectedModelId}
                chartHeight={310}
                isExpanded={false}
                showAllModels={showAllModels}
                onToggleExpand={() => setExpandedChart('histogram')}
              />
            </div>
          ) : expandedChart === 'training' ? (
            <TrainingCurvesChart
              histories={histories}
              selectedModelId={selectedModelId}
              chartHeight={expandedHeight}
              isExpanded
              showAllModels={showAllModels}
              onToggleExpand={() => setExpandedChart(null)}
            />
          ) : (
            <ErrorHistogramChart
              errorHistograms={errorHistograms}
              fallbackHistograms={fallbackHistograms}
              selectedModelId={selectedModelId}
              chartHeight={expandedHeight}
              isExpanded
              showAllModels={showAllModels}
              onToggleExpand={() => setExpandedChart(null)}
            />
          )}
        </div>
      </div>
    </div>
  );
}

export function ModelAnalyticsModal(props: ModelAnalyticsModalProps) {
  if (!props.isOpen) return null;
  return <ModelAnalyticsModalBody {...props} />;
}
