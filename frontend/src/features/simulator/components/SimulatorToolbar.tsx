import { useState } from 'react';

import { useSetFavoriteModel } from '@/api/queries';
import type { ModelEntry } from '@/api/types';
import { ModelSelectorModal } from '@/components/models/ModelSelectorModal';
import { useSimulatorStore } from '@/store/simulatorStore';
import { useToastStore } from '@/store/toastStore';

interface SimulatorToolbarProps {
  models: ModelEntry[];
  isReloading: boolean;
  onReloadModels: () => void;
}

type PickerMode = 'primary' | 'compare' | null;

export function SimulatorToolbar({ models, isReloading, onReloadModels }: SimulatorToolbarProps) {
  const [pickerMode, setPickerMode] = useState<PickerMode>(null);

  const filterId = useSimulatorStore((s) => s.filterId);
  const selectedModelId = useSimulatorStore((s) => s.selectedModelId);
  const compareModelId = useSimulatorStore((s) => s.compareModelId);
  const setSelectedModelId = useSimulatorStore((s) => s.setSelectedModelId);
  const setCompareModelId = useSimulatorStore((s) => s.setCompareModelId);

  const favoriteMutation = useSetFavoriteModel(filterId);

  const activeModel = models.find((m) => m.model_id === selectedModelId) ?? models[0] ?? null;
  const compareModel = compareModelId
    ? (models.find((m) => m.model_id === compareModelId) ?? null)
    : null;

  const handleToggleFavorite = (nextFavId: string | null) => {
    favoriteMutation.mutate(nextFavId, {
      onSuccess: (res) => {
        if (res.favorite_model_id) {
          useToastStore
            .getState()
            .notify('success', 'Избранная модель сохранена', `${res.favorite_model_id} · открывается по умолчанию`, 2600);
        } else {
          useToastStore
            .getState()
            .notify('success', 'Избранная модель сброшена', `По умолчанию лучшая по R² (${res.best_model_id})`, 2600);
        }
      },
      onError: (err) =>
        useToastStore
          .getState()
          .notify('error', 'Не удалось обновить избранную модель', err instanceof Error ? err.message : undefined),
    });
  };

  return (
    <div className="row-wrap" style={{ gap: 8 }}>
      <span className="muted" style={{ fontSize: 12 }}>
        Модель:
      </span>
      <button
        type="button"
        className="toolbar-model-btn"
        disabled={!models.length}
        onClick={() => setPickerMode('primary')}
        title={activeModel ? `${activeModel.display_name} (${activeModel.model_id})` : 'Выбрать модель'}
      >
        <span className="toolbar-model-btn-text">
          {activeModel?.is_favorite ? <span className="toolbar-model-btn-star">★</span> : null}
          <span>{activeModel ? activeModel.display_name : 'Нет моделей'}</span>
        </span>
        <span className="toolbar-model-btn-caret" aria-hidden="true">
          ▾
        </span>
      </button>

      <span className="muted" style={{ fontSize: 12 }}>
        Сравнить:
      </span>
      <div className="row-wrap" style={{ gap: 4 }}>
        <button
          type="button"
          className="toolbar-model-btn"
          disabled={!models.length}
          onClick={() => setPickerMode('compare')}
          title={compareModel ? `${compareModel.display_name} (${compareModel.model_id})` : 'Выбрать модель для сравнения'}
        >
          <span className={`toolbar-model-btn-text${!compareModel ? ' muted' : ''}`}>
            {compareModel ? compareModel.display_name : '— без сравнения —'}
          </span>
          <span className="toolbar-model-btn-caret" aria-hidden="true">
            ▾
          </span>
        </button>

        {compareModelId ? (
          <button
            type="button"
            className="toolbar-clear-btn"
            onClick={() => setCompareModelId('')}
            title="Убрать сравнение"
            aria-label="Убрать модель для сравнения"
          >
            ✕
          </button>
        ) : null}
      </div>

      <button
        type="button"
        className="btn"
        disabled={isReloading}
        onClick={onReloadModels}
        title="Пересканировать папку models/"
      >
        {isReloading ? '↻ …' : '↻ Обновить'}
      </button>

      <ModelSelectorModal
        isOpen={pickerMode !== null}
        title={pickerMode === 'compare' ? 'Сравнить с моделью' : 'Выбор модели'}
        models={models}
        selectedModelId={pickerMode === 'compare' ? compareModelId || null : selectedModelId}
        primaryModelId={pickerMode === 'compare' ? selectedModelId : null}
        allowClear={pickerMode === 'compare' && Boolean(compareModelId)}
        clearLabel="Убрать сравнение"
        onClear={() => setCompareModelId('')}
        onSelectModel={(mid) => {
          if (pickerMode === 'compare') {
            setCompareModelId(mid);
          } else {
            setSelectedModelId(mid);
          }
        }}
        onToggleFavorite={handleToggleFavorite}
        isUpdatingFavorite={favoriteMutation.isPending}
        onClose={() => setPickerMode(null)}
      />
    </div>
  );
}
