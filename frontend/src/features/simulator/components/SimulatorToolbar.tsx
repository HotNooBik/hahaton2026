import type { ModelEntry } from '@/api/types';
import { Badge } from '@/components/ui/Badge';
import { formatModelOptionLabel } from '@/domain/formatting';
import type { PredictTransport } from '@/features/simulator/hooks/useLivePrediction';
import { useSimulatorStore } from '@/store/simulatorStore';

interface SimulatorToolbarProps {
  models: ModelEntry[];
  isReloading: boolean;
  transport: PredictTransport;
  onReloadModels: () => void;
}

export function SimulatorToolbar({ models, isReloading, transport, onReloadModels }: SimulatorToolbarProps) {
  const selectedModelId = useSimulatorStore((s) => s.selectedModelId);
  const compareModelId = useSimulatorStore((s) => s.compareModelId);
  const layoutMode = useSimulatorStore((s) => s.layoutMode);
  const setSelectedModelId = useSimulatorStore((s) => s.setSelectedModelId);
  const setCompareModelId = useSimulatorStore((s) => s.setCompareModelId);
  const setLayoutMode = useSimulatorStore((s) => s.setLayoutMode);

  return (
    <div className="row-wrap" style={{ gap: 8 }}>
      <div className="segmented" role="group" aria-label="Режим компоновки">
        <button
          type="button"
          className={`segmented-btn${layoutMode === 'overview' ? ' active' : ''}`}
          onClick={() => setLayoutMode('overview')}
        >
          Обзор
        </button>
        <button
          type="button"
          className={`segmented-btn${layoutMode === 'live' ? ' active' : ''}`}
          onClick={() => setLayoutMode('live')}
        >
          Живая настройка
        </button>
      </div>

      <div className="row-wrap" style={{ gap: 6 }}>
        <label className="muted" htmlFor="modelSelect" style={{ fontSize: 12 }}>
          Модель:
        </label>
        <select
          id="modelSelect"
          className="toolbar-select"
          value={selectedModelId ?? ''}
          onChange={(e) => setSelectedModelId(e.target.value || null)}
        >
          {!models.length ? <option value="">Загрузка моделей…</option> : null}
          {models.map((m) => (
            <option key={m.model_id} value={m.model_id}>
              {formatModelOptionLabel(m)}
            </option>
          ))}
        </select>

        <label className="muted" htmlFor="compareModelSelect" style={{ fontSize: 12 }}>
          Сравнить:
        </label>
        <select
          id="compareModelSelect"
          className="toolbar-select"
          value={compareModelId}
          onChange={(e) => setCompareModelId(e.target.value)}
        >
          <option value="">— без сравнения —</option>
          {models.map((m) => (
            <option key={m.model_id} value={m.model_id}>
              {formatModelOptionLabel(m)}
            </option>
          ))}
        </select>

        <button
          type="button"
          className="btn btn-sm"
          disabled={isReloading}
          onClick={onReloadModels}
          title="Пересканировать папку models/"
        >
          {isReloading ? '↻ …' : '↻ Обновить'}
        </button>

        <Badge
          className={transport === 'ws' ? 'badge-go' : undefined}
          title={
            transport === 'ws'
              ? 'Бинарный WebSocket (/ws/predict) активен'
              : 'Резервный HTTP режим (/api/predict)'
          }
        >
          {transport === 'ws' ? '● WS' : '○ HTTP'}
        </Badge>
      </div>
    </div>
  );
}
