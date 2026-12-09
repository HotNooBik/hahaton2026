import type { ModelEntry } from '@/api/types';
import { Badge } from '@/components/ui/Badge';
import { formatHardwareLabel, pickFirstBenchmark, verdictBadgeClass } from '@/domain/formatting';

interface LeaderboardTableProps {
  models: ModelEntry[];
  selectedModel: ModelEntry | null;
  selectedModelId: string | null;
  onSelectModel: (modelId: string) => void;
  onReloadModels: () => void;
  isReloading: boolean;
}

export function LeaderboardTable({
  models,
  selectedModel,
  selectedModelId,
  onSelectModel,
  onReloadModels,
  isReloading,
}: LeaderboardTableProps) {
  const hw = selectedModel?.hardware;
  const hwLine = selectedModel
    ? `Активная модель: ${selectedModel.model_id} | Обучена на: ${hw?.gpu_name || 'CPU'} / ${hw?.cpu_model || '—'} (${hw?.hostname || '—'})`
    : '—';

  return (
    <section className="card">
      <div className="section-header">
        <div>
          <h2>Командный лидерборд моделей (клик по строке переключает всю аналитику)</h2>
          <div className="muted mono" style={{ fontSize: 11.5 }}>
            {hwLine}
          </div>
        </div>
        <button type="button" className="btn btn-sm" disabled={isReloading} onClick={onReloadModels}>
          {isReloading ? '↻ Обновление…' : '↻ Обновить список моделей'}
        </button>
      </div>

      <div className="table-scroll" style={{ maxHeight: 280 }}>
        <table>
          <thead>
            <tr>
              <th>Модель (ID)</th>
              <th>Автор</th>
              <th>Тип / Архитектура</th>
              <th>R²</th>
              <th>Mag MAE</th>
              <th>Med / p95 SSE</th>
              <th>max σ_max</th>
              <th>Δполосой / ΔTZ</th>
              <th>Железо (GPU / CPU)</th>
              <th>Обуч. (с)</th>
              <th>Инф. b=1 (мс)</th>
              <th>Статус</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => {
              const isSelected = m.model_id === selectedModelId;
              const bench = pickFirstBenchmark(m);
              const status = m.verdict?.status ?? 'PENDING';
              return (
                <tr
                  key={m.model_id}
                  className={`clickable${isSelected ? ' selected-row' : ''}`}
                  onClick={() => onSelectModel(m.model_id)}
                >
                  <td className="mono">
                    <b>{m.model_id}</b>
                    {m.is_best ? ' ★' : ''}
                    <div className="muted" style={{ fontSize: 11 }}>
                      {m.display_name}
                    </div>
                  </td>
                  <td>{m.author}</td>
                  <td>
                    <Badge>{m.model_type}</Badge>
                    <div className="muted mono" style={{ fontSize: 11 }}>
                      {m.architecture}
                    </div>
                  </td>
                  <td className="mono">
                    <b>{m.val_r2 !== null && m.val_r2 !== undefined ? m.val_r2.toFixed(6) : '—'}</b>
                  </td>
                  <td className="mono">
                    <b>
                      {m.val_magnitude_mae !== null && m.val_magnitude_mae !== undefined
                        ? m.val_magnitude_mae.toFixed(5)
                        : '—'}
                    </b>
                  </td>
                  <td className="mono">
                    {m.sse_median !== null &&
                    m.sse_median !== undefined &&
                    m.sse_p95 !== null &&
                    m.sse_p95 !== undefined
                      ? `${m.sse_median.toFixed(2)} / ${m.sse_p95.toFixed(2)}`
                      : '—'}
                  </td>
                  <td className="mono">
                    {m.max_sigma_max !== null && m.max_sigma_max !== undefined ? m.max_sigma_max.toFixed(4) : '—'}
                  </td>
                  <td className="mono">
                    {m.passband_edge_median_mhz !== null &&
                    m.passband_edge_median_mhz !== undefined &&
                    m.tz_median_mismatch_mhz !== null &&
                    m.tz_median_mismatch_mhz !== undefined
                      ? `${m.passband_edge_median_mhz.toFixed(2)} / ${m.tz_median_mismatch_mhz.toFixed(2)} МГц`
                      : '—'}
                  </td>
                  <td className="mono" style={{ fontSize: 11 }}>
                    {formatHardwareLabel(m.hardware)}
                  </td>
                  <td className="mono">
                    {m.train_time_sec !== null && m.train_time_sec !== undefined ? m.train_time_sec.toFixed(1) : '—'}
                  </td>
                  <td className="mono">{bench ? `${bench.batch1_ms.toFixed(3)} (${bench.device})` : '—'}</td>
                  <td>
                    <Badge className={verdictBadgeClass(status)}>{status}</Badge>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
