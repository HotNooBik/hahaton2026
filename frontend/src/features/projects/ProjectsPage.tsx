import { useState } from 'react';
import { Link } from 'react-router';

import { useDeleteFilter, useFilters } from '@/api/queries';
import { AppHeader } from '@/components/layout/AppHeader';
import { Badge } from '@/components/ui/Badge';
import { useLoadingToast } from '@/hooks/useLoadingToast';
import { useToastStore } from '@/store/toastStore';

import { CreateFilterModal } from './CreateFilterModal';
import { FilterSchematicSvg } from './FilterSchematicSvg';
import './projects.css';

export default function ProjectsPage() {
  const filtersQuery = useFilters();
  const deleteMutation = useDeleteFilter();

  const [isCreateOpen, setIsCreateOpen] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  useLoadingToast('projects-list', filtersQuery.isLoading, 'Загрузка проектов фильтров…');

  const filters = filtersQuery.data?.filters ?? [];
  const errorMsg = filtersQuery.error instanceof Error ? filtersQuery.error.message : null;

  const handleConfirmDelete = (filterId: string, filterName: string) => {
    deleteMutation.mutate(filterId, {
      onSuccess: () => {
        setConfirmDeleteId(null);
        useToastStore.getState().notify('success', 'Проект удалён', filterName, 2500);
      },
      onError: (err) => {
        useToastStore
          .getState()
          .notify('error', 'Ошибка удаления', err instanceof Error ? err.message : undefined);
      },
    });
  };

  return (
    <div className="app-shell">
      <div className="container">
        <AppHeader
          title="Система суррогатных моделей СВЧ-фильтров"
          subtitle="Реестр проектов волноводных фильтров, параметрическая 3D-геометрия и библиотеки нейромоделей"
          rightSlot={
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => setIsCreateOpen(true)}
            >
              + Создать СВЧ-фильтр
            </button>
          }
        />

        {errorMsg ? <div className="alert-error">{errorMsg}</div> : null}

        {filtersQuery.isLoading && filters.length === 0 ? (
          <div className="projects-grid">
            {Array.from({ length: 2 }).map((_, i) => (
              <div key={i} className="card skeleton" style={{ height: 260 }} />
            ))}
          </div>
        ) : (
          <section className="projects-grid" aria-label="Проекты СВЧ-фильтров">
            {filters.map((f) => {
              const crossText =
                f.topology.cross_couplings.length > 0
                  ? f.topology.cross_couplings.map(([a, b]) => `${a}–${b}`).join(', ')
                  : 'нет';
              const isConfirming = confirmDeleteId === f.filter_id;

              return (
                <article key={f.filter_id} className="card project-card">
                  <div className="project-card-head">
                    <div>
                      <div className="row-wrap" style={{ gap: 6, marginBottom: 4 }}>
                        <Badge className={f.is_builtin ? 'badge-go' : ''}>
                          {f.is_builtin ? 'Кейс 01 · базовый' : 'Пользовательский'}
                        </Badge>
                        <Badge className="mono">{f.filter_id}</Badge>
                      </div>
                      <h2 className="project-card-title">{f.name}</h2>
                      {f.description ? <p className="project-card-desc">{f.description}</p> : null}
                    </div>
                  </div>

                  <div className="project-schematic-wrap">
                    <FilterSchematicSvg
                      compact
                      nCavities={f.topology.n_cavities}
                      crossCouplings={f.topology.cross_couplings}
                    />
                  </div>

                  <div className="project-specs-grid">
                    <div className="project-spec-cell">
                      <span className="project-spec-label">Резонаторы</span>
                      <span className="project-spec-value mono">{f.topology.n_cavities} (U-тип)</span>
                    </div>
                    <div className="project-spec-cell">
                      <span className="project-spec-label">Полоса / f₀</span>
                      <span className="project-spec-value mono">
                        {f.target_freq_ghz.toFixed(2)} ГГц · {f.bandwidth_mhz.toFixed(0)} МГц
                      </span>
                    </div>
                    <div className="project-spec-cell">
                      <span className="project-spec-label">Параметры</span>
                      <span className="project-spec-value mono">{f.n_parameters}</span>
                    </div>
                    <div className="project-spec-cell">
                      <span className="project-spec-label">Модели · R²</span>
                      <span className="project-spec-value mono">
                        {f.models_count}
                        {f.best_r2 !== null && f.best_r2 !== undefined
                          ? ` · ${f.best_r2.toFixed(4)}`
                          : ''}
                      </span>
                    </div>
                  </div>

                  <div className="muted" style={{ fontSize: 12 }}>
                    Перекрёстные связи: <span className="mono">{crossText}</span>
                    {f.engineering_notes ? ` · ${f.engineering_notes}` : ''}
                  </div>

                  <div className="project-card-footer">
                    <div className="row-wrap" style={{ gap: 8 }}>
                      <Link
                        to={`/filters/${encodeURIComponent(f.filter_id)}`}
                        className="btn btn-primary btn-sm"
                      >
                        Открыть 3D-симулятор →
                      </Link>
                      <Link
                        to={`/filters/${encodeURIComponent(f.filter_id)}/results`}
                        className="btn btn-sm"
                      >
                        Результаты и модели
                      </Link>
                    </div>

                    {!f.is_builtin ? (
                      isConfirming ? (
                        <div className="row-wrap" style={{ gap: 4 }}>
                          <button
                            type="button"
                            className="btn btn-sm"
                            style={{ borderColor: 'rgba(248,113,113,0.6)', color: '#fca5a5' }}
                            disabled={deleteMutation.isPending}
                            onClick={() => handleConfirmDelete(f.filter_id, f.name)}
                          >
                            Удалить
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => setConfirmDeleteId(null)}
                          >
                            Отмена
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          className="btn btn-sm"
                          title="Удалить проект"
                          onClick={() => setConfirmDeleteId(f.filter_id)}
                        >
                          🗑 Удалить
                        </button>
                      )
                    ) : null}
                  </div>
                </article>
              );
            })}
          </section>
        )}
      </div>

      <CreateFilterModal isOpen={isCreateOpen} onClose={() => setIsCreateOpen(false)} />
    </div>
  );
}
