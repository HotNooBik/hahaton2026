import { useState } from 'react';
import { Link } from 'react-router';

import { useDeleteFilter, useFilters } from '@/api/queries';
import { AppHeader } from '@/components/layout/AppHeader';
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
          subtitle="Проекты волноводных фильтров, параметрическая 3D-геометрия и обученные суррогатные модели"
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
              const isConfirming = confirmDeleteId === f.filter_id;
              const modelsMeta =
                f.models_count > 0
                  ? f.best_r2 !== null && f.best_r2 !== undefined
                    ? `${f.models_count} мод. · R² ${f.best_r2.toFixed(4)}`
                    : `${f.models_count} мод.`
                  : 'Нет моделей';

              return (
                <article key={f.filter_id} className="card project-card">
                  <div className="project-card-head">
                    <div className="project-card-title-block">
                      <h2 className="project-card-title">{f.name}</h2>
                      {f.description ? (
                        <p className="project-card-desc" title={f.description}>
                          {f.description}
                        </p>
                      ) : null}
                    </div>
                    <span className={`project-status-meta mono${f.models_count === 0 ? ' is-empty' : ''}`}>
                      {modelsMeta}
                    </span>
                  </div>

                  <div className="project-schematic-wrap">
                    <FilterSchematicSvg
                      compact
                      nCavities={f.topology.n_cavities}
                      crossCouplings={f.topology.cross_couplings}
                    />
                  </div>

                  <dl className="project-specs-strip">
                    <div className="project-spec-item">
                      <dt className="project-spec-label">Резонаторы</dt>
                      <dd className="project-spec-value mono">{f.topology.n_cavities}</dd>
                    </div>
                    <div className="project-spec-item">
                      <dt className="project-spec-label">Частота f₀</dt>
                      <dd className="project-spec-value mono">{f.target_freq_ghz.toFixed(2)} ГГц</dd>
                    </div>
                    <div className="project-spec-item">
                      <dt className="project-spec-label">Полоса Δf</dt>
                      <dd className="project-spec-value mono">{f.bandwidth_mhz.toFixed(0)} МГц</dd>
                    </div>
                    <div className="project-spec-item">
                      <dt className="project-spec-label">Параметры</dt>
                      <dd className="project-spec-value mono">{f.n_parameters}</dd>
                    </div>
                  </dl>

                  <div className="project-card-footer">
                    <div className="row-wrap" style={{ gap: 8 }}>
                      <Link
                        to={`/filters/${encodeURIComponent(f.filter_id)}`}
                        className="btn btn-primary btn-sm"
                      >
                        Открыть симулятор →
                      </Link>
                      <Link
                        to={`/filters/${encodeURIComponent(f.filter_id)}/results`}
                        className="btn btn-sm"
                      >
                        Результаты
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
                          Удалить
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
