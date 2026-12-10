import { useQueryClient } from '@tanstack/react-query';
import type { ReactNode } from 'react';
import { Link, NavLink } from 'react-router';

import { api } from '@/api/endpoints';
import { queryKeys } from '@/api/queries';
import { Badge } from '@/components/ui/Badge';
import { verdictBadgeClass } from '@/domain/formatting';

interface AppHeaderProps {
  title: string;
  subtitle: string;
  filterId?: string;
  verdictStatus?: string;
  modelName?: string | null;
  rightSlot?: ReactNode;
}

export function AppHeader({
  title,
  subtitle,
  filterId,
  verdictStatus,
  modelName,
  rightSlot,
}: AppHeaderProps) {
  const queryClient = useQueryClient();

  const prefetchResults = () => {
    if (!filterId) return;
    void import('@/features/results/ResultsPage');
    void queryClient.prefetchQuery({
      queryKey: queryKeys.trainingSummary(filterId, null, null),
      queryFn: ({ signal }) => api.getTrainingSummary(null, filterId, null, signal),
      staleTime: 10_000,
    });
  };

  const simHref = filterId ? `/filters/${encodeURIComponent(filterId)}` : '/';
  const resultsHref = filterId ? `/filters/${encodeURIComponent(filterId)}/results` : '/results';

  return (
    <header className="card topbar">
      <div className="topbar-title">
        <div className="row-wrap">
          {filterId ? (
            <Link to="/" className="btn btn-sm" title="Вернуться к списку проектов СВЧ-фильтров">
              ← Проекты
            </Link>
          ) : null}
          <h1>{title}</h1>
          {verdictStatus ? <Badge className={verdictBadgeClass(verdictStatus)}>{verdictStatus}</Badge> : null}
          {modelName ? <Badge className="mono">{modelName}</Badge> : null}
        </div>
        <p className="topbar-sub">{subtitle}</p>
      </div>

      <div className="topbar-right">
        {rightSlot}
        {filterId ? (
          <nav className="nav-links" aria-label="Навигация по проекту">
            <NavLink to={simHref} end className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}>
              3D/2D Симулятор
            </NavLink>
            <NavLink
              to={resultsHref}
              className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}
              onMouseEnter={prefetchResults}
              onFocus={prefetchResults}
            >
              Результаты и лидерборд
            </NavLink>
          </nav>
        ) : null}
      </div>
    </header>
  );
}
