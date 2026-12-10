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

  if (filterId) {
    const simHref = `/filters/${encodeURIComponent(filterId)}`;
    const resultsHref = `/filters/${encodeURIComponent(filterId)}/results`;

    return (
      <header className="site-header">
        <div className="site-header-inner">
          <div className="site-header-left">
            <Link to="/" className="btn btn-sm" title="Вернуться к списку проектов СВЧ-фильтров">
              ← К проектам
            </Link>
          </div>

          <div className="site-header-center">
            <h1 className="site-header-title" title={title}>
              {title}
            </h1>
            <p className="site-header-sub" title={subtitle}>
              {subtitle}
            </p>
          </div>

          <div className="site-header-right">
            <nav className="nav-links" aria-label="Навигация по проекту">
              <NavLink to={simHref} end className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}>
                Симулятор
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
          </div>
        </div>
      </header>
    );
  }

  return (
    <header className="card topbar">
      <div className="topbar-title">
        <div className="row-wrap">
          <h1>{title}</h1>
          {verdictStatus ? <Badge className={verdictBadgeClass(verdictStatus)}>{verdictStatus}</Badge> : null}
          {modelName ? <Badge className="mono">{modelName}</Badge> : null}
        </div>
        <p className="topbar-sub">{subtitle}</p>
      </div>

      {rightSlot ? <div className="topbar-right">{rightSlot}</div> : null}
    </header>
  );
}
