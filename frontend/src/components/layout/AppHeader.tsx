import { useQueryClient } from '@tanstack/react-query';
import type { ReactNode } from 'react';
import { NavLink } from 'react-router';

import { api } from '@/api/endpoints';
import { queryKeys } from '@/api/queries';
import { Badge } from '@/components/ui/Badge';
import { verdictBadgeClass } from '@/domain/formatting';

interface AppHeaderProps {
  title: string;
  subtitle: string;
  verdictStatus?: string;
  modelName?: string | null;
  rightSlot?: ReactNode;
}

export function AppHeader({ title, subtitle, verdictStatus, modelName, rightSlot }: AppHeaderProps) {
  const queryClient = useQueryClient();

  const prefetchResults = () => {
    void import('@/features/results/ResultsPage');
    void queryClient.prefetchQuery({
      queryKey: queryKeys.trainingSummary(null),
      queryFn: ({ signal }) => api.getTrainingSummary(null, signal),
      staleTime: 10_000,
    });
  };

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

      <div className="topbar-right">
        {rightSlot}
        <nav className="nav-links" aria-label="Навигация по разделам">
          <NavLink to="/" end className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}>
            3D/2D Симулятор
          </NavLink>
          <NavLink
            to="/results"
            className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}
            onMouseEnter={prefetchResults}
            onFocus={prefetchResults}
          >
            Результаты и лидерборд
          </NavLink>
        </nav>
      </div>
    </header>
  );
}
