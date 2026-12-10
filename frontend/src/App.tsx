import { Suspense, lazy } from 'react';
import { Navigate, Route, Routes } from 'react-router';

import { DEFAULT_FILTER_ID } from '@/api/endpoints';
import { ErrorBoundary } from '@/components/layout/ErrorBoundary';
import { ToastContainer } from '@/components/ui/ToastContainer';
import ProjectsPage from '@/features/projects/ProjectsPage';
import SimulatorPage from '@/features/simulator/SimulatorPage';

const ResultsPage = lazy(() => import('@/features/results/ResultsPage'));

function RouteSkeleton() {
  return (
    <div className="app-shell">
      <div className="container">
        <div className="skeleton" style={{ height: 68 }} />
        <div className="skeleton" style={{ height: 420 }} />
      </div>
    </div>
  );
}

export default function App() {
  return (
    <ErrorBoundary fallbackTitle="Критическая ошибка приложения">
      <Routes>
        <Route path="/" element={<ProjectsPage />} />
        <Route path="/filters/:filterId" element={<SimulatorPage />} />
        <Route
          path="/filters/:filterId/results"
          element={
            <Suspense fallback={<RouteSkeleton />}>
              <ResultsPage />
            </Suspense>
          }
        />
        <Route
          path="/results"
          element={<Navigate to={`/filters/${DEFAULT_FILTER_ID}/results`} replace />}
        />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
      <ToastContainer />
    </ErrorBoundary>
  );
}
