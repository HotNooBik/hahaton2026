import { Suspense, lazy } from 'react';
import { Navigate, Route, Routes } from 'react-router';

import { ErrorBoundary } from '@/components/layout/ErrorBoundary';
import { ToastContainer } from '@/components/ui/ToastContainer';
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
        <Route path="/" element={<SimulatorPage />} />
        <Route
          path="/results"
          element={
            <Suspense fallback={<RouteSkeleton />}>
              <ResultsPage />
            </Suspense>
          }
        />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
      <ToastContainer />
    </ErrorBoundary>
  );
}
