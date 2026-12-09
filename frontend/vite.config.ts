import { fileURLToPath, URL } from 'node:url';

import react from '@vitejs/plugin-react';
import { defineConfig, loadEnv } from 'vite';

/**
 * Dev: `npm run dev` поднимает Vite на :5173 с HMR и проксирует `/api` и `/health` на FastAPI.
 * Prod: `npm run build` собирает `dist/`, который FastAPI раздаёт сам (см. app/main.py).
 *
 * Переменные окружения (можно задать в `frontend/.env.local` или в docker-compose):
 *   VITE_API_PROXY_TARGET — адрес бэкенда для прокси (по умолчанию http://127.0.0.1:8000);
 *   VITE_USE_POLLING=true — включить polling-вотчер (нужно для некоторых Docker/WSL-маунтов).
 */
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  const apiTarget = env.VITE_API_PROXY_TARGET || 'http://127.0.0.1:8000';
  const usePolling = env.VITE_USE_POLLING === 'true';

  return {
    plugins: [react()],
    resolve: {
      alias: {
        '@': fileURLToPath(new URL('./src', import.meta.url)),
      },
    },
    server: {
      port: 5173,
      strictPort: true,
      proxy: {
        '/api': { target: apiTarget, changeOrigin: true },
        '/health': { target: apiTarget, changeOrigin: true },
        '/ws': { target: apiTarget, ws: true, changeOrigin: true },
      },
      watch: usePolling ? { usePolling: true, interval: 300 } : undefined,
    },
    preview: {
      port: 4173,
      proxy: {
        '/api': { target: apiTarget, changeOrigin: true },
        '/ws': { target: apiTarget, ws: true, changeOrigin: true },
      },
    },
    build: {
      target: 'es2022',
      chunkSizeWarningLimit: 1200,
    },
  };
});
