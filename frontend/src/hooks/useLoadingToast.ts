import { useEffect } from 'react';

import { useToastStore } from '@/store/toastStore';

export function useLoadingToast(
  key: string,
  active: boolean,
  title: string,
  detail?: string,
  delayMs = 120,
): void {
  const upsertLoading = useToastStore((s) => s.upsertLoading);
  const clearLoading = useToastStore((s) => s.clearLoading);

  useEffect(() => {
    if (active) {
      upsertLoading(key, title, detail, delayMs);
    } else {
      clearLoading(key);
    }
  }, [key, active, title, detail, delayMs, upsertLoading, clearLoading]);

  useEffect(() => {
    return () => {
      clearLoading(key);
    };
  }, [key, clearLoading]);
}
