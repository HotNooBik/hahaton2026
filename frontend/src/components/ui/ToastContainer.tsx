import { useToastStore, type ToastKind } from '@/store/toastStore';

function kindGlyph(kind: Exclude<ToastKind, 'loading'>): string {
  if (kind === 'success') return '✓';
  if (kind === 'error') return '!';
  return 'i';
}

export function ToastContainer() {
  const toasts = useToastStore((s) => s.toasts);
  const dismiss = useToastStore((s) => s.dismiss);

  if (toasts.length === 0) return null;

  return (
    <div className="toast-stack" role="status" aria-live="polite" aria-relevant="additions text">
      {toasts.map((toast) => (
        <div key={toast.id} className={`toast-card toast-${toast.kind}`}>
          <div className="toast-icon" aria-hidden="true">
            {toast.kind === 'loading' ? <span className="spinner" /> : kindGlyph(toast.kind)}
          </div>
          <div className="toast-body">
            <div className="toast-title">{toast.title}</div>
            {toast.detail ? <div className="toast-detail mono">{toast.detail}</div> : null}
          </div>
          {toast.kind !== 'loading' ? (
            <button
              type="button"
              className="toast-close"
              aria-label="Закрыть уведомление"
              onClick={() => dismiss(toast.id)}
            >
              ×
            </button>
          ) : null}
        </div>
      ))}
    </div>
  );
}
