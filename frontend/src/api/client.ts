/** Ошибка HTTP-запроса к бэкенду; `message` берётся из поля `detail` FastAPI, если оно есть. */
export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

interface RequestOptions {
  method?: 'GET' | 'POST' | 'PUT' | 'DELETE';
  body?: unknown;
  signal?: AbortSignal;
}

async function extractErrorMessage(resp: Response): Promise<string> {
  try {
    const payload: unknown = await resp.json();
    if (payload && typeof payload === 'object' && 'detail' in payload) {
      const detail = (payload as { detail: unknown }).detail;
      return typeof detail === 'string' ? detail : JSON.stringify(detail);
    }
  } catch {
    // Тело не JSON — используем статус.
  }
  return `HTTP ${resp.status} ${resp.statusText}`.trim();
}

/** Тонкая обёртка над fetch: JSON и FormData in/out, единый тип ошибки, поддержка AbortSignal. */
export async function requestJson<T>(url: string, { method = 'GET', body, signal }: RequestOptions = {}): Promise<T> {
  const isFormData = typeof FormData !== 'undefined' && body instanceof FormData;
  const resp = await fetch(url, {
    method,
    signal,
    headers: body === undefined || isFormData ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : isFormData ? (body as FormData) : JSON.stringify(body),
  });
  if (!resp.ok) {
    throw new ApiError(resp.status, await extractErrorMessage(resp));
  }
  return (await resp.json()) as T;
}

/** Выполняет запрос и возвращает бинарный Blob вместе с именем файла из Content-Disposition. */
export async function requestBlob(
  url: string,
  { method = 'POST', body, signal }: RequestOptions = {},
): Promise<{ blob: Blob; filename: string | null }> {
  const isFormData = typeof FormData !== 'undefined' && body instanceof FormData;
  const resp = await fetch(url, {
    method,
    signal,
    headers: body === undefined || isFormData ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : isFormData ? (body as FormData) : JSON.stringify(body),
  });
  if (!resp.ok) {
    throw new ApiError(resp.status, await extractErrorMessage(resp));
  }
  const cd = resp.headers.get('Content-Disposition') ?? '';
  const match = cd.match(/filename="?([^";]+)"?/i);
  const filename = match?.[1]?.trim() || null;
  const blob = await resp.blob();
  return { blob, filename };
}

/** Собирает query-string, пропуская пустые значения. */
export function buildQuery(params: Record<string, string | number | null | undefined>): string {
  const qs = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== null && value !== undefined && value !== '') qs.set(key, String(value));
  }
  const str = qs.toString();
  return str ? `?${str}` : '';
}
