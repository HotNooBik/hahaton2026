import type { ParamValues, PredictResponse } from './types';

export interface CachedPredictionPair {
  primary: PredictResponse;
  compare: PredictResponse | null;
}

const DEFAULT_PARAM_ORDER = [
  'cavity_l1',
  'cavity_l2',
  'cavity_l3',
  'cavity_l4',
  'cavity_l5',
  'cavity_l6',
  'iris_h01',
  'iris_h12',
  'iris_h23',
  'iris_h34',
  'iris_h45',
  'iris_h49',
  'iris_h56',
  'iris_h58',
  'iris_h67',
  'iris_h211',
  'iris_h310',
];

export function buildParamsKey(params: ParamValues, paramOrder?: string[]): string {
  const names = paramOrder && paramOrder.length > 0 ? paramOrder : DEFAULT_PARAM_ORDER;
  const parts: number[] = [];
  for (const name of names) {
    const val = params[name] ?? 0;
    parts.push(Math.round(val * 1_000_000));
  }
  return parts.join(',');
}

export function buildSweepContextKey(
  params: ParamValues,
  activeParam: string,
  paramOrder?: string[],
): string {
  const names = paramOrder && paramOrder.length > 0 ? paramOrder : DEFAULT_PARAM_ORDER;
  const parts: string[] = [];
  for (const name of names) {
    if (name === activeParam) {
      parts.push('*');
    } else {
      parts.push(String(Math.round((params[name] ?? 0) * 1_000_000)));
    }
  }
  return parts.join(',');
}

export class ClientPredictionCache {
  private readonly maxEntries: number;
  private readonly entries = new Map<string, CachedPredictionPair>();

  constructor(maxEntries = 512) {
    this.maxEntries = Math.max(1, maxEntries);
  }

  makeKey(opts: {
    filterId?: string;
    modelId: string;
    modelVersion?: string;
    compareModelId?: string;
    compareModelVersion?: string;
    params: ParamValues;
    paramOrder?: string[];
  }): string {
    const cmpId = opts.compareModelId && opts.compareModelId !== opts.modelId ? opts.compareModelId : '';
    const cmpVer = cmpId ? (opts.compareModelVersion ?? '') : '';
    return [
      opts.filterId ?? '',
      opts.modelId,
      opts.modelVersion ?? '',
      cmpId,
      cmpVer,
      buildParamsKey(opts.params, opts.paramOrder),
    ].join('|');
  }

  get(key: string): CachedPredictionPair | undefined {
    const found = this.entries.get(key);
    if (!found) return undefined;
    // Refresh recency (LRU)
    this.entries.delete(key);
    this.entries.set(key, found);
    return found;
  }

  has(key: string): boolean {
    return this.entries.has(key);
  }

  set(key: string, value: CachedPredictionPair): void {
    if (this.entries.has(key)) {
      this.entries.delete(key);
    }
    this.entries.set(key, value);
    while (this.entries.size > this.maxEntries) {
      const oldestKey = this.entries.keys().next().value;
      if (oldestKey === undefined) break;
      this.entries.delete(oldestKey);
    }
  }

  clear(): void {
    this.entries.clear();
  }

  get size(): number {
    return this.entries.size;
  }
}

export const predictionCache = new ClientPredictionCache(512);
