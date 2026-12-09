import type { TransmissionZero } from '@/api/types';

export type SParamKey = 's21' | 's11' | 's22';
export type VisibleSParams = Record<SParamKey, boolean>;
export type ZoomMode = 'full' | 'passband';
export type TzSide = 'left' | 'right';

export type HighlightedTz = {
  side: TzSide;
  index: number;
  freq_ghz: number;
  depth_db: number;
} | null;

export const PASSBAND_RANGE_GHZ: [number, number] = [12.67, 12.79];
export const DEFAULT_FULL_RANGE_GHZ: [number, number] = [12.627912, 12.832914];
export const LEFT_TZ_WINDOW_GHZ: [number, number] = [12.68, 12.715];
export const RIGHT_TZ_WINDOW_GHZ: [number, number] = [12.745, 12.78];

export function resolveXRange(
  zoomMode: ZoomMode,
  fGhz: readonly number[] | undefined,
  customRange: [number, number] | null,
): [number, number] {
  if (customRange) return customRange;
  if (zoomMode === 'passband') return PASSBAND_RANGE_GHZ;
  if (fGhz && fGhz.length >= 2) {
    const first = fGhz[0];
    const last = fGhz[fGhz.length - 1];
    if (first !== undefined && last !== undefined) {
      return [first, last];
    }
  }
  return DEFAULT_FULL_RANGE_GHZ;
}

/** Возвращает сдвиг (в МГц) относительно ближайшего нуля передачи из `otherList`, либо `null`, если список пуст. */
export function findNearestTzDiffMhz(tz: TransmissionZero, otherList: readonly TransmissionZero[]): number | null {
  if (!otherList.length) return null;
  let bestDiff = Infinity;
  for (const cand of otherList) {
    const diff = (tz.freq_ghz - cand.freq_ghz) * 1000.0;
    if (Math.abs(diff) < Math.abs(bestDiff)) {
      bestDiff = diff;
    }
  }
  return Number.isFinite(bestDiff) ? bestDiff : null;
}
