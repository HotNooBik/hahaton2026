import type { ParameterGroup } from '@/api/types';

export interface GeneratedUParamDefault {
  name: string;
  labelRu: string;
  group: ParameterGroup;
  defaultMm: number;
}

export function getValidCrossCouplings(nCavities: number): [number, number][] {
  const half = Math.floor(nCavities / 2);
  const pairs: [number, number][] = [];
  for (let a = 1; a < half; a++) {
    pairs.push([a, nCavities + 1 - a]);
  }
  return pairs;
}

export function getDefaultCrossCouplings(nCavities: number): [number, number][] {
  const half = Math.floor(nCavities / 2);
  const pairs: [number, number][] = [];
  for (let a = 2; a < half; a++) {
    pairs.push([a, nCavities + 1 - a]);
  }
  return pairs;
}

function round4(val: number): number {
  return Math.round(val * 10000) / 10000;
}

export function computeDefaultUFilterParams(
  nCavities: number,
  crossCouplings: readonly [number, number][],
  targetFreqGhz: number,
): GeneratedUParamDefault[] {
  const half = Math.max(2, Math.floor(nCavities / 2));
  const freq = Number.isFinite(targetFreqGhz) && targetFreqGhz > 0.5 ? targetFreqGhz : 12.73;
  const scale = 12.73 / freq;
  const out: GeneratedUParamDefault[] = [];

  for (let i = 1; i <= half; i++) {
    const mirror = nCavities + 1 - i;
    const baseLen = (i === 1 ? 14.4 : 15.65 - 0.1 * ((i - 2) % 3)) * scale;
    out.push({
      name: `cavity_l${i}`,
      labelRu: `Длина полости ${i} (и ${mirror})`,
      group: 'cavities',
      defaultMm: round4(baseLen),
    });
  }

  for (let i = 0; i <= half; i++) {
    if (i === 0) {
      out.push({
        name: 'iris_h01',
        labelRu: `Входная/выходная диафрагма (0–1, ${nCavities}–0)`,
        group: 'main_irises',
        defaultMm: round4(10.15 * scale),
      });
    } else if (i < half) {
      const mLeft = nCavities - i;
      const mRight = mLeft + 1;
      out.push({
        name: `iris_h${i}${i + 1}`,
        labelRu: `Диафрагма связи ${i}–${i + 1} (и ${mLeft}–${mRight})`,
        group: 'main_irises',
        defaultMm: round4(Math.max(4.2, 8.2 - 0.5 * (i - 1)) * scale),
      });
    } else {
      out.push({
        name: `iris_h${half}${half + 1}`,
        labelRu: `Торцевая диафрагма ${half}–${half + 1}`,
        group: 'main_irises',
        defaultMm: round4(Math.max(4.2, 7.6 - 0.35 * Math.max(0, half - 2)) * scale),
      });
    }
  }

  const sortedCross = [...crossCouplings]
    .filter(([a, b]) => a >= 1 && a < half && a + b === nCavities + 1)
    .sort((p1, p2) => p1[0] - p2[0]);

  sortedCross.forEach(([a, b], idx) => {
    out.push({
      name: `iris_h${a}${b}`,
      labelRu: `Перекрёстная диафрагма ${a}–${b}`,
      group: 'cross_irises',
      defaultMm: round4(Math.max(1.6, 3.3 - 0.2 * idx) * scale),
    });
  });

  return out;
}
