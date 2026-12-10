import type { FilterTopology, ParamName, ParamValues } from '@/api/types';

export const CAVITY_NAMES: readonly ParamName[] = [
  'cavity_l1',
  'cavity_l2',
  'cavity_l3',
  'cavity_l4',
  'cavity_l5',
  'cavity_l6',
] as const;

export const MAIN_IRIS_NAMES: readonly ParamName[] = [
  'iris_h01',
  'iris_h12',
  'iris_h23',
  'iris_h34',
  'iris_h45',
  'iris_h56',
] as const;

export const END_IRIS_NAME: ParamName = 'iris_h67';

export interface CrossIrisDef {
  idx: number;
  name: ParamName;
  label: string;
}

export const CROSS_IRIS_DEFS: readonly CrossIrisDef[] = [
  { idx: 1, name: 'iris_h211', label: '2–11' },
  { idx: 2, name: 'iris_h310', label: '3–10' },
  { idx: 3, name: 'iris_h49', label: '4–9' },
  { idx: 4, name: 'iris_h58', label: '5–8' },
] as const;

export const ALL_MAIN_IRIS_NAMES: readonly ParamName[] = [...MAIN_IRIS_NAMES, END_IRIS_NAME] as const;

export const DEFAULT_TOPOLOGY: FilterTopology = {
  kind: 'symmetric_u',
  n_cavities: 12,
  half_cavities: 6,
  cross_couplings: [
    [2, 11],
    [3, 10],
    [4, 9],
    [5, 8],
  ],
  waveguide_w_mm: 19.05,
  waveguide_h_mm: 9.525,
};

export type Vec3 = [number, number, number];

export interface Cavity3DItem {
  id: string;
  paramName: ParamName;
  row: 0 | 1;
  idx: number;
  cavityNumber: number;
  pairedCavityNumber: number;
  titleRu: string;
  position: Vec3;
  size: Vec3;
  shellSize: Vec3;
}

export interface Iris3DItem {
  id: string;
  paramName: ParamName;
  titleRu: string;
  subtitleRu?: string;
  position: Vec3;
  size: Vec3;
}

export interface Port3DItem {
  id: string;
  label: string;
  position: Vec3;
  size: Vec3;
  colorHex: number;
}

export interface FilterLayout3D {
  cavities: Cavity3DItem[];
  mainIrises: Iris3DItem[];
  endIris: Iris3DItem;
  crossIrises: Iris3DItem[];
  ports: [Port3DItem, Port3DItem];
  totalLength: number;
  halfCavities: number;
  nCavities: number;
}

export interface HoveredElementInfo {
  id: string;
  paramName: ParamName;
  titleRu: string;
  subtitleRu?: string;
}

export function visualLength(name: ParamName, params: ParamValues, base: ParamValues, exag: number): number {
  const b = base[name] ?? 0;
  const p = params[name] ?? b;
  return b + (p - b) * exag;
}

/**
 * Единый расчёт геометрии симметричного U-образного волноводного фильтра для 3D-сцены.
 * Поддерживает произвольное чётное число резонаторов 4..20 и произвольный набор перекрёстных связей.
 */
export function computeFilterLayout3D(
  params: ParamValues,
  base: ParamValues,
  exag: number,
  topology?: FilterTopology | null,
): FilterLayout3D {
  const topo = topology ?? DEFAULT_TOPOLOGY;
  const half = Math.max(2, topo.half_cavities);
  const n = half * 2;

  const cavNames = Array.from({ length: half }, (_, i) => `cavity_l${i + 1}`);
  const lengths = cavNames.map((paramName) => Math.max(4, visualLength(paramName, params, base, exag)));
  const totalL = lengths.reduce((acc, v) => acc + v, 0);
  const xStart = -totalL / 2;

  const cavW = Math.max(8, Math.min(28, topo.waveguide_w_mm * (16 / 19.05)));
  const cavH = Math.max(4, Math.min(14, topo.waveguide_h_mm * (8 / 9.525)));
  const wallGap = Math.max(1.8, cavW * 0.1625);
  const zRow0 = -(cavW / 2 + wallGap / 2);
  const zRow1 = +(cavW / 2 + wallGap / 2);

  const centersX: number[] = [];
  const boundsX: number[] = [xStart];
  let curX = xStart;
  for (let i = 0; i < half; i++) {
    const len = lengths[i] ?? 16;
    centersX.push(curX + len / 2);
    curX += len;
    boundsX.push(curX);
  }

  const cavities: Cavity3DItem[] = [];
  for (let row = 0 as 0 | 1; row <= 1; row = (row + 1) as 0 | 1) {
    const zCenter = row === 0 ? zRow0 : zRow1;
    for (let i = 0; i < half; i++) {
      const paramName = cavNames[i] ?? 'cavity_l1';
      const len = lengths[i] ?? 16;
      const cx = centersX[i] ?? 0;
      const cavityNumber = row === 0 ? i + 1 : n - i;
      const pairedCavityNumber = row === 0 ? n - i : i + 1;
      cavities.push({
        id: `cav_${cavityNumber}`,
        paramName,
        row,
        idx: i,
        cavityNumber,
        pairedCavityNumber,
        titleRu: `Резонатор ${cavityNumber} (симметричная пара с ${pairedCavityNumber})`,
        position: [cx, 0, zCenter],
        size: [Math.max(1, len - 0.5), cavH, cavW],
        shellSize: [len, cavH + 1.6, cavW + 1.6],
      });
    }
  }

  const maxAperture = cavW - 0.5;
  const mainIrises: Iris3DItem[] = [];
  for (let idx = 0; idx < half; idx++) {
    const name = idx === 0 ? 'iris_h01' : `iris_h${idx}${idx + 1}`;
    const hVis = Math.max(1.0, Math.min(maxAperture, visualLength(name, params, base, exag)));
    const bx = boundsX[idx] ?? xStart;
    const arm0Title =
      idx === 0
        ? 'Входная диафрагма 0–1 (Порт 1)'
        : `Диафрагма связи ${idx}–${idx + 1}`;
    const arm1Title =
      idx === 0
        ? `Выходная диафрагма ${n}–0 (Порт 2)`
        : `Диафрагма связи ${n - idx}–${n - idx + 1}`;
    mainIrises.push(
      {
        id: `${name}_arm0`,
        paramName: name,
        titleRu: arm0Title,
        subtitleRu: `Верхнее плечо (1–${half})`,
        position: [bx, 0, zRow0],
        size: [1.0, cavH * 0.9, hVis],
      },
      {
        id: `${name}_arm1`,
        paramName: name,
        titleRu: arm1Title,
        subtitleRu: `Нижнее плечо (${n}–${half + 1})`,
        position: [bx, 0, zRow1],
        size: [1.0, cavH * 0.9, hVis],
      },
    );
  }

  const endIrisName = `iris_h${half}${half + 1}`;
  const hEnd = Math.max(1.0, Math.min(maxAperture, visualLength(endIrisName, params, base, exag)));
  const endBoundX = boundsX[half] ?? xStart + totalL;
  const endIris: Iris3DItem = {
    id: endIrisName,
    paramName: endIrisName,
    titleRu: `Торцевая диафрагма поворота ${half}–${half + 1}`,
    subtitleRu: 'U-образный разворот',
    position: [endBoundX - hEnd / 2 - 1, 0, 0],
    size: [hEnd, cavH * 0.9, wallGap + 1.2],
  };

  const crossIrises: Iris3DItem[] = (topo.cross_couplings ?? [])
    .filter((pair) => pair.length === 2 && pair[0] >= 1 && pair[0] < half)
    .map(([a, b]) => {
      const name = `iris_h${a}${b}`;
      const idx = a - 1;
      const hVis = Math.max(1.0, Math.min(maxAperture, visualLength(name, params, base, exag)));
      const cx = centersX[idx] ?? 0;
      return {
        id: name,
        paramName: name,
        titleRu: `Перекрёстное окно связи ${a}–${b}`,
        subtitleRu: 'Формирует нули передачи (TZ)',
        position: [cx, 0, 0],
        size: [hVis, cavH * 0.9, wallGap + 0.6],
      };
    });

  const portW = Math.max(6, cavW * 0.75);
  const ports: [Port3DItem, Port3DItem] = [
    {
      id: 'port_1',
      label: 'Порт 1',
      position: [xStart - 5.5, 0, zRow0],
      size: [10, cavH, portW],
      colorHex: 0x38bdf8,
    },
    {
      id: 'port_2',
      label: 'Порт 2',
      position: [xStart - 5.5, 0, zRow1],
      size: [10, cavH, portW],
      colorHex: 0xa855f7,
    },
  ];

  return {
    cavities,
    mainIrises,
    endIris,
    crossIrises,
    ports,
    totalLength: totalL,
    halfCavities: half,
    nCavities: n,
  };
}
