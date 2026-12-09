import type { ParamName, ParamValues } from '@/api/types';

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

const MAIN_IRIS_LABELS_RU: Record<string, { arm0: string; arm1: string }> = {
  iris_h01: { arm0: 'Входная диафрагма 0–1 (Порт 1)', arm1: 'Выходная диафрагма 12–0 (Порт 2)' },
  iris_h12: { arm0: 'Диафрагма связи 1–2', arm1: 'Диафрагма связи 11–12' },
  iris_h23: { arm0: 'Диафрагма связи 2–3', arm1: 'Диафрагма связи 10–11' },
  iris_h34: { arm0: 'Диафрагма связи 3–4', arm1: 'Диафрагма связи 9–10' },
  iris_h45: { arm0: 'Диафрагма связи 4–5', arm1: 'Диафрагма связи 8–9' },
  iris_h56: { arm0: 'Диафрагма связи 5–6', arm1: 'Диафрагма связи 7–8' },
};

/**
 * Единый расчёт геометрии U-образного 12-резонаторного волноводного фильтра (сечение 8 × 16 мм)
 * для 3D-сцены. Симметричные ветви: 1..6 (ряд 0) и 12..7 (ряд 1).
 */
export function computeFilterLayout3D(params: ParamValues, base: ParamValues, exag: number): FilterLayout3D {
  const lengths = CAVITY_NAMES.map((n) => Math.max(4, visualLength(n, params, base, exag)));
  const totalL = lengths.reduce((acc, v) => acc + v, 0);
  const xStart = -totalL / 2;
  const cavW = 16.0;
  const cavH = 8.0;
  const wallGap = 2.6;
  const zRow0 = -(cavW / 2 + wallGap / 2);
  const zRow1 = +(cavW / 2 + wallGap / 2);

  const centersX: number[] = [];
  const boundsX: number[] = [xStart];
  let curX = xStart;
  for (let i = 0; i < 6; i++) {
    const len = lengths[i] ?? 16;
    centersX.push(curX + len / 2);
    curX += len;
    boundsX.push(curX);
  }

  const cavities: Cavity3DItem[] = [];
  for (let row = 0 as 0 | 1; row <= 1; row = (row + 1) as 0 | 1) {
    const zCenter = row === 0 ? zRow0 : zRow1;
    for (let i = 0; i < 6; i++) {
      const paramName = CAVITY_NAMES[i] ?? 'cavity_l1';
      const len = lengths[i] ?? 16;
      const cx = centersX[i] ?? 0;
      const cavityNumber = row === 0 ? i + 1 : 12 - i;
      const pairedCavityNumber = row === 0 ? 12 - i : i + 1;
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

  const mainIrises: Iris3DItem[] = [];
  MAIN_IRIS_NAMES.forEach((name, idx) => {
    const hVis = Math.max(1.0, Math.min(15.5, visualLength(name, params, base, exag)));
    const bx = boundsX[idx] ?? xStart;
    const labels = MAIN_IRIS_LABELS_RU[name];
    mainIrises.push(
      {
        id: `${name}_arm0`,
        paramName: name,
        titleRu: labels?.arm0 ?? `Диафрагма ${name}`,
        subtitleRu: 'Верхнее плечо (1–6)',
        position: [bx, 0, zRow0],
        size: [1.0, cavH * 0.9, hVis],
      },
      {
        id: `${name}_arm1`,
        paramName: name,
        titleRu: labels?.arm1 ?? `Диафрагма ${name}`,
        subtitleRu: 'Нижнее плечо (12–7)',
        position: [bx, 0, zRow1],
        size: [1.0, cavH * 0.9, hVis],
      },
    );
  });

  const h67 = Math.max(1.0, Math.min(15.5, visualLength(END_IRIS_NAME, params, base, exag)));
  const endBoundX = boundsX[6] ?? xStart + totalL;
  const endIris: Iris3DItem = {
    id: END_IRIS_NAME,
    paramName: END_IRIS_NAME,
    titleRu: 'Торцевая диафрагма поворота 6–7',
    subtitleRu: 'U-образный разворот',
    position: [endBoundX - h67 / 2 - 1, 0, 0],
    size: [h67, cavH * 0.9, wallGap + 1.2],
  };

  const crossIrises: Iris3DItem[] = CROSS_IRIS_DEFS.map(({ idx, name, label }) => {
    const hVis = Math.max(1.0, Math.min(15.5, visualLength(name, params, base, exag)));
    const cx = centersX[idx] ?? 0;
    return {
      id: name,
      paramName: name,
      titleRu: `Перекрёстное окно связи ${label}`,
      subtitleRu: 'Формирует нули передачи (TZ)',
      position: [cx, 0, 0],
      size: [hVis, cavH * 0.9, wallGap + 0.6],
    };
  });

  const ports: [Port3DItem, Port3DItem] = [
    {
      id: 'port_1',
      label: 'Порт 1',
      position: [xStart - 5.5, 0, zRow0],
      size: [10, cavH, 12],
      colorHex: 0x38bdf8,
    },
    {
      id: 'port_2',
      label: 'Порт 2',
      position: [xStart - 5.5, 0, zRow1],
      size: [10, cavH, 12],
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
  };
}
