import type uPlot from 'uplot';

export const CHART_COLORS = {
  bg: '#070d19',
  grid: '#1e293b',
  axisText: '#94a3b8',
  axisBorder: '#334155',
  s21: '#38bdf8',
  s11: '#f43f5e',
  s22: '#a855f7',
  tz: '#f59e0b',
  compareS21: '#f59e0b',
  compareS11: '#fb7185',
  compareS22: '#d8b4fe',
  f0Line: '#94a3b8',
} as const;

export function baseAxisStyle(): Pick<uPlot.Axis, 'stroke' | 'grid' | 'ticks' | 'font'> {
  return {
    stroke: CHART_COLORS.axisText,
    grid: { stroke: CHART_COLORS.grid, width: 1 },
    ticks: { stroke: CHART_COLORS.axisBorder, width: 1 },
    font: '11px ui-monospace, SFMono-Regular, Menlo, monospace',
  };
}

export function createNumericXScale(min?: number, max?: number): uPlot.Scale {
  return {
    time: false,
    ...(min !== undefined && max !== undefined ? { min, max } : {}),
  };
}

export function createStaticYScale(min: number, max: number): uPlot.Scale {
  return {
    auto: false,
    range: () => [min, max],
  };
}
