import type { FilterSpec, HardwareInfo, InferenceBenchmark, ModelEntry } from '@/api/types';

export function formatDeltaUm(deltaMm: number, decimals = 1): string {
  const dUm = deltaMm * 1000.0;
  const sign = dUm >= 0 ? '+' : '';
  return `${sign}${dUm.toFixed(decimals)} мкм`;
}

export function deltaColorHex(deltaMm: number): number {
  if (Math.abs(deltaMm) < 1e-4) return 0x64748b;
  return deltaMm > 0 ? 0xf43f5e : 0x38bdf8;
}

export function deltaCssColor(deltaMm: number): string {
  if (Math.abs(deltaMm) < 1e-4) return '#94a3b8';
  return deltaMm > 0 ? '#fb7185' : '#38bdf8';
}

export function deltaCssClass(deltaMm: number): 'delta-zero' | 'delta-pos' | 'delta-neg' {
  const dUm = deltaMm * 1000.0;
  if (Math.abs(dUm) < 0.05) return 'delta-zero';
  return dUm > 0 ? 'delta-pos' : 'delta-neg';
}

export function verdictBadgeClass(
  status: string | undefined,
): 'badge-go' | 'badge-debug' | 'badge-nogo' | 'badge-predicted' {
  if (status === 'GO') return 'badge-go';
  if (status === 'PREDICTED') return 'badge-predicted';
  if (status === 'DEBUG' || status === 'PENDING') return 'badge-debug';
  return 'badge-nogo';
}

export function pickFirstBenchmark(model: ModelEntry | undefined | null): InferenceBenchmark | null {
  if (!model?.inference_benchmarks) return null;
  const keys = Object.keys(model.inference_benchmarks);
  const firstKey = keys[0];
  if (!firstKey) return null;
  return model.inference_benchmarks[firstKey] ?? null;
}

export function formatHardwareLabel(hw: HardwareInfo | undefined): string {
  if (!hw) return 'CPU';
  if (hw.gpu_name && hw.gpu_name !== 'CPU only') return hw.gpu_name;
  return hw.cpu_model || 'CPU';
}

export function formatFilterHeaderSubtitle(filterSpec: FilterSpec | undefined | null): string {
  if (!filterSpec) return 'Загрузка конфигурации фильтра…';
  return `${filterSpec.f_min_ghz.toFixed(3)}–${filterSpec.f_max_ghz.toFixed(3)} ГГц (${filterSpec.n_frequencies} т., f₀ = ${filterSpec.target_freq_ghz.toFixed(2)} ГГц) · ${filterSpec.n_parameters} геом. параметров`;
}

export function formatModelOptionLabel(model: ModelEntry): string {
  const r2 = model.val_r2 !== null && model.val_r2 !== undefined ? `R²=${model.val_r2.toFixed(4)}` : 'pending';
  return `${model.display_name} (${model.author} · ${r2})${model.is_best ? ' ★' : ''}`;
}

/**
 * Преобразует `\[...\]` -> `$$...$$` и `\(...\)` -> `$...$` строго вне fenced code blocks и inline-кода,
 * чтобы `remark-math` корректно рендерил LaTeX-формулы любого формата в MODEL_CARD.md.
 */
export function normalizeMathDelimiters(md: string): string {
  const lines = md.replace(/\r\n?/g, '\n').split('\n');
  const out: string[] = [];
  let inFence = false;
  let fenceChar = '';

  const convertInlineOutsideBackticks = (line: string): string => {
    const parts = line.split(/(`+[^`]*?`+)/g);
    return parts
      .map((part, idx) => {
        if (idx % 2 === 1) return part;
        return part
          .replace(/\\\[([\s\S]*?)\\\]/g, (_, tex: string) => `$$${tex}$$`)
          .replace(/\\\(([\s\S]*?)\\\)/g, (_, tex: string) => `$${tex}$`);
      })
      .join('');
  };

  for (const line of lines) {
    const fenceMatch = line.match(/^\s*(```+|~~~+)/);
    if (fenceMatch && fenceMatch[1]) {
      const marker = fenceMatch[1][0] ?? '`';
      if (!inFence) {
        inFence = true;
        fenceChar = marker;
      } else if (marker === fenceChar) {
        inFence = false;
        fenceChar = '';
      }
      out.push(line);
      continue;
    }

    if (inFence) {
      out.push(line);
      continue;
    }

    const trimmed = line.trim();
    if (trimmed === '\\[') {
      out.push('$$');
      continue;
    }
    if (trimmed === '\\]') {
      out.push('$$');
      continue;
    }
    out.push(convertInlineOutsideBackticks(line));
  }

  return out.join('\n');
}
