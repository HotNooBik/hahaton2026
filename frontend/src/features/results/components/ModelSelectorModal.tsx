import { useEffect, useMemo, useState } from 'react';

import type { ModelEntry } from '@/api/types';
import { Badge } from '@/components/ui/Badge';
import { pickFirstBenchmark, verdictBadgeClass } from '@/domain/formatting';

interface ModelSelectorModalProps {
  isOpen: boolean;
  models: ModelEntry[];
  selectedModelId: string | null;
  onSelectModel: (modelId: string) => void;
  onClose: () => void;
}

type ScalarValue = string | number | boolean;
type FieldKind = 'numeric' | 'categorical' | 'text';
type SortDirection = 'asc' | 'desc';

interface DiscoveredField {
  key: string;
  label: string;
  kind: FieldKind;
  options: string[];
  min: number | null;
  max: number | null;
  isExtraOrCustom: boolean;
}

interface ExtractedModelRow {
  model: ModelEntry;
  fields: Record<string, ScalarValue>;
  searchText: string;
}

const NOISE_KEYS = new Set(['version', 'dir_name', 'model_dir', 'description']);
const NO_DROPDOWN_KEYS = new Set(['model_id', 'display_name', 'created_at']);

const KNOWN_LABELS: Record<string, string> = {
  model_id: 'ID модели',
  display_name: 'Название',
  author: 'Автор',
  model_type: 'Тип',
  architecture: 'Архитектура',
  val_r2: 'R²',
  val_magnitude_mae: 'Mag MAE',
  sse_median: 'SSE медиана',
  sse_p95: 'SSE p95',
  sse_max: 'SSE max',
  max_sigma_max: 'max σ_max',
  passband_edge_median_mhz: 'Δполосой (МГц)',
  tz_median_mismatch_mhz: 'ΔTZ (МГц)',
  train_time_sec: 'Обучение (с)',
  n_params: 'Параметры',
  is_best: 'Лучшая',
  is_evaluated: 'Оценена',
  has_history: 'Есть history',
  has_model_card: 'Есть карточка',
  fold: 'Фолд',
  seed: 'Seed',
  created_at: 'Создана',
  'verdict.status': 'Статус',
  'hardware.gpu_name': 'GPU',
  'hardware.cpu_model': 'CPU',
  'benchmark.batch1_ms': 'Инф. b=1 (мс)',
  'benchmark.device': 'Устройство инф.',
};

const CORE_COLUMN_KEYS = new Set([
  'model_id',
  'display_name',
  'author',
  'model_type',
  'architecture',
  'val_r2',
  'val_magnitude_mae',
  'sse_median',
  'sse_p95',
  'max_sigma_max',
  'tz_median_mismatch_mhz',
  'hardware.gpu_name',
  'train_time_sec',
  'benchmark.batch1_ms',
  'verdict.status',
]);

const PREFERRED_FIELD_ORDER = [
  'val_r2',
  'val_magnitude_mae',
  'sse_median',
  'sse_p95',
  'sse_max',
  'max_sigma_max',
  'passband_edge_median_mhz',
  'tz_median_mismatch_mhz',
  'train_time_sec',
  'benchmark.batch1_ms',
  'n_params',
  'display_name',
  'model_id',
  'author',
  'model_type',
  'architecture',
  'verdict.status',
  'hardware.gpu_name',
  'hardware.cpu_model',
  'benchmark.device',
  'fold',
  'seed',
  'is_best',
  'is_evaluated',
  'created_at',
];

function getFieldLabel(key: string): string {
  const known = KNOWN_LABELS[key];
  if (known) return known;
  if (key.startsWith('extra.')) return key.slice(6);
  return key;
}

function isScalar(v: unknown): v is ScalarValue {
  if (typeof v === 'string' || typeof v === 'boolean') return true;
  if (typeof v === 'number') return Number.isFinite(v);
  return false;
}

function extractModelRow(model: ModelEntry): ExtractedModelRow {
  const fields: Record<string, ScalarValue> = {};
  const searchChunks: string[] = [];

  const pushSearch = (val: unknown) => {
    if (val === null || val === undefined) return;
    if (typeof val === 'string' || typeof val === 'number' || typeof val === 'boolean') {
      const s = String(val).trim();
      if (s) searchChunks.push(s.toLowerCase());
    }
  };

  for (const [key, val] of Object.entries(model)) {
    if (NOISE_KEYS.has(key)) {
      if (key === 'description') pushSearch(val);
      continue;
    }
    if (isScalar(val)) {
      fields[key] = val;
      pushSearch(val);
    }
  }

  if (model.verdict?.status !== undefined && model.verdict.status !== null) {
    fields['verdict.status'] = String(model.verdict.status);
    pushSearch(model.verdict.status);
  }
  pushSearch(model.verdict?.reason);

  if (model.hardware?.gpu_name) {
    fields['hardware.gpu_name'] = model.hardware.gpu_name;
    pushSearch(model.hardware.gpu_name);
  }
  if (model.hardware?.cpu_model) {
    fields['hardware.cpu_model'] = model.hardware.cpu_model;
    pushSearch(model.hardware.cpu_model);
  }
  pushSearch(model.hardware?.hostname);

  const bench = pickFirstBenchmark(model);
  if (bench) {
    if (Number.isFinite(bench.batch1_ms)) {
      fields['benchmark.batch1_ms'] = bench.batch1_ms;
      pushSearch(bench.batch1_ms);
    }
    if (bench.device) {
      fields['benchmark.device'] = bench.device;
      pushSearch(bench.device);
    }
  }

  if (model.extra && typeof model.extra === 'object') {
    for (const [ek, ev] of Object.entries(model.extra)) {
      if (isScalar(ev)) {
        fields[`extra.${ek}`] = ev;
        pushSearch(ek);
        pushSearch(ev);
      } else if (ev !== null && ev !== undefined) {
        pushSearch(JSON.stringify(ev));
      }
    }
  }

  return {
    model,
    fields,
    searchText: searchChunks.join(' '),
  };
}

function formatOptionText(raw: string): string {
  if (raw === 'true') return 'Да';
  if (raw === 'false') return 'Нет';
  return raw;
}

function formatCellScalar(val: ScalarValue | undefined, key: string): string {
  if (val === undefined) return '—';
  if (typeof val === 'boolean') return val ? 'Да' : 'Нет';
  if (typeof val === 'number') {
    if (key === 'val_r2') return val.toFixed(6);
    if (key === 'val_magnitude_mae') return val.toFixed(5);
    if (key === 'max_sigma_max') return val.toFixed(4);
    if (key === 'benchmark.batch1_ms') return val.toFixed(3);
    if (key === 'sse_median' || key === 'sse_p95' || key === 'sse_max' || key === 'tz_median_mismatch_mhz') {
      return val.toFixed(2);
    }
    if (key === 'train_time_sec') return val.toFixed(1);
    if (Number.isInteger(val)) return String(val);
    return Number(val.toPrecision(5)).toString();
  }
  return val || '—';
}

function defaultSortDirForField(key: string): SortDirection {
  if (key === 'val_r2' || key === 'is_best') return 'desc';
  return 'asc';
}

const HIDDEN_EXTRA_COLUMNS = new Set([
  'hardware.cpu_model',
  'benchmark.device',
  'has_history',
  'has_model_card',
  'is_best',
  'is_evaluated',
]);

function FilterFunnelIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3" />
    </svg>
  );
}

export function ModelSelectorModal({
  isOpen,
  models,
  selectedModelId,
  onSelectModel,
  onClose,
}: ModelSelectorModalProps) {
  const [searchText, setSearchText] = useState('');
  const [catFilters, setCatFilters] = useState<Record<string, string>>({});
  const [numFilters, setNumFilters] = useState<Record<string, { min: string; max: string }>>({});
  const [showFilters, setShowFilters] = useState(false);
  const [showNumericPanel, setShowNumericPanel] = useState(false);
  const [sortBy, setSortBy] = useState<string>('val_r2');
  const [sortDir, setSortDir] = useState<SortDirection>('desc');

  useEffect(() => {
    if (!isOpen) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  const { rows, discoveredFields, categoricalFields, numericFields, customColumnFields } = useMemo(() => {
    const extracted = models.map(extractModelRow);
    const keySet = new Set<string>();
    for (const row of extracted) {
      for (const k of Object.keys(row.fields)) {
        keySet.add(k);
      }
    }

    const orderedKeys = Array.from(keySet).sort((a, b) => {
      const ia = PREFERRED_FIELD_ORDER.indexOf(a);
      const ib = PREFERRED_FIELD_ORDER.indexOf(b);
      if (ia !== -1 && ib !== -1) return ia - ib;
      if (ia !== -1) return -1;
      if (ib !== -1) return 1;
      return a.localeCompare(b, 'ru');
    });

    const fieldsList: DiscoveredField[] = [];
    for (const key of orderedKeys) {
      const vals: ScalarValue[] = [];
      for (const row of extracted) {
        const v = row.fields[key];
        if (v !== undefined) vals.push(v);
      }
      if (vals.length === 0) continue;

      const allNumeric = vals.every((v) => typeof v === 'number');
      if (allNumeric) {
        const nums = vals as number[];
        let min = nums[0] ?? 0;
        let max = nums[0] ?? 0;
        for (const n of nums) {
          if (n < min) min = n;
          if (n > max) max = n;
        }
        fieldsList.push({
          key,
          label: getFieldLabel(key),
          kind: 'numeric',
          options: [],
          min,
          max,
          isExtraOrCustom: key.startsWith('extra.') || !KNOWN_LABELS[key],
        });
      } else {
        const distinct = Array.from(new Set(vals.map((v) => String(v)))).filter((s) => s.length > 0);
        distinct.sort((a, b) => a.localeCompare(b, 'ru'));
        const isCategorical = distinct.length >= 2 && !NO_DROPDOWN_KEYS.has(key);
        fieldsList.push({
          key,
          label: getFieldLabel(key),
          kind: isCategorical ? 'categorical' : 'text',
          options: distinct,
          min: null,
          max: null,
          isExtraOrCustom: key.startsWith('extra.') || !KNOWN_LABELS[key],
        });
      }
    }

    const catFields = fieldsList.filter((f) => f.kind === 'categorical');
    const numFields = fieldsList.filter((f) => f.kind === 'numeric');
    const customCols = fieldsList.filter(
      (f) => !CORE_COLUMN_KEYS.has(f.key) && !HIDDEN_EXTRA_COLUMNS.has(f.key),
    );

    return {
      rows: extracted,
      discoveredFields: fieldsList,
      categoricalFields: catFields,
      numericFields: numFields,
      customColumnFields: customCols,
    };
  }, [models]);

  const effectiveSortBy = useMemo(() => {
    if (discoveredFields.some((f) => f.key === sortBy)) return sortBy;
    return discoveredFields[0]?.key ?? 'model_id';
  }, [sortBy, discoveredFields]);

  const filteredAndSortedRows = useMemo(() => {
    const q = searchText.trim().toLowerCase();

    const parsedNumericBounds = new Map<string, { min: number | null; max: number | null }>();
    for (const [k, range] of Object.entries(numFilters)) {
      const minStr = range.min.trim();
      const maxStr = range.max.trim();
      const minVal = minStr !== '' && Number.isFinite(Number(minStr)) ? Number(minStr) : null;
      const maxVal = maxStr !== '' && Number.isFinite(Number(maxStr)) ? Number(maxStr) : null;
      if (minVal !== null || maxVal !== null) {
        parsedNumericBounds.set(k, { min: minVal, max: maxVal });
      }
    }

    const filtered = rows.filter((row) => {
      if (q && !row.searchText.includes(q)) return false;

      for (const [key, expected] of Object.entries(catFilters)) {
        if (!expected) continue;
        const actual = row.fields[key];
        if (actual === undefined || String(actual) !== expected) return false;
      }

      for (const [key, bounds] of parsedNumericBounds.entries()) {
        const val = row.fields[key];
        if (typeof val !== 'number') return false;
        if (bounds.min !== null && val < bounds.min) return false;
        if (bounds.max !== null && val > bounds.max) return false;
      }

      return true;
    });

    const sortFieldMeta = discoveredFields.find((f) => f.key === effectiveSortBy);
    const isNumericSort = sortFieldMeta?.kind === 'numeric';

    const sorted = [...filtered].sort((a, b) => {
      const va = a.fields[effectiveSortBy];
      const vb = b.fields[effectiveSortBy];

      if (va === undefined && vb === undefined) return a.model.model_id.localeCompare(b.model.model_id);
      if (va === undefined) return 1;
      if (vb === undefined) return -1;

      let cmp: number;
      if (isNumericSort && typeof va === 'number' && typeof vb === 'number') {
        cmp = va - vb;
      } else if (typeof va === 'boolean' && typeof vb === 'boolean') {
        cmp = Number(va) - Number(vb);
      } else {
        cmp = String(va).localeCompare(String(vb), 'ru', { numeric: true, sensitivity: 'base' });
      }

      if (cmp !== 0) return sortDir === 'asc' ? cmp : -cmp;
      return a.model.model_id.localeCompare(b.model.model_id);
    });

    return sorted;
  }, [rows, searchText, catFilters, numFilters, discoveredFields, effectiveSortBy, sortDir]);

  const activeCatCount = useMemo(
    () => Object.values(catFilters).filter((v) => v !== '').length,
    [catFilters],
  );

  const activeNumericCount = useMemo(() => {
    let count = 0;
    for (const r of Object.values(numFilters)) {
      if (r.min.trim() !== '' || r.max.trim() !== '') count++;
    }
    return count;
  }, [numFilters]);

  const activeDrawerFilterCount = activeCatCount + activeNumericCount;
  const hasActiveFilters = searchText.trim() !== '' || activeDrawerFilterCount > 0;

  const handleResetFilters = () => {
    setSearchText('');
    setCatFilters({});
    setNumFilters({});
  };

  const handleHeaderSort = (key: string) => {
    if (effectiveSortBy === key) {
      setSortDir((prev) => (prev === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortBy(key);
      setSortDir(defaultSortDirForField(key));
    }
  };

  const renderSortIcon = (key: string) => {
    if (effectiveSortBy !== key) return null;
    return <span className="sort-indicator">{sortDir === 'asc' ? '▲' : '▼'}</span>;
  };

  if (!isOpen) return null;

  return (
    <div
      className="results-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Выбор модели"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="results-modal results-modal-selector">
        <div className="results-modal-header">
          <div>
            <h2 className="results-modal-title">Выбор модели</h2>
            <div className="results-modal-subtitle">
              Показано {filteredAndSortedRows.length} из {models.length} · Клик по колонке сортирует, по строке — выбирает модель
            </div>
          </div>
          <button type="button" className="btn btn-sm" onClick={onClose}>
            ✕ Закрыть
          </button>
        </div>

        <div className="results-modal-body">
          <div className="selector-toolbar">
            <div className="selector-search-row">
              <div className="selector-search-wrap">
                <input
                  type="text"
                  value={searchText}
                  placeholder="Поиск по названию, ID, автору, описанию…"
                  onChange={(e) => setSearchText(e.target.value)}
                />
              </div>

              <button
                type="button"
                className={`filter-icon-btn${showFilters ? ' active' : ''}${activeDrawerFilterCount > 0 ? ' has-active' : ''}`}
                aria-label="Фильтры моделей"
                aria-expanded={showFilters}
                title="Фильтры"
                onClick={() => setShowFilters((v) => !v)}
              >
                <FilterFunnelIcon />
                {activeDrawerFilterCount > 0 ? (
                  <span className="filter-icon-badge mono">{activeDrawerFilterCount}</span>
                ) : null}
              </button>

              {hasActiveFilters ? (
                <button type="button" className="btn btn-sm" onClick={handleResetFilters}>
                  Сбросить
                </button>
              ) : null}
            </div>
          </div>

          {showFilters ? (
            <div className="selector-filters-drawer">
              {categoricalFields.length > 0 ? (
                <div className="selector-categorical-row">
                  {categoricalFields.map((f) => (
                    <label key={f.key} className="selector-field">
                      <span className="selector-field-label">{f.label}</span>
                      <select
                        value={catFilters[f.key] ?? ''}
                        onChange={(e) => setCatFilters((prev) => ({ ...prev, [f.key]: e.target.value }))}
                      >
                        <option value="">Все</option>
                        {f.options.map((opt) => (
                          <option key={opt} value={opt}>
                            {formatOptionText(opt)}
                          </option>
                        ))}
                      </select>
                    </label>
                  ))}
                </div>
              ) : null}

              {numericFields.length > 0 ? (
                <div className="selector-numeric-section">
                  <button
                    type="button"
                    className={`selector-subtoggle${showNumericPanel ? ' is-open' : ''}`}
                    aria-expanded={showNumericPanel}
                    onClick={() => setShowNumericPanel((v) => !v)}
                  >
                    <span className="selector-subtoggle-arrow" aria-hidden="true">
                      {showNumericPanel ? '▾' : '▸'}
                    </span>
                    <span>Числовые фильтры</span>
                    {activeNumericCount > 0 ? (
                      <span className="filter-icon-badge mono">{activeNumericCount}</span>
                    ) : null}
                  </button>

                  {showNumericPanel ? (
                    <div className="selector-numeric-panel">
                      <div className="selector-numeric-grid">
                        {numericFields.map((f) => {
                          const current = numFilters[f.key] ?? { min: '', max: '' };
                          const minHint = f.min !== null ? formatCellScalar(f.min, f.key) : 'min';
                          const maxHint = f.max !== null ? formatCellScalar(f.max, f.key) : 'max';
                          return (
                            <div key={f.key} className="selector-range-field">
                              <span className="selector-field-label">{f.label}</span>
                              <div className="selector-range-inputs">
                                <input
                                  type="number"
                                  step="any"
                                  placeholder={`от ${minHint}`}
                                  value={current.min}
                                  onChange={(e) =>
                                    setNumFilters((prev) => ({
                                      ...prev,
                                      [f.key]: { min: e.target.value, max: prev[f.key]?.max ?? '' },
                                    }))
                                  }
                                />
                                <input
                                  type="number"
                                  step="any"
                                  placeholder={`до ${maxHint}`}
                                  value={current.max}
                                  onChange={(e) =>
                                    setNumFilters((prev) => ({
                                      ...prev,
                                      [f.key]: { min: prev[f.key]?.min ?? '', max: e.target.value },
                                    }))
                                  }
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  ) : null}
                </div>
              ) : null}
            </div>
          ) : null}

          <div className="table-scroll selector-table-wrap">
            <table>
              <thead>
                <tr>
                  <th
                    className={`sortable-th${effectiveSortBy === 'model_id' ? ' is-sorted' : ''}`}
                    onClick={() => handleHeaderSort('model_id')}
                  >
                    Модель (ID){renderSortIcon('model_id')}
                  </th>
                  <th
                    className={`sortable-th${effectiveSortBy === 'author' ? ' is-sorted' : ''}`}
                    onClick={() => handleHeaderSort('author')}
                  >
                    Автор{renderSortIcon('author')}
                  </th>
                  <th
                    className={`sortable-th${effectiveSortBy === 'model_type' ? ' is-sorted' : ''}`}
                    onClick={() => handleHeaderSort('model_type')}
                  >
                    Тип{renderSortIcon('model_type')}
                  </th>
                  <th
                    className={`sortable-th${effectiveSortBy === 'architecture' ? ' is-sorted' : ''}`}
                    onClick={() => handleHeaderSort('architecture')}
                  >
                    Архитектура{renderSortIcon('architecture')}
                  </th>
                  <th
                    className={`sortable-th${effectiveSortBy === 'val_r2' ? ' is-sorted' : ''}`}
                    onClick={() => handleHeaderSort('val_r2')}
                  >
                    R²{renderSortIcon('val_r2')}
                  </th>
                  <th
                    className={`sortable-th${effectiveSortBy === 'val_magnitude_mae' ? ' is-sorted' : ''}`}
                    onClick={() => handleHeaderSort('val_magnitude_mae')}
                  >
                    Mag MAE{renderSortIcon('val_magnitude_mae')}
                  </th>
                  <th
                    className={`sortable-th${effectiveSortBy === 'sse_median' ? ' is-sorted' : ''}`}
                    onClick={() => handleHeaderSort('sse_median')}
                  >
                    SSE мед.{renderSortIcon('sse_median')}
                  </th>
                  <th
                    className={`sortable-th${effectiveSortBy === 'sse_p95' ? ' is-sorted' : ''}`}
                    onClick={() => handleHeaderSort('sse_p95')}
                  >
                    SSE p95{renderSortIcon('sse_p95')}
                  </th>
                  <th
                    className={`sortable-th${effectiveSortBy === 'max_sigma_max' ? ' is-sorted' : ''}`}
                    onClick={() => handleHeaderSort('max_sigma_max')}
                  >
                    max σ_max{renderSortIcon('max_sigma_max')}
                  </th>
                  <th
                    className={`sortable-th${effectiveSortBy === 'tz_median_mismatch_mhz' ? ' is-sorted' : ''}`}
                    onClick={() => handleHeaderSort('tz_median_mismatch_mhz')}
                  >
                    ΔTZ (МГц){renderSortIcon('tz_median_mismatch_mhz')}
                  </th>
                  <th
                    className={`sortable-th${effectiveSortBy === 'hardware.gpu_name' ? ' is-sorted' : ''}`}
                    onClick={() => handleHeaderSort('hardware.gpu_name')}
                  >
                    Устройство{renderSortIcon('hardware.gpu_name')}
                  </th>
                  <th
                    className={`sortable-th${effectiveSortBy === 'train_time_sec' ? ' is-sorted' : ''}`}
                    onClick={() => handleHeaderSort('train_time_sec')}
                  >
                    Обуч. (с){renderSortIcon('train_time_sec')}
                  </th>
                  <th
                    className={`sortable-th${effectiveSortBy === 'benchmark.batch1_ms' ? ' is-sorted' : ''}`}
                    onClick={() => handleHeaderSort('benchmark.batch1_ms')}
                  >
                    Инф. b=1 (мс){renderSortIcon('benchmark.batch1_ms')}
                  </th>
                  <th
                    className={`sortable-th${effectiveSortBy === 'verdict.status' ? ' is-sorted' : ''}`}
                    onClick={() => handleHeaderSort('verdict.status')}
                  >
                    Статус{renderSortIcon('verdict.status')}
                  </th>
                  {customColumnFields.map((col) => (
                    <th
                      key={col.key}
                      className={`sortable-th${effectiveSortBy === col.key ? ' is-sorted' : ''}`}
                      onClick={() => handleHeaderSort(col.key)}
                    >
                      {col.label}
                      {renderSortIcon(col.key)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {filteredAndSortedRows.length === 0 ? (
                  <tr>
                    <td colSpan={14 + customColumnFields.length} className="muted" style={{ textAlign: 'center', padding: 24 }}>
                      Ни одна модель не соответствует заданным фильтрам
                    </td>
                  </tr>
                ) : (
                  filteredAndSortedRows.map(({ model: m, fields }) => {
                    const isSelected = m.model_id === selectedModelId;
                    const bench = pickFirstBenchmark(m);
                    const status = m.verdict?.status ?? 'PENDING';
                    return (
                      <tr
                        key={m.model_id}
                        className={`clickable${isSelected ? ' selected-row' : ''}`}
                        onClick={() => {
                          onSelectModel(m.model_id);
                          onClose();
                        }}
                      >
                        <td className="mono">
                          <b>{m.model_id}</b>
                          {m.is_best ? ' ★' : ''}
                          {m.display_name && m.display_name !== m.model_id ? (
                            <div className="muted" style={{ fontSize: 11 }}>
                              {m.display_name}
                            </div>
                          ) : null}
                        </td>
                        <td>{m.author}</td>
                        <td>
                          <Badge>{m.model_type}</Badge>
                        </td>
                        <td className="mono" style={{ fontSize: 11.5 }}>
                          {m.architecture}
                        </td>
                        <td className="mono">
                          <b>{formatCellScalar(fields['val_r2'], 'val_r2')}</b>
                        </td>
                        <td className="mono">
                          <b>{formatCellScalar(fields['val_magnitude_mae'], 'val_magnitude_mae')}</b>
                        </td>
                        <td className="mono">{formatCellScalar(fields['sse_median'], 'sse_median')}</td>
                        <td className="mono">{formatCellScalar(fields['sse_p95'], 'sse_p95')}</td>
                        <td className="mono">{formatCellScalar(fields['max_sigma_max'], 'max_sigma_max')}</td>
                        <td className="mono">
                          {formatCellScalar(fields['tz_median_mismatch_mhz'], 'tz_median_mismatch_mhz')}
                        </td>
                        <td className="mono" style={{ fontSize: 11 }}>
                          {m.hardware?.gpu_name || m.hardware?.cpu_model || 'CPU'}
                        </td>
                        <td className="mono">{formatCellScalar(fields['train_time_sec'], 'train_time_sec')}</td>
                        <td className="mono">{bench ? `${bench.batch1_ms.toFixed(3)} (${bench.device})` : '—'}</td>
                        <td>
                          <Badge className={verdictBadgeClass(status)}>{status}</Badge>
                        </td>
                        {customColumnFields.map((col) => (
                          <td key={col.key} className="mono">
                            {formatCellScalar(fields[col.key], col.key)}
                          </td>
                        ))}
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
