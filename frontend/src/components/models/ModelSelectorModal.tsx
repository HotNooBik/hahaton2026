import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

import type { ModelEntry } from '@/api/types';
import { Badge } from '@/components/ui/Badge';
import { pickFirstBenchmark, verdictBadgeClass } from '@/domain/formatting';

import './modelSelectorModal.css';

interface ModelSelectorModalProps {
  isOpen: boolean;
  title?: string;
  models: ModelEntry[];
  selectedModelId: string | null;
  primaryModelId?: string | null;
  allowClear?: boolean;
  clearLabel?: string;
  onSelectModel: (modelId: string) => void;
  onClear?: () => void;
  onToggleFavorite: (modelId: string | null) => void;
  isUpdatingFavorite?: boolean;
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
  is_favorite: 'Избранная',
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

const KNOWN_DESCRIPTIONS: Record<string, string> = {
  author: 'Автор или команда, обучившая данную суррогатную модель.',
  model_type: 'Семейство модели: neural (нейросеть), hybrid (физика + ML), classical и др.',
  architecture: 'Архитектура модели, состав блоков, число слоёв или метод разложения.',
  val_r2: 'Комплексный коэффициент детерминации R² по S-параметрам на fold_0 val (ближе к 1 — точнее).',
  val_magnitude_mae: 'Средняя абсолютная ошибка по модулю |S| на fold_0 val (меньше — лучше).',
  sse_median: 'Медиана суммы квадратов ошибок (SSE) по всем точкам S-параметров на валидации.',
  sse_p95: '95-й перцентиль SSE — отражает точность предсказания на сложных примерах фильтра.',
  sse_max: 'Максимальный SSE среди всех примеров валидационной выборки.',
  max_sigma_max: 'Наибольшее сингулярное число σ_max предсказанной матрицы S (проверка пассивности ≤ 1.005).',
  passband_edge_median_mhz: 'Медианная ошибка по частоте границ полосы пропускания (−20 дБ), МГц.',
  tz_median_mismatch_mhz: 'Медианный сдвиг частот нулей передачи (TZ) относительно EM-расчёта, МГц.',
  'hardware.gpu_name': 'GPU или CPU, на котором выполнялось обучение модели.',
  train_time_sec: 'Суммарная длительность обучения модели, сек.',
  'benchmark.batch1_ms': 'Время одиночного инференса (batch=1) и вычислительное устройство.',
  'verdict.status': 'Итоговый статус прохождения проверок (GO, DEBUG, NO-GO, PENDING).',
  n_params: 'Общее число обучаемых параметров или коэффициентов модели.',
  fold: 'Фолд кросс-валидации, на котором выполнена оценка.',
  seed: 'Фиксированный random seed обучения.',
  created_at: 'Дата и время регистрации или обучения модели.',
};

function getFieldDescription(key: string): string {
  const known = KNOWN_DESCRIPTIONS[key];
  if (known) return known;
  if (key.startsWith('extra.')) {
    return `Дополнительное поле «${key.slice(6)}» из метаданных train_meta.json (extra).`;
  }
  return `Пользовательское поле метаданных модели (${key}).`;
}

const HIDDEN_COLS_STORAGE_KEY = 'model_selector_hidden_cols';

function readHiddenCols(): string[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(HIDDEN_COLS_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return parsed.filter((x): x is string => typeof x === 'string');
    }
  } catch {
    // ignore storage errors
  }
  return [];
}

function writeHiddenCols(cols: string[]): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(HIDDEN_COLS_STORAGE_KEY, JSON.stringify(cols));
  } catch {
    // ignore storage errors
  }
}

interface TableColumnDef {
  key: string;
  headerLabel: string;
  label: string;
  description: string;
  rangeHint?: string;
  renderCell: (row: ExtractedModelRow) => ReactNode;
}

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
  if (key === 'val_r2' || key === 'is_best' || key === 'is_favorite') return 'desc';
  return 'asc';
}

const HIDDEN_EXTRA_COLUMNS = new Set([
  'hardware.cpu_model',
  'benchmark.device',
  'has_history',
  'has_model_card',
  'is_best',
  'is_favorite',
  'is_evaluated',
]);

function FilterFunnelIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3" />
    </svg>
  );
}

function ColumnsIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <rect x="3" y="4" width="18" height="16" rx="2" />
      <line x1="9" y1="4" x2="9" y2="20" />
      <line x1="15" y1="4" x2="15" y2="20" />
    </svg>
  );
}

function StarIcon({ filled }: { filled: boolean }) {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill={filled ? 'currentColor' : 'none'}
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2" />
    </svg>
  );
}

export function ModelSelectorModal({
  isOpen,
  title = 'Выбор модели',
  models,
  selectedModelId,
  primaryModelId = null,
  allowClear = false,
  clearLabel = 'Без сравнения',
  onSelectModel,
  onClear,
  onToggleFavorite,
  isUpdatingFavorite = false,
  onClose,
}: ModelSelectorModalProps) {
  const [searchText, setSearchText] = useState('');
  const [catFilters, setCatFilters] = useState<Record<string, string>>({});
  const [numFilters, setNumFilters] = useState<Record<string, { min: string; max: string }>>({});
  const [showFilters, setShowFilters] = useState(false);
  const [showColumnsPanel, setShowColumnsPanel] = useState(false);
  const [hoveredColKey, setHoveredColKey] = useState<string | null>(null);
  const [hiddenCols, setHiddenCols] = useState<string[]>(readHiddenCols);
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

  const allColumns = useMemo<TableColumnDef[]>(() => {
    const fieldMetaMap = new Map(discoveredFields.map((f) => [f.key, f]));
    const rangeHintFor = (key: string): string | undefined => {
      const meta = fieldMetaMap.get(key);
      if (meta && meta.kind === 'numeric' && meta.min !== null && meta.max !== null) {
        return `${formatCellScalar(meta.min, key)} … ${formatCellScalar(meta.max, key)}`;
      }
      return undefined;
    };

    const coreDefs: TableColumnDef[] = [
      {
        key: 'author',
        headerLabel: 'Автор',
        label: 'Автор',
        description: getFieldDescription('author'),
        renderCell: ({ model: m }) => m.author,
      },
      {
        key: 'model_type',
        headerLabel: 'Тип',
        label: 'Тип',
        description: getFieldDescription('model_type'),
        renderCell: ({ model: m }) => <Badge>{m.model_type}</Badge>,
      },
      {
        key: 'architecture',
        headerLabel: 'Архитектура',
        label: 'Архитектура',
        description: getFieldDescription('architecture'),
        renderCell: ({ model: m }) => (
          <span className="mono" style={{ fontSize: 11.5 }}>
            {m.architecture}
          </span>
        ),
      },
      {
        key: 'val_r2',
        headerLabel: 'R²',
        label: 'R²',
        description: getFieldDescription('val_r2'),
        rangeHint: rangeHintFor('val_r2'),
        renderCell: ({ fields }) => <b className="mono">{formatCellScalar(fields['val_r2'], 'val_r2')}</b>,
      },
      {
        key: 'val_magnitude_mae',
        headerLabel: 'Mag MAE',
        label: 'Mag MAE',
        description: getFieldDescription('val_magnitude_mae'),
        rangeHint: rangeHintFor('val_magnitude_mae'),
        renderCell: ({ fields }) => (
          <b className="mono">{formatCellScalar(fields['val_magnitude_mae'], 'val_magnitude_mae')}</b>
        ),
      },
      {
        key: 'sse_median',
        headerLabel: 'SSE мед.',
        label: 'SSE медиана',
        description: getFieldDescription('sse_median'),
        rangeHint: rangeHintFor('sse_median'),
        renderCell: ({ fields }) => (
          <span className="mono">{formatCellScalar(fields['sse_median'], 'sse_median')}</span>
        ),
      },
      {
        key: 'sse_p95',
        headerLabel: 'SSE p95',
        label: 'SSE p95',
        description: getFieldDescription('sse_p95'),
        rangeHint: rangeHintFor('sse_p95'),
        renderCell: ({ fields }) => (
          <span className="mono">{formatCellScalar(fields['sse_p95'], 'sse_p95')}</span>
        ),
      },
      {
        key: 'max_sigma_max',
        headerLabel: 'max σ_max',
        label: 'max σ_max',
        description: getFieldDescription('max_sigma_max'),
        rangeHint: rangeHintFor('max_sigma_max'),
        renderCell: ({ fields }) => (
          <span className="mono">{formatCellScalar(fields['max_sigma_max'], 'max_sigma_max')}</span>
        ),
      },
      {
        key: 'tz_median_mismatch_mhz',
        headerLabel: 'ΔTZ (МГц)',
        label: 'ΔTZ (МГц)',
        description: getFieldDescription('tz_median_mismatch_mhz'),
        rangeHint: rangeHintFor('tz_median_mismatch_mhz'),
        renderCell: ({ fields }) => (
          <span className="mono">
            {formatCellScalar(fields['tz_median_mismatch_mhz'], 'tz_median_mismatch_mhz')}
          </span>
        ),
      },
      {
        key: 'hardware.gpu_name',
        headerLabel: 'Устройство',
        label: 'Устройство (GPU/CPU)',
        description: getFieldDescription('hardware.gpu_name'),
        renderCell: ({ model: m }) => (
          <span className="mono" style={{ fontSize: 11 }}>
            {m.hardware?.gpu_name || m.hardware?.cpu_model || 'CPU'}
          </span>
        ),
      },
      {
        key: 'train_time_sec',
        headerLabel: 'Обуч. (с)',
        label: 'Обучение (с)',
        description: getFieldDescription('train_time_sec'),
        rangeHint: rangeHintFor('train_time_sec'),
        renderCell: ({ fields }) => (
          <span className="mono">{formatCellScalar(fields['train_time_sec'], 'train_time_sec')}</span>
        ),
      },
      {
        key: 'benchmark.batch1_ms',
        headerLabel: 'Инф. b=1 (мс)',
        label: 'Инф. b=1 (мс)',
        description: getFieldDescription('benchmark.batch1_ms'),
        rangeHint: rangeHintFor('benchmark.batch1_ms'),
        renderCell: ({ model: m }) => {
          const bench = pickFirstBenchmark(m);
          return (
            <span className="mono">
              {bench ? `${bench.batch1_ms.toFixed(3)} (${bench.device})` : '—'}
            </span>
          );
        },
      },
      {
        key: 'verdict.status',
        headerLabel: 'Статус',
        label: 'Статус',
        description: getFieldDescription('verdict.status'),
        renderCell: ({ model: m }) => {
          const status = m.verdict?.status ?? 'PENDING';
          return <Badge className={verdictBadgeClass(status)}>{status}</Badge>;
        },
      },
    ];

    const customDefs: TableColumnDef[] = customColumnFields.map((col) => ({
      key: col.key,
      headerLabel: col.label,
      label: col.label,
      description: getFieldDescription(col.key),
      rangeHint: rangeHintFor(col.key),
      renderCell: ({ fields }) => (
        <span className="mono">{formatCellScalar(fields[col.key], col.key)}</span>
      ),
    }));

    return [...coreDefs, ...customDefs];
  }, [discoveredFields, customColumnFields]);

  const hiddenSet = useMemo(() => new Set(hiddenCols), [hiddenCols]);
  const visibleColumns = useMemo(
    () => allColumns.filter((col) => !hiddenSet.has(col.key)),
    [allColumns, hiddenSet],
  );
  const hiddenVisibleCount = useMemo(
    () => allColumns.filter((col) => hiddenSet.has(col.key)).length,
    [allColumns, hiddenSet],
  );
  const hoveredCol = useMemo(
    () => (hoveredColKey ? (allColumns.find((col) => col.key === hoveredColKey) ?? null) : null),
    [allColumns, hoveredColKey],
  );

  const toggleColumn = (key: string) => {
    setHiddenCols((prev) => {
      const next = prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key];
      writeHiddenCols(next);
      return next;
    });
  };

  const showAllColumns = () => {
    writeHiddenCols([]);
    setHiddenCols([]);
  };

  const hideAllColumns = () => {
    const allKeys = allColumns.map((col) => col.key);
    writeHiddenCols(allKeys);
    setHiddenCols(allKeys);
  };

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

  if (!isOpen || typeof document === 'undefined') return null;

  return createPortal(
    <div
      className="results-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={title}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="results-modal results-modal-selector">
        <div className="results-modal-header">
          <div>
            <h2 className="results-modal-title">{title}</h2>
            <div className="results-modal-subtitle">
              Показано {filteredAndSortedRows.length} из {models.length} · ★ задаёт модель по умолчанию · Клик по строке выбирает модель
            </div>
          </div>
          <div className="row-wrap" style={{ gap: 8 }}>
            {allowClear && onClear ? (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  onClear();
                  onClose();
                }}
              >
                {clearLabel}
              </button>
            ) : null}
            <button type="button" className="btn btn-sm" onClick={onClose}>
              ✕ Закрыть
            </button>
          </div>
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
                onClick={() =>
                  setShowFilters((v) => {
                    const next = !v;
                    if (next) setShowColumnsPanel(false);
                    return next;
                  })
                }
              >
                <FilterFunnelIcon />
                {activeDrawerFilterCount > 0 ? (
                  <span className="filter-icon-badge mono">{activeDrawerFilterCount}</span>
                ) : null}
              </button>

              <button
                type="button"
                className={`filter-icon-btn${showColumnsPanel ? ' active' : ''}${hiddenVisibleCount > 0 ? ' has-active' : ''}`}
                aria-label="Настройка видимых столбцов"
                aria-expanded={showColumnsPanel}
                title="Столбцы таблицы (показать / скрыть)"
                onClick={() =>
                  setShowColumnsPanel((v) => {
                    const next = !v;
                    if (next) setShowFilters(false);
                    return next;
                  })
                }
              >
                <ColumnsIcon />
                {hiddenVisibleCount > 0 ? (
                  <span className="filter-icon-badge mono">−{hiddenVisibleCount}</span>
                ) : null}
              </button>

              {hasActiveFilters ? (
                <button type="button" className="btn" onClick={handleResetFilters}>
                  Сбросить
                </button>
              ) : null}
            </div>
          </div>

          {showColumnsPanel ? (
            <div className="selector-columns-drawer">
              <div className="selector-columns-layout">
                <div className="selector-columns-list-pane">
                  <div className="selector-columns-header">
                    <span className="selector-columns-title">
                      Столбцы таблицы ({visibleColumns.length} из {allColumns.length})
                    </span>
                    <div className="row-wrap" style={{ gap: 6 }}>
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={hiddenVisibleCount === 0}
                        onClick={showAllColumns}
                      >
                        Показать все
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={visibleColumns.length === 0}
                        onClick={hideAllColumns}
                      >
                        Убрать все
                      </button>
                    </div>
                  </div>

                  <div
                    className="selector-columns-grid"
                    onMouseLeave={() => setHoveredColKey(null)}
                  >
                    {allColumns.map((col) => {
                      const isHidden = hiddenSet.has(col.key);
                      return (
                        <button
                          key={col.key}
                          type="button"
                          className={`selector-col-chip${isHidden ? ' is-hidden' : ''}`}
                          aria-pressed={!isHidden}
                          onMouseEnter={() => setHoveredColKey(col.key)}
                          onFocus={() => setHoveredColKey(col.key)}
                          onClick={() => toggleColumn(col.key)}
                        >
                          {col.label}
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="selector-col-info-box" aria-live="polite">
                  {hoveredCol ? (
                    <>
                      <div className="selector-col-info-head">
                        <span className="selector-col-info-title">{hoveredCol.label}</span>
                        <Badge>{hiddenSet.has(hoveredCol.key) ? 'Скрыт' : 'Показан'}</Badge>
                      </div>
                      <div className="selector-col-info-desc">{hoveredCol.description}</div>
                      <div className="selector-col-info-meta mono">
                        <span>{hoveredCol.key}</span>
                        {hoveredCol.rangeHint ? <span>· диапазон: {hoveredCol.rangeHint}</span> : null}
                      </div>
                    </>
                  ) : (
                    <div className="muted" style={{ fontSize: 12, lineHeight: 1.4 }}>
                      Наведите на параметр слева, чтобы увидеть описание столбца. Клик скрывает или возвращает столбец.
                    </div>
                  )}
                </div>
              </div>
            </div>
          ) : null}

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
                    className={`selector-fav-th sortable-th${effectiveSortBy === 'is_favorite' ? ' is-sorted' : ''}`}
                    onClick={() => handleHeaderSort('is_favorite')}
                    title="Избранная модель (открывается по умолчанию)"
                  >
                    ★{renderSortIcon('is_favorite')}
                  </th>
                  <th
                    className={`sortable-th${effectiveSortBy === 'model_id' ? ' is-sorted' : ''}`}
                    onClick={() => handleHeaderSort('model_id')}
                  >
                    Модель (ID){renderSortIcon('model_id')}
                  </th>
                  {visibleColumns.map((col) => (
                    <th
                      key={col.key}
                      className={`sortable-th${effectiveSortBy === col.key ? ' is-sorted' : ''}`}
                      onClick={() => handleHeaderSort(col.key)}
                    >
                      {col.headerLabel}
                      {renderSortIcon(col.key)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {filteredAndSortedRows.length === 0 ? (
                  <tr>
                    <td colSpan={2 + visibleColumns.length} className="muted" style={{ textAlign: 'center', padding: 24 }}>
                      Ни одна модель не соответствует заданным фильтрам
                    </td>
                  </tr>
                ) : (
                  filteredAndSortedRows.map((row) => {
                    const { model: m } = row;
                    const isSelected = m.model_id === selectedModelId;
                    const isPrimary = primaryModelId !== null && m.model_id === primaryModelId;
                    const isFavorite = Boolean(m.is_favorite);
                    return (
                      <tr
                        key={m.model_id}
                        className={`clickable${isSelected ? ' selected-row' : ''}`}
                        onClick={() => {
                          onSelectModel(m.model_id);
                          onClose();
                        }}
                      >
                        <td
                          className="selector-fav-cell"
                          onClick={(e) => {
                            e.stopPropagation();
                          }}
                        >
                          <button
                            type="button"
                            className={`model-star-btn${isFavorite ? ' is-favorite' : ''}`}
                            disabled={isUpdatingFavorite}
                            aria-pressed={isFavorite}
                            aria-label={
                              isFavorite
                                ? `Убрать ${m.display_name} из избранного`
                                : `Сделать ${m.display_name} избранной по умолчанию`
                            }
                            title={
                              isFavorite
                                ? 'Убрать из избранного (вернуть выбор лучшей по R²)'
                                : 'Сделать избранной (открывается везде по умолчанию)'
                            }
                            onClick={(e) => {
                              e.stopPropagation();
                              onToggleFavorite(isFavorite ? null : m.model_id);
                            }}
                          >
                            <StarIcon filled={isFavorite} />
                          </button>
                        </td>
                        <td className="mono">
                          <div className="row-wrap" style={{ gap: 6 }}>
                            <b>{m.model_id}</b>
                            {isPrimary ? <Badge>Текущая</Badge> : null}
                          </div>
                          {m.display_name && m.display_name !== m.model_id ? (
                            <div className="muted" style={{ fontSize: 11 }}>
                              {m.display_name}
                            </div>
                          ) : null}
                        </td>
                        {visibleColumns.map((col) => (
                          <td key={col.key}>{col.renderCell(row)}</td>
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
    </div>,
    document.body,
  );
}
