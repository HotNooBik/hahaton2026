import { useEffect, useMemo, useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router';

import { useCreateFilter } from '@/api/queries';
import { useToastStore } from '@/store/toastStore';

import { FilterSchematicSvg } from './FilterSchematicSvg';
import {
  computeDefaultUFilterParams,
  getDefaultCrossCouplings,
  getValidCrossCouplings,
} from './uFilterDefaults';

interface CreateFilterModalProps {
  isOpen: boolean;
  onClose: () => void;
}

const CAVITY_OPTIONS = [4, 6, 8, 10, 12, 14, 16, 18, 20] as const;

export function CreateFilterModal({ isOpen, onClose }: CreateFilterModalProps) {
  const navigate = useNavigate();
  const createMutation = useCreateFilter();

  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [filterType] = useState<'symmetric_u'>('symmetric_u');
  const [nCavities, setNCavities] = useState<number>(8);
  const [crossCouplings, setCrossCouplings] = useState<[number, number][]>(() =>
    getDefaultCrossCouplings(8),
  );
  const [targetFreqStr, setTargetFreqStr] = useState('12.73');
  const [bandwidthStr, setBandwidthStr] = useState('100');
  const [showBaseEditor, setShowBaseEditor] = useState(false);
  const [overrides, setOverrides] = useState<Record<string, string>>({});
  const [formError, setFormError] = useState<string | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, onClose]);

  const parsedFreq = Number(targetFreqStr);
  const targetFreqGhz = Number.isFinite(parsedFreq) && parsedFreq > 0.5 ? parsedFreq : 12.73;

  const validPairs = useMemo(() => getValidCrossCouplings(nCavities), [nCavities]);

  const paramDefaults = useMemo(
    () => computeDefaultUFilterParams(nCavities, crossCouplings, targetFreqGhz),
    [nCavities, crossCouplings, targetFreqGhz],
  );

  if (!isOpen) return null;

  const handleCavityCountChange = (nextN: number) => {
    setNCavities(nextN);
    setCrossCouplings(getDefaultCrossCouplings(nextN));
    setOverrides({});
  };

  const handleToggleCross = ([a, b]: [number, number]) => {
    setCrossCouplings((prev) => {
      const exists = prev.some(([x, y]) => x === a && y === b);
      if (exists) {
        return prev.filter(([x, y]) => !(x === a && y === b));
      }
      const next: [number, number][] = [...prev, [a, b]];
      return next.sort((p1, p2) => p1[0] - p2[0]);
    });
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    setFormError(null);

    const trimmedName = name.trim();
    if (!trimmedName) {
      setFormError('Введите название СВЧ-фильтра.');
      return;
    }

    const freq = Number(targetFreqStr);
    if (!Number.isFinite(freq) || freq <= 0.5 || freq > 100) {
      setFormError('Целевая частота должна быть в диапазоне (0.5, 100] ГГц.');
      return;
    }

    const bw = Number(bandwidthStr);
    if (!Number.isFinite(bw) || bw <= 1 || bw > 5000) {
      setFormError('Ширина полосы должна быть в диапазоне (1, 5000] МГц.');
      return;
    }

    const baseOverrideMap: Record<string, number> = {};
    for (const p of paramDefaults) {
      const rawOverride = overrides[p.name];
      if (rawOverride !== undefined && rawOverride.trim() !== '') {
        const num = Number(rawOverride.replace(',', '.'));
        if (!Number.isFinite(num) || num <= 0.1) {
          setFormError(`Параметр ${p.name}: базовый размер должен быть > 0.1 мм.`);
          return;
        }
        baseOverrideMap[p.name] = Math.round(num * 10000) / 10000;
      }
    }

    createMutation.mutate(
      {
        name: trimmedName,
        description: description.trim(),
        filter_type: filterType,
        n_cavities: nCavities,
        cross_couplings: crossCouplings,
        target_freq_ghz: freq,
        bandwidth_mhz: bw,
        base_values_mm: Object.keys(baseOverrideMap).length > 0 ? baseOverrideMap : undefined,
      },
      {
        onSuccess: (res) => {
          useToastStore
            .getState()
            .notify(
              'success',
              'СВЧ-фильтр создан',
              `${res.filter.name} · ${res.filter.n_parameters} параметров`,
              3000,
            );
          onClose();
          void navigate(`/filters/${encodeURIComponent(res.filter.filter_id)}`);
        },
        onError: (err) => {
          setFormError(err instanceof Error ? err.message : 'Не удалось создать проект фильтра.');
        },
      },
    );
  };

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="card modal-panel create-filter-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="create-filter-title"
      >
        <div className="modal-header">
          <div>
            <h2 id="create-filter-title" style={{ margin: 0, fontSize: 17 }}>
              Создать проект СВЧ-фильтра
            </h2>
            <p className="muted" style={{ margin: '4px 0 0', fontSize: 12.5 }}>
              Автоматически сгенерирует 3D CAD-модель, набор геометрических параметров и отдельную библиотеку моделей
            </p>
          </div>
          <button type="button" className="btn btn-sm" onClick={onClose} aria-label="Закрыть окно">
            ✕
          </button>
        </div>

        <form onSubmit={handleSubmit} className="stack" style={{ gap: 12 }}>
          <div className="create-modal-grid">
            <label className="form-field">
              <span className="form-label">Название фильтра *</span>
              <input
                type="text"
                className="input-text"
                placeholder="Например: 8-полостный Ku-фильтр (прототип)"
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
                autoFocus
              />
            </label>

            <label className="form-field">
              <span className="form-label">Тип конструкции</span>
              <select className="select-input" value={filterType} disabled>
                <option value="symmetric_u">Симметричный U-образный волноводный</option>
              </select>
            </label>
          </div>

          <label className="form-field">
            <span className="form-label">Краткое инженерное описание (необязательно)</span>
            <input
              type="text"
              className="input-text"
              placeholder="Назначение, волноводный стандарт или заметки по перекрёстным связям"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
            />
          </label>

          <div className="create-modal-grid-3">
            <div className="form-field">
              <span className="form-label">Количество резонаторов</span>
              <div className="row-wrap" style={{ gap: 5 }}>
                {CAVITY_OPTIONS.map((n) => (
                  <button
                    key={n}
                    type="button"
                    className={`pill${nCavities === n ? ' active' : ''}`}
                    onClick={() => handleCavityCountChange(n)}
                  >
                    {n}
                  </button>
                ))}
              </div>
            </div>

            <label className="form-field">
              <span className="form-label">Целевая частота f₀ (ГГц)</span>
              <input
                type="number"
                step="0.01"
                min="0.6"
                max="100"
                className="input-text mono"
                value={targetFreqStr}
                onChange={(e) => setTargetFreqStr(e.target.value)}
              />
            </label>

            <label className="form-field">
              <span className="form-label">Ширина полосы Δf (МГц)</span>
              <input
                type="number"
                step="1"
                min="2"
                max="5000"
                className="input-text mono"
                value={bandwidthStr}
                onChange={(e) => setBandwidthStr(e.target.value)}
              />
            </label>
          </div>

          <div className="card-deep stack" style={{ gap: 8 }}>
            <div className="row-wrap" style={{ justifyContent: 'space-between' }}>
              <span className="form-label">
                Перекрёстные диафрагмы (нажмите на слот или пилюлю)
              </span>
              <span className="badge mono">
                {nCavities} полостей · {paramDefaults.length} параметров
              </span>
            </div>

            <FilterSchematicSvg
              nCavities={nCavities}
              crossCouplings={crossCouplings}
              interactive
              onToggleCross={handleToggleCross}
            />

            <div className="row-wrap" style={{ gap: 6 }}>
              {validPairs.map((pair) => {
                const [a, b] = pair;
                const active = crossCouplings.some(([x, y]) => x === a && y === b);
                return (
                  <button
                    key={`${a}-${b}`}
                    type="button"
                    className={`pill${active ? ' active' : ''}`}
                    onClick={() => handleToggleCross(pair)}
                  >
                    {a}–{b} {a === 1 ? '(вход–выход)' : ''}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="card-deep stack" style={{ gap: 8 }}>
            <div className="row-wrap" style={{ justifyContent: 'space-between' }}>
              <button
                type="button"
                className="btn btn-sm"
                aria-expanded={showBaseEditor}
                onClick={() => setShowBaseEditor((v) => !v)}
              >
                {showBaseEditor ? '▾ Скрыть базовые размеры (мм)' : '▸ Задать базовые размеры (мм)'}
              </button>
              {Object.keys(overrides).length > 0 ? (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setOverrides({})}
                >
                  Сбросить к расчётным
                </button>
              ) : (
                <span className="muted" style={{ fontSize: 11.5 }}>
                  Автоматический масштаб от f₀ = {targetFreqGhz.toFixed(2)} ГГц
                </span>
              )}
            </div>

            {showBaseEditor ? (
              <div className="base-dims-grid">
                {paramDefaults.map((p) => {
                  const valStr = overrides[p.name] ?? p.defaultMm.toFixed(4);
                  const isEdited = overrides[p.name] !== undefined && overrides[p.name] !== p.defaultMm.toFixed(4);
                  return (
                    <label key={p.name} className="base-dim-item" title={p.labelRu}>
                      <div className="row-wrap" style={{ justifyContent: 'space-between', gap: 4 }}>
                        <span className="mono" style={{ fontSize: 11.5, fontWeight: 600 }}>
                          {p.name}
                        </span>
                        {isEdited ? (
                          <span style={{ fontSize: 10, color: '#fbbf24' }}>изм.</span>
                        ) : null}
                      </div>
                      <span className="muted" style={{ fontSize: 10.5, lineHeight: 1.2 }}>
                        {p.labelRu}
                      </span>
                      <input
                        type="number"
                        step="0.0005"
                        min="0.1"
                        className="input-text mono base-dim-input"
                        value={valStr}
                        onChange={(e) => {
                          const v = e.target.value;
                          setOverrides((prev) => ({ ...prev, [p.name]: v }));
                        }}
                      />
                    </label>
                  );
                })}
              </div>
            ) : null}
          </div>

          {formError ? <div className="alert-error">{formError}</div> : null}

          <div className="row-wrap" style={{ justifyContent: 'flex-end', gap: 8 }}>
            <button type="button" className="btn" onClick={onClose}>
              Отмена
            </button>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={createMutation.isPending}
            >
              {createMutation.isPending ? 'Создание…' : 'Создать СВЧ-фильтр'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
