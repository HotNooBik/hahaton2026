import { useCallback, useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

import { api } from '@/api/endpoints';
import type { ExportParamsFormat } from '@/api/types';
import { useSimulatorStore } from '@/store/simulatorStore';
import { useToastStore } from '@/store/toastStore';

interface ExportOption {
  format: ExportParamsFormat;
  title: string;
  desc: string;
  ext: string;
  requiresModel?: boolean;
}

const EXPORT_OPTIONS: readonly ExportOption[] = [
  {
    format: 'dataset_npz',
    title: 'NPZ — dataset.npz (параметры + S)',
    desc: 'Обучающий формат: X, f_hz, комплексные S (1, F, 2, 2), filenames',
    ext: '.npz',
    requiresModel: true,
  },
  {
    format: 'csv',
    title: 'CSV — geometry.csv',
    desc: 'Строка геометрических параметров фильтра в мм',
    ext: '.csv',
  },
  {
    format: 'npz',
    title: 'NPZ — inputs.npz',
    desc: 'Только входы: X_mm, f_hz, parameter_names, sample_id',
    ext: '.npz',
  },
  {
    format: 'json',
    title: 'JSON — params.json',
    desc: 'Именованные размеры в мм и частотная сетка',
    ext: '.json',
  },
  {
    format: 'zip',
    title: 'ZIP — полный пакет входов',
    desc: 'geometry.csv, frequency_hz.csv, inputs.npz и dataset_info.json',
    ext: '.zip',
  },
];

interface ExportParamsButtonProps {
  align?: 'left' | 'right';
}

export function ExportParamsButton({ align = 'left' }: ExportParamsButtonProps) {
  const filterId = useSimulatorStore((s) => s.filterId);
  const params = useSimulatorStore((s) => s.params);
  const initialized = useSimulatorStore((s) => s.initialized);
  const selectedModelId = useSimulatorStore((s) => s.selectedModelId);

  const [isOpen, setIsOpen] = useState(false);
  const [exportingFmt, setExportingFmt] = useState<ExportParamsFormat | null>(null);
  const [menuPos, setMenuPos] = useState<{ top: number; left: number; container: HTMLElement } | null>(null);

  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);

  const updateMenuPosition = useCallback(() => {
    const btn = triggerRef.current;
    if (!btn) return;
    const rect = btn.getBoundingClientRect();
    const menuWidth = 310;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    let left = align === 'right' ? rect.right - menuWidth : rect.left;
    left = Math.max(8, Math.min(vw - menuWidth - 8, left));
    const estHeight = 296;
    const top =
      rect.bottom + 6 + estHeight > vh && rect.top - estHeight - 6 > 8
        ? rect.top - estHeight - 6
        : rect.bottom + 6;
    const container =
      (document.fullscreenElement instanceof HTMLElement ? document.fullscreenElement : null) ?? document.body;
    setMenuPos({ top, left, container });
  }, [align]);

  useEffect(() => {
    if (!isOpen) return;
    const handlePointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (triggerRef.current?.contains(target) || menuRef.current?.contains(target)) return;
      setIsOpen(false);
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setIsOpen(false);
    };
    const handleReposition = () => updateMenuPosition();
    window.addEventListener('pointerdown', handlePointerDown);
    window.addEventListener('keydown', handleKeyDown);
    window.addEventListener('resize', handleReposition);
    window.addEventListener('scroll', handleReposition, true);
    return () => {
      window.removeEventListener('pointerdown', handlePointerDown);
      window.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('resize', handleReposition);
      window.removeEventListener('scroll', handleReposition, true);
    };
  }, [isOpen, updateMenuPosition]);

  const handleToggle = () => {
    if (isOpen) {
      setIsOpen(false);
    } else {
      updateMenuPosition();
      setIsOpen(true);
    }
  };

  const handleExport = async (format: ExportParamsFormat) => {
    if (!initialized || exportingFmt) return;
    setIsOpen(false);
    setExportingFmt(format);
    try {
      const { blob, filename } = await api.exportParams(filterId, {
        params,
        format,
        model_id: format === 'dataset_npz' ? selectedModelId : undefined,
      });
      const fallbackExt = format === 'dataset_npz' ? 'npz' : format;
      const downloadName = filename ?? `${filterId}_${format}.${fallbackExt}`;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = downloadName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);

      useToastStore
        .getState()
        .notify(
          'success',
          format === 'dataset_npz' ? 'Датасет с S-параметрами экспортирован' : 'Параметры экспортированы',
          downloadName,
          2400,
        );
    } catch (err) {
      useToastStore
        .getState()
        .notify(
          'error',
          'Ошибка экспорта',
          err instanceof Error ? err.message : undefined,
        );
    } finally {
      setExportingFmt(null);
    }
  };

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        className={`btn btn-sm export-params-btn${isOpen ? ' is-open' : ''}`}
        disabled={!initialized || exportingFmt !== null}
        aria-haspopup="menu"
        aria-expanded={isOpen}
        title="Экспорт параметров фильтра и результатов предсказания"
        onClick={handleToggle}
      >
        {exportingFmt ? (
          <>
            <span className="spinner" /> Экспорт…
          </>
        ) : (
          <>
            <svg
              width="13"
              height="13"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.1"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="7 10 12 15 17 10" />
              <line x1="12" y1="15" x2="12" y2="3" />
            </svg>
            <span>Экспорт</span>
            <span className="export-params-caret" aria-hidden="true">
              ▾
            </span>
          </>
        )}
      </button>

      {isOpen && menuPos
        ? createPortal(
            <div
              ref={menuRef}
              className="export-params-menu"
              role="menu"
              aria-label="Выберите формат экспорта"
              style={{ top: menuPos.top, left: menuPos.left }}
            >
              <div className="export-params-menu-head">Выберите формат экспорта</div>
              {EXPORT_OPTIONS.map((opt) => {
                const isDisabled = Boolean(opt.requiresModel && !selectedModelId);
                return (
                  <button
                    key={opt.format}
                    type="button"
                    role="menuitem"
                    className="export-params-item"
                    disabled={isDisabled}
                    title={isDisabled ? 'Для экспорта S-параметров нужна суррогатная модель' : undefined}
                    onClick={() => void handleExport(opt.format)}
                  >
                    <div className="export-params-item-top">
                      <span className="export-params-item-title">{opt.title}</span>
                      <span className="export-params-ext mono">{opt.ext}</span>
                    </div>
                    <span className="export-params-item-desc">
                      {isDisabled ? 'Нет обученной модели для расчёта S-параметров' : opt.desc}
                    </span>
                  </button>
                );
              })}
            </div>,
            menuPos.container,
          )
        : null}
    </>
  );
}
