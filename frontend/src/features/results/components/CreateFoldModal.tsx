import { useEffect, useRef, useState, type FormEvent } from 'react';

import { useCreateFoldFromPath, useCreateFoldUpload } from '@/api/queries';
import type { FoldSummary } from '@/api/types';
import { useToastStore } from '@/store/toastStore';

export type PostCreateEvalMode = 'selected' | 'all' | 'none';

interface CreateFoldModalProps {
  isOpen: boolean;
  filterId: string;
  hasModels: boolean;
  modelsCount: number;
  selectedModelName: string | null;
  onClose: () => void;
  onCreated: (fold: FoldSummary, evalMode: PostCreateEvalMode) => void;
}

type SourceMode = 'upload' | 'path';

export function CreateFoldModal({
  isOpen,
  filterId,
  hasModels,
  modelsCount,
  selectedModelName,
  onClose,
  onCreated,
}: CreateFoldModalProps) {
  const uploadMutation = useCreateFoldUpload(filterId);
  const pathMutation = useCreateFoldFromPath(filterId);

  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [sourceMode, setSourceMode] = useState<SourceMode>('upload');
  const [serverPath, setServerPath] = useState('');
  const [files, setFiles] = useState<File[]>([]);
  const [checkBounds, setCheckBounds] = useState(false);
  const [evalMode, setEvalMode] = useState<PostCreateEvalMode>('selected');
  const [formError, setFormError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const isPending = uploadMutation.isPending || pathMutation.isPending;

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    setFormError(null);

    const trimmedName = name.trim();
    if (!trimmedName) {
      setFormError('Введите название фолда / контрольной выборки.');
      return;
    }

    const chosenEval: PostCreateEvalMode = hasModels ? evalMode : 'none';

    if (sourceMode === 'upload') {
      if (files.length === 0) {
        setFormError(
          'Выберите `.s2p`, `.npz` (`dataset.npz` / `inputs.npz`), `.csv` (`geometry.csv`), архив или папку.',
        );
        return;
      }
      const fd = new FormData();
      fd.append('name', trimmedName);
      fd.append('description', description.trim());
      fd.append('check_bounds', checkBounds ? 'true' : 'false');
      for (const file of files) {
        const rel = (file as File & { webkitRelativePath?: string }).webkitRelativePath;
        fd.append('files', file, rel && rel.length > 0 ? rel : file.name);
      }

      uploadMutation.mutate(fd, {
        onSuccess: (res) => {
          useToastStore
            .getState()
            .notify(
              'success',
              `Фолд «${res.fold.name}» создан`,
              `${res.fold.n_samples} примеров · ${res.fold.n_frequencies} частот${res.fold.has_ground_truth === false ? ' · без эталона S' : ''}`,
              3200,
            );
          setName('');
          setDescription('');
          setFiles([]);
          onCreated(res.fold, chosenEval);
        },
        onError: (err) => {
          setFormError(err instanceof Error ? err.message : 'Ошибка загрузки файлов фолда.');
        },
      });
      return;
    }

    const trimmedPath = serverPath.trim();
    if (!trimmedPath) {
      setFormError('Укажите путь к папке или файлу на сервере.');
      return;
    }
    pathMutation.mutate(
      {
        name: trimmedName,
        description: description.trim(),
        path: trimmedPath,
        check_bounds: checkBounds,
      },
      {
        onSuccess: (res) => {
          useToastStore
            .getState()
            .notify(
              'success',
              `Фолд «${res.fold.name}» создан`,
              `${res.fold.n_samples} примеров · ${res.fold.n_frequencies} частот${res.fold.has_ground_truth === false ? ' · без эталона S' : ''}`,
              3200,
            );
          setName('');
          setDescription('');
          setServerPath('');
          onCreated(res.fold, chosenEval);
        },
        onError: (err) => {
          setFormError(err instanceof Error ? err.message : 'Ошибка чтения данных по указанному пути.');
        },
      },
    );
  };

  return (
    <div
      className="results-modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget && !isPending) onClose();
      }}
    >
      <div
        className="results-modal fold-create-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="create-fold-title"
      >
        <div className="fold-modal-head">
          <div>
            <h2 id="create-fold-title" style={{ margin: 0, fontSize: 17 }}>
              Создать фолд / контрольную выборку
            </h2>
            <p className="muted" style={{ margin: '4px 0 0', fontSize: 12.5 }}>
              С эталоном: `.s2p`, `.npz` (`X`, `f_hz`, `S`), архивы. Без эталона (`closed_test`): `geometry.csv` (+
              `frequency_hz.csv`) или `inputs.npz` — модель посчитает прогноз S-параметров.
            </p>
          </div>
          <button type="button" className="btn btn-sm" disabled={isPending} onClick={onClose}>
            ✕
          </button>
        </div>

        <form onSubmit={handleSubmit} className="stack" style={{ gap: 12 }}>
          <label className="fold-form-field">
            <span className="fold-form-label">Название фолда *</span>
            <input
              type="text"
              className="fold-input"
              placeholder="Например: Контрольный тест / Вечерняя партия"
              value={name}
              onChange={(e) => setName(e.target.value)}
              required
              autoFocus
            />
          </label>

          <label className="fold-form-field">
            <span className="fold-form-label">Описание (необязательно)</span>
            <input
              type="text"
              className="fold-input"
              placeholder="Комментарий о происхождении или диапазоне параметров выборки"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
            />
          </label>

          <div className="fold-form-field">
            <span className="fold-form-label">Источник данных</span>
            <div className="row-wrap" style={{ gap: 6 }}>
              <button
                type="button"
                className={`pill${sourceMode === 'upload' ? ' active' : ''}`}
                onClick={() => setSourceMode('upload')}
              >
                Загрузка с компьютера
              </button>
              <button
                type="button"
                className={`pill${sourceMode === 'path' ? ' active' : ''}`}
                onClick={() => setSourceMode('path')}
              >
                Путь на сервере
              </button>
            </div>
          </div>

          {sourceMode === 'upload' ? (
            <div className="card-deep stack" style={{ gap: 8 }}>
              <input
                ref={fileInputRef}
                type="file"
                accept=".s2p,.zip,.tar,.tgz,.tar.gz,.npz,.csv"
                multiple
                style={{ display: 'none' }}
                onChange={(e) => {
                  const picked = Array.from(e.target.files ?? []);
                  setFiles(picked);
                }}
              />
              <input
                ref={folderInputRef}
                type="file"
                multiple
                {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
                style={{ display: 'none' }}
                onChange={(e) => {
                  const picked = Array.from(e.target.files ?? []).filter((f) => {
                    const lower = f.name.toLowerCase();
                    return lower.endsWith('.s2p') || lower.endsWith('.npz') || lower.endsWith('.csv');
                  });
                  setFiles(picked);
                }}
              />

              <div className="row-wrap" style={{ gap: 8 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => fileInputRef.current?.click()}
                >
                  📄 Выбрать файлы (.s2p / .csv / .npz / .zip)
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => folderInputRef.current?.click()}
                >
                  📁 Выбрать папку
                </button>
              </div>

              {files.length > 0 ? (
                <div className="muted mono" style={{ fontSize: 12 }}>
                  Выбрано файлов: <strong>{files.length}</strong> (
                  {files
                    .slice(0, 3)
                    .map((f) => f.name)
                    .join(', ')}
                  {files.length > 3 ? ` и ещё ${files.length - 3}` : ''})
                </div>
              ) : (
                <div className="muted" style={{ fontSize: 12 }}>
                  Можно загрузить как размеченные `.s2p`/`.npz`, так и входную геометрию `closed_test` (`geometry.csv` +
                  `frequency_hz.csv` или `inputs.npz`) без эталонных S-параметров.
                </div>
              )}
            </div>
          ) : (
            <label className="fold-form-field">
              <span className="fold-form-label">Путь к папке или файлу внутри проекта (сервер)</span>
              <input
                type="text"
                className="fold-input mono"
                placeholder="case01_closed_test_participants/inputs"
                value={serverPath}
                onChange={(e) => setServerPath(e.target.value)}
              />
            </label>
          )}

          <label className="row-wrap" style={{ gap: 8, cursor: 'pointer', fontSize: 12.5 }}>
            <input
              type="checkbox"
              checked={checkBounds}
              onChange={(e) => setCheckBounds(e.target.checked)}
            />
            <span>Проверять допуск ±0.05 мм относительно базовой геометрии (при чтении `.s2p`)</span>
          </label>

          {hasModels ? (
            <div className="card-deep stack" style={{ gap: 6 }}>
              <span className="fold-form-label">После создания фолда:</span>
              <div className="row-wrap" style={{ gap: 6 }}>
                <button
                  type="button"
                  className={`pill${evalMode === 'selected' ? ' active' : ''}`}
                  onClick={() => setEvalMode('selected')}
                >
                  Оценить выбранную ({selectedModelName ?? 'модель'})
                </button>
                <button
                  type="button"
                  className={`pill${evalMode === 'all' ? ' active' : ''}`}
                  onClick={() => setEvalMode('all')}
                >
                  Оценить все модели ({modelsCount})
                </button>
                <button
                  type="button"
                  className={`pill${evalMode === 'none' ? ' active' : ''}`}
                  onClick={() => setEvalMode('none')}
                >
                  Только создать
                </button>
              </div>
            </div>
          ) : null}

          {formError ? <div className="alert-error">{formError}</div> : null}

          <div className="row-wrap" style={{ justifyContent: 'flex-end', gap: 8 }}>
            <button type="button" className="btn" disabled={isPending} onClick={onClose}>
              Отмена
            </button>
            <button type="submit" className="btn btn-primary" disabled={isPending}>
              {isPending ? 'Загрузка и разбор данных…' : 'Создать фолд'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
