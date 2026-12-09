import type { SvdAudit } from '@/api/types';
import { Badge } from '@/components/ui/Badge';

interface SvdAuditTableProps {
  svdAudit: SvdAudit | null;
}

export function SvdAuditTable({ svdAudit }: SvdAuditTableProps) {
  if (!svdAudit || !svdAudit.ranks.length) return null;

  return (
    <section className="card">
      <div className="section-header">
        <h2>Эталонный аудит комплексного POD/SVD (fold_0)</h2>
        <Badge className="mono">Выбран r_c = {svdAudit.selected_r_c}</Badge>
      </div>

      <div className="table-scroll" style={{ maxHeight: 220 }}>
        <table>
          <thead>
            <tr>
              <th>Ранг r_c</th>
              <th>R² (val)</th>
              <th>Mag MAE</th>
              <th>Полоса (&gt;0.1)</th>
              <th>Загражд. (&lt;0.01)</th>
              <th>Энергия</th>
            </tr>
          </thead>
          <tbody>
            {svdAudit.ranks.map((r) => {
              const isSel = r.r_c === svdAudit.selected_r_c;
              return (
                <tr key={r.r_c} className={isSel ? 'selected-row' : undefined}>
                  <td className="mono">
                    {r.r_c}
                    {isSel ? ' ★' : ''}
                  </td>
                  <td className="mono">{r.r2.toFixed(8)}</td>
                  <td className="mono">{r.magnitude_mae.toExponential(2)}</td>
                  <td className="mono">{r.mae_s21_passband.toExponential(2)}</td>
                  <td className="mono">{r.mae_s21_stopband.toExponential(2)}</td>
                  <td className="mono">{r.explained_energy.toFixed(8)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
