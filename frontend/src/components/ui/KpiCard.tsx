import type { ReactNode } from 'react';

interface KpiCardProps {
  label: string;
  value: ReactNode;
  compact?: boolean;
  valueStyle?: React.CSSProperties;
}

export function KpiCard({ label, value, compact = false, valueStyle }: KpiCardProps) {
  return (
    <div className={`kpi-box${compact ? ' compact' : ''}`}>
      <div className="kpi-label">{label}</div>
      <div className="kpi-value" style={valueStyle}>
        {value}
      </div>
    </div>
  );
}
