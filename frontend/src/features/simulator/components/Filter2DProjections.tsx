import { deltaCssColor, formatDeltaUm } from '@/domain/formatting';
import {
  ALL_MAIN_IRIS_NAMES,
  CAVITY_NAMES,
  CROSS_IRIS_DEFS,
  MAIN_IRIS_NAMES,
  visualLength,
} from '@/domain/filterGeometry';
import { useSimulatorStore } from '@/store/simulatorStore';

export function Filter2DProjections() {
  const initialized = useSimulatorStore((s) => s.initialized);
  const params = useSimulatorStore((s) => s.params);
  const base = useSimulatorStore((s) => s.base);
  const exag = useSimulatorStore((s) => s.exag);
  const activeParam = useSimulatorStore((s) => s.activeParam);
  const setActiveParam = useSimulatorStore((s) => s.setActiveParam);
  const requestParamSweep = useSimulatorStore((s) => s.requestParamSweep);

  if (!initialized) {
    return <div className="skeleton" style={{ height: 320 }} />;
  }

  const lengths = CAVITY_NAMES.map((n) => visualLength(n, params, base, exag));
  const totalL = lengths.reduce((a, b) => a + b, 0) || 1;
  const scaleX = 680 / totalL;
  const x0 = 90;

  const row1Y = 34;
  const rowH = 66;
  const wallGap = 14;
  const row2Y = row1Y + rowH + wallGap;

  const centersX: number[] = [];
  const boundsX: number[] = [x0];
  let curX = x0;
  for (let i = 0; i < 6; i++) {
    const wPx = (lengths[i] ?? 16) * scaleX;
    centersX.push(curX + wPx / 2);
    curX += wPx;
    boundsX.push(curX);
  }

  const zTop = 26;
  const zH = 112;
  const crossBottomList = ['iris_h211', 'iris_h310', 'iris_h49', 'iris_h58'] as const;

  const getDeltaMm = (name: string) => (params[name] ?? 0) - (base[name] ?? 0);

  return (
    <div className="proj-grid">
      <div className="svg-box">
        <div className="muted" style={{ fontSize: 11.5, marginBottom: 4 }}>
          Вид сверху (план X–Y): 12 полостей, перегородки и 4 перекрёстных окна (2–11, 3–10, 4–9, 5–8)
        </div>
        <svg viewBox="0 0 860 220" style={{ width: '100%', minWidth: 560, height: 'auto', display: 'block' }}>
          <rect x={20} y={row1Y + 14} width={70} height={rowH - 28} rx={3} fill="#1e293b" stroke="#38bdf8" strokeWidth={1.4} />
          <text x={55} y={row1Y + rowH / 2 + 4} textAnchor="middle" fill="#38bdf8" fontSize={11} fontWeight={600}>
            Порт 1
          </text>
          <rect x={20} y={row2Y + 14} width={70} height={rowH - 28} rx={3} fill="#1e293b" stroke="#a855f7" strokeWidth={1.4} />
          <text x={55} y={row2Y + rowH / 2 + 4} textAnchor="middle" fill="#a855f7" fontSize={11} fontWeight={600}>
            Порт 2
          </text>

          {CAVITY_NAMES.map((name, i) => {
            const xStart = boundsX[i] ?? x0;
            const wPx = (lengths[i] ?? 16) * scaleX;
            const dMm = getDeltaMm(name);
            const isAct = activeParam === name;
            const stroke = isAct ? '#f59e0b' : deltaCssColor(dMm);
            const fill = isAct ? 'rgba(245,158,11,0.18)' : 'rgba(56,189,248,0.08)';
            const val = params[name] ?? 0;

            return (
              <g
                key={name}
                className="svg-interactive"
                onMouseEnter={() => setActiveParam(name)}
                onClick={() => requestParamSweep(name)}
              >
                <rect x={xStart} y={row1Y} width={wPx} height={rowH} fill={fill} stroke={stroke} strokeWidth={isAct ? 2.4 : 1.3} />
                <text x={xStart + wPx / 2} y={row1Y + 22} textAnchor="middle" fill="#f8fafc" fontSize={12} fontWeight={700}>
                  Полость {i + 1}
                </text>
                <text x={xStart + wPx / 2} y={row1Y + 38} textAnchor="middle" fill="#cbd5e1" fontSize={10} fontFamily="monospace">
                  {val.toFixed(3)} мм
                </text>
                <text x={xStart + wPx / 2} y={row1Y + 52} textAnchor="middle" fill={deltaCssColor(dMm)} fontSize={10} fontFamily="monospace">
                  {formatDeltaUm(dMm)}
                </text>

                <rect x={xStart} y={row2Y} width={wPx} height={rowH} fill={fill} stroke={stroke} strokeWidth={isAct ? 2.4 : 1.3} />
                <text x={xStart + wPx / 2} y={row2Y + 22} textAnchor="middle" fill="#f8fafc" fontSize={12} fontWeight={700}>
                  Полость {12 - i}
                </text>
                <text x={xStart + wPx / 2} y={row2Y + 38} textAnchor="middle" fill="#cbd5e1" fontSize={10} fontFamily="monospace">
                  {val.toFixed(3)} мм
                </text>
              </g>
            );
          })}

          {/* Торцевая диафрагма iris_h67 */}
          {(() => {
            const endX = boundsX[6] ?? x0 + 680;
            const dMm = getDeltaMm('iris_h67');
            const is67 = activeParam === 'iris_h67';
            return (
              <g
                className="svg-interactive"
                onMouseEnter={() => setActiveParam('iris_h67')}
                onClick={() => requestParamSweep('iris_h67')}
              >
                <rect
                  x={endX - 3}
                  y={row1Y + rowH - 4}
                  width={6}
                  height={wallGap + 8}
                  fill={is67 ? '#f59e0b' : deltaCssColor(dMm)}
                />
                <text x={endX + 8} y={row1Y + rowH + 10} fill="#cbd5e1" fontSize={10} fontFamily="monospace">
                  h67={(params.iris_h67 ?? 0).toFixed(3)}
                </text>
              </g>
            );
          })()}

          {/* Перекрёстные окна */}
          {CROSS_IRIS_DEFS.map((c) => {
            const cx = centersX[c.idx] ?? x0;
            const act = activeParam === c.name;
            const col = act ? '#f59e0b' : deltaCssColor(getDeltaMm(c.name));
            return (
              <g
                key={c.name}
                className="svg-interactive"
                onMouseEnter={() => setActiveParam(c.name)}
                onClick={() => requestParamSweep(c.name)}
              >
                <rect x={cx - 12} y={row1Y + rowH} width={24} height={wallGap} fill={col} rx={2} />
                <text x={cx} y={row1Y + rowH + 11} textAnchor="middle" fill="#090f1d" fontSize={9} fontWeight={700}>
                  {c.label}
                </text>
              </g>
            );
          })}

          {/* Маркеры основных диафрагм */}
          {MAIN_IRIS_NAMES.map((name, i) => {
            const ix = boundsX[i] ?? x0;
            const act = activeParam === name;
            const col = act ? '#f59e0b' : deltaCssColor(getDeltaMm(name));
            return (
              <g
                key={name}
                className="svg-interactive"
                onMouseEnter={() => setActiveParam(name)}
                onClick={() => requestParamSweep(name)}
              >
                <line x1={ix} y1={row1Y - 6} x2={ix} y2={row1Y + rowH + 4} stroke={col} strokeWidth={act ? 3.5 : 2} />
                <text
                  x={ix}
                  y={18}
                  textAnchor="middle"
                  fill={act ? '#f59e0b' : '#94a3b8'}
                  fontSize={9.5}
                  fontFamily="monospace"
                >
                  {name.replace('iris_', '')}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="svg-box">
        <div className="muted" style={{ fontSize: 11.5, marginBottom: 4 }}>
          Продольный разрез (вид сбоку X–Z): высоты основных и перекрёстных диафрагм iris_h*
        </div>
        <svg viewBox="0 0 860 195" style={{ width: '100%', minWidth: 560, height: 'auto', display: 'block' }}>
          <rect x={20} y={zTop + 18} width={70} height={zH - 36} fill="#1e293b" stroke="#38bdf8" strokeWidth={1.2} />
          <rect x={x0} y={zTop} width={680} height={zH} fill="rgba(56,189,248,0.06)" stroke="#475569" strokeWidth={1.3} />

          {ALL_MAIN_IRIS_NAMES.map((name, i) => {
            const sx = boundsX[i] ?? x0;
            const hVis = Math.max(1.5, Math.min(15.5, visualLength(name, params, base, exag)));
            const openPx = (hVis / 16.0) * zH;
            const wallPx = (zH - openPx) / 2.0;
            const dMm = getDeltaMm(name);
            const act = activeParam === name;
            const col = act ? '#f59e0b' : deltaCssColor(dMm);
            const labelY = i % 2 === 0 ? zTop - 7 : zTop + zH + 14;
            const dUm = dMm * 1000.0;

            return (
              <g
                key={name}
                className="svg-interactive"
                onMouseEnter={() => setActiveParam(name)}
                onClick={() => requestParamSweep(name)}
              >
                <rect x={sx - 3} y={zTop} width={6} height={wallPx} fill={col} />
                <rect x={sx - 3} y={zTop + zH - wallPx} width={6} height={wallPx} fill={col} />
                <line
                  x1={sx}
                  y1={zTop + wallPx}
                  x2={sx}
                  y2={zTop + zH - wallPx}
                  stroke="#38bdf8"
                  strokeWidth={1}
                  strokeDasharray="2,2"
                />
                <text
                  x={sx}
                  y={labelY}
                  textAnchor="middle"
                  fill={act ? '#f59e0b' : '#cbd5e1'}
                  fontSize={9.5}
                  fontFamily="monospace"
                >
                  {name.replace('iris_', '')}: {(params[name] ?? 0).toFixed(3)} ({dUm >= 0 ? '+' : ''}
                  {dUm.toFixed(0)})
                </text>
              </g>
            );
          })}

          {crossBottomList.map((cn, idx) => {
            const bx = 95 + idx * 175;
            const dMm = getDeltaMm(cn);
            const act = activeParam === cn;
            return (
              <text
                key={cn}
                x={bx}
                y={182}
                fill={act ? '#f59e0b' : deltaCssColor(dMm)}
                fontSize={10.5}
                fontFamily="monospace"
                className="svg-interactive"
                onMouseEnter={() => setActiveParam(cn)}
                onClick={() => requestParamSweep(cn)}
              >
                {cn}: {(params[cn] ?? 0).toFixed(3)} мм ({formatDeltaUm(dMm)})
              </text>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
