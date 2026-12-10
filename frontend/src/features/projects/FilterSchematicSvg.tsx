interface FilterSchematicSvgProps {
  nCavities: number;
  crossCouplings: readonly [number, number][];
  interactive?: boolean;
  onToggleCross?: (pair: [number, number]) => void;
  compact?: boolean;
}

export function FilterSchematicSvg({
  nCavities,
  crossCouplings,
  interactive = false,
  onToggleCross,
  compact = false,
}: FilterSchematicSvgProps) {
  const half = Math.max(2, Math.floor(nCavities / 2));
  const activeSet = new Set(crossCouplings.map(([a, b]) => `${a}-${b}`));

  const portW = compact ? 18 : 22;
  const portGap = compact ? 5 : 6;
  const padX = compact ? 8 : 10;
  const startX = padX + portW + portGap;
  const gap = compact ? 7 : 9;
  const cavW = compact
    ? Math.min(48, Math.max(22, Math.floor(288 / half)))
    : Math.min(54, Math.max(28, Math.floor(420 / half)));
  const cavH = compact ? 24 : 30;
  const rowGap = compact ? 18 : 26;
  const topY = compact ? 12 : 16;
  const botY = topY + cavH + rowGap;

  const bodyLeft = startX - 5;
  const bodyRight = startX + half * cavW + (half - 1) * gap + 5;
  const bodyTop = topY - 5;
  const bodyHeight = 2 * cavH + rowGap + 10;
  const totalWidth = bodyRight + padX;
  const totalHeight = botY + cavH + (compact ? 12 : 16);

  const cavX = (idx: number) => startX + idx * (cavW + gap);
  const irisBarW = compact ? 10 : 16;

  return (
    <svg
      viewBox={`0 0 ${totalWidth} ${totalHeight}`}
      className="filter-schematic-svg"
      role="img"
      aria-label={`Схема симметричного ${nCavities}-полостного U-фильтра`}
    >
      {/* Общий корпус U-образного волновода */}
      <rect
        x={bodyLeft}
        y={bodyTop}
        width={bodyRight - bodyLeft}
        height={bodyHeight}
        rx={6}
        fill="rgba(15, 23, 42, 0.55)"
        stroke="rgba(148, 163, 184, 0.24)"
        strokeWidth={1.1}
      />

      {/* Порт 1 и входная диафрагма 0–1 */}
      <rect
        x={padX}
        y={topY + cavH * 0.22}
        width={portW}
        height={cavH * 0.56}
        rx={2.5}
        fill="rgba(56, 189, 248, 0.22)"
        stroke="#38bdf8"
        strokeWidth={1.1}
      />
      <line
        x1={padX + portW}
        y1={topY + cavH / 2}
        x2={startX}
        y2={topY + cavH / 2}
        stroke="#38bdf8"
        strokeWidth={2.4}
      />
      <text
        x={padX + portW / 2}
        y={topY + cavH / 2 + 2.8}
        textAnchor="middle"
        fontSize={compact ? '7.5' : '8.5'}
        fill="#bae6fd"
        fontWeight="600"
      >
        P1
      </text>

      {/* Порт 2 и выходная диафрагма N–0 */}
      <rect
        x={padX}
        y={botY + cavH * 0.22}
        width={portW}
        height={cavH * 0.56}
        rx={2.5}
        fill="rgba(168, 85, 247, 0.22)"
        stroke="#a855f7"
        strokeWidth={1.1}
      />
      <line
        x1={padX + portW}
        y1={botY + cavH / 2}
        x2={startX}
        y2={botY + cavH / 2}
        stroke="#a855f7"
        strokeWidth={2.4}
      />
      <text
        x={padX + portW / 2}
        y={botY + cavH / 2 + 2.8}
        textAnchor="middle"
        fontSize={compact ? '7.5' : '8.5'}
        fill="#e9d5ff"
        fontWeight="600"
      >
        P2
      </text>

      {/* Резонаторы, основные, торцевая (поворотная) и перекрёстные диафрагмы */}
      {Array.from({ length: half }).map((_, idx) => {
        const x = cavX(idx);
        const topNum = idx + 1;
        const botNum = nCavities - idx;
        const pairKey = `${topNum}-${botNum}`;
        const hasCross = activeSet.has(pairKey);
        const isTurnaround = idx === half - 1;
        const midX = x + cavW / 2;

        return (
          <g key={topNum}>
            {/* Основные межрезонаторные диафрагмы вдоль плеч */}
            {!isTurnaround ? (
              <>
                <line
                  x1={x + cavW}
                  y1={topY + cavH / 2}
                  x2={x + cavW + gap}
                  y2={topY + cavH / 2}
                  stroke="rgba(148, 163, 184, 0.6)"
                  strokeWidth={2.6}
                />
                <line
                  x1={x + cavW}
                  y1={botY + cavH / 2}
                  x2={x + cavW + gap}
                  y2={botY + cavH / 2}
                  stroke="rgba(148, 163, 184, 0.6)"
                  strokeWidth={2.6}
                />
              </>
            ) : null}

            {/* Поворотная (торцевая) диафрагма прямо между крайними правыми резонаторами k и k+1 */}
            {isTurnaround ? (
              <g>
                <title>{`Торцевая диафрагма поворота ${topNum}–${botNum}`}</title>
                <rect
                  x={midX - irisBarW / 2}
                  y={topY + cavH}
                  width={irisBarW}
                  height={rowGap}
                  rx={2}
                  fill="rgba(56, 189, 248, 0.28)"
                  stroke="#38bdf8"
                  strokeWidth={1.3}
                />
                {!compact ? (
                  <text
                    x={midX}
                    y={topY + cavH + rowGap / 2 + 3}
                    textAnchor="middle"
                    fontSize="8"
                    fill="#bae6fd"
                    fontWeight="600"
                  >
                    {`${topNum}–${botNum}`}
                  </text>
                ) : null}
              </g>
            ) : hasCross || interactive ? (
              /* Перекрёстная диафрагма между резонаторами topNum и botNum */
              <g
                className={interactive ? 'schematic-cross-slot' : undefined}
                onClick={interactive && onToggleCross ? () => onToggleCross([topNum, botNum]) : undefined}
              >
                <title>
                  {hasCross
                    ? `Перекрёстная диафрагма ${topNum}–${botNum}`
                    : `Добавить перекрёстную связь ${topNum}–${botNum}`}
                </title>
                <rect
                  x={midX - irisBarW / 2}
                  y={topY + cavH}
                  width={irisBarW}
                  height={rowGap}
                  rx={2}
                  fill={hasCross ? 'rgba(245, 158, 11, 0.26)' : 'rgba(148, 163, 184, 0.06)'}
                  stroke={hasCross ? '#f59e0b' : 'rgba(148, 163, 184, 0.35)'}
                  strokeWidth={hasCross ? 1.3 : 1}
                  strokeDasharray={hasCross ? undefined : '3 2'}
                />
                {!compact ? (
                  <text
                    x={midX}
                    y={topY + cavH + rowGap / 2 + 3}
                    textAnchor="middle"
                    fontSize="8"
                    fill={hasCross ? '#fde68a' : '#94a3b8'}
                    fontWeight="600"
                  >
                    {hasCross ? `${topNum}–${botNum}` : '+'}
                  </text>
                ) : null}
              </g>
            ) : null}

            {/* Верхняя полость */}
            <rect
              x={x}
              y={topY}
              width={cavW}
              height={cavH}
              rx={3.5}
              fill="rgba(30, 41, 59, 0.92)"
              stroke="rgba(96, 165, 250, 0.52)"
              strokeWidth={1.1}
            />
            <text
              x={midX}
              y={topY + cavH / 2 + 3.2}
              textAnchor="middle"
              fontSize={compact ? '9' : '10.5'}
              fill="#e2e8f0"
              fontWeight="600"
            >
              {topNum}
            </text>

            {/* Нижняя полость */}
            <rect
              x={x}
              y={botY}
              width={cavW}
              height={cavH}
              rx={3.5}
              fill="rgba(30, 41, 59, 0.92)"
              stroke="rgba(192, 132, 252, 0.52)"
              strokeWidth={1.1}
            />
            <text
              x={midX}
              y={botY + cavH / 2 + 3.2}
              textAnchor="middle"
              fontSize={compact ? '9' : '10.5'}
              fill="#e2e8f0"
              fontWeight="600"
            >
              {botNum}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
