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

  const portW = 24;
  const startX = 28;
  const gap = 8;
  const cavW = compact ? Math.min(44, Math.max(20, Math.floor(250 / half))) : Math.min(54, Math.max(28, Math.floor(420 / half)));
  const cavH = compact ? 24 : 30;
  const rowGap = compact ? 22 : 30;
  const topY = compact ? 14 : 20;
  const botY = topY + cavH + rowGap;
  const turnW = compact ? 16 : 20;
  const totalWidth = startX + half * cavW + (half - 1) * gap + turnW + 18;
  const totalHeight = botY + cavH + (compact ? 14 : 22);

  const cavX = (idx: number) => startX + idx * (cavW + gap);
  const lastX = cavX(half - 1) + cavW;

  return (
    <svg
      viewBox={`0 0 ${totalWidth} ${totalHeight}`}
      className="filter-schematic-svg"
      role="img"
      aria-label={`Схема симметричного ${nCavities}-полостного U-фильтра`}
    >
      {/* Порты 1 и 2 */}
      <rect x={4} y={topY + cavH * 0.22} width={portW - 4} height={cavH * 0.56} rx={3} fill="rgba(56, 189, 248, 0.35)" stroke="#38bdf8" strokeWidth={1.2} />
      <rect x={4} y={botY + cavH * 0.22} width={portW - 4} height={cavH * 0.56} rx={3} fill="rgba(168, 85, 247, 0.35)" stroke="#a855f7" strokeWidth={1.2} />
      {!compact ? (
        <>
          <text x={14} y={topY + cavH * 0.5 + 3} textAnchor="middle" fontSize="8.5" fill="#bae6fd" fontWeight="700">
            P1
          </text>
          <text x={14} y={botY + cavH * 0.5 + 3} textAnchor="middle" fontSize="8.5" fill="#e9d5ff" fontWeight="700">
            P2
          </text>
        </>
      ) : null}

      {/* Соединительный U-поворот справа */}
      <path
        d={`M ${lastX} ${topY + 4} H ${lastX + turnW} V ${botY + cavH - 4} H ${lastX}`}
        fill="none"
        stroke="rgba(56, 189, 248, 0.5)"
        strokeWidth={compact ? 4 : 5}
        strokeLinejoin="round"
      />
      <rect
        x={lastX + turnW * 0.35}
        y={topY + cavH + 2}
        width={Math.max(6, turnW * 0.45)}
        height={rowGap - 4}
        rx={2}
        fill="#38bdf8"
        opacity={0.75}
      />

      {/* Основные резонаторы и диафрагмы */}
      {Array.from({ length: half }).map((_, idx) => {
        const x = cavX(idx);
        const topNum = idx + 1;
        const botNum = nCavities - idx;
        const nextPairKey = `${topNum}-${botNum}`;
        const hasCross = activeSet.has(nextPairKey);
        const canCross = idx < half - 1;
        const midX = x + cavW / 2;

        return (
          <g key={topNum}>
            {/* Межрезонаторные перемычки */}
            {idx < half - 1 ? (
              <>
                <line
                  x1={x + cavW}
                  y1={topY + cavH / 2}
                  x2={x + cavW + gap}
                  y2={topY + cavH / 2}
                  stroke="rgba(148, 163, 184, 0.65)"
                  strokeWidth={3}
                />
                <line
                  x1={x + cavW}
                  y1={botY + cavH / 2}
                  x2={x + cavW + gap}
                  y2={botY + cavH / 2}
                  stroke="rgba(148, 163, 184, 0.65)"
                  strokeWidth={3}
                />
              </>
            ) : null}

            {/* Перекрёстная связь */}
            {canCross && (hasCross || interactive) ? (
              <g
                className={interactive ? 'schematic-cross-slot' : undefined}
                onClick={interactive && onToggleCross ? () => onToggleCross([topNum, botNum]) : undefined}
              >
                <rect
                  x={midX - (compact ? 6 : 9)}
                  y={topY + cavH}
                  width={compact ? 12 : 18}
                  height={rowGap}
                  rx={3}
                  fill={hasCross ? 'rgba(245, 158, 11, 0.26)' : 'rgba(148, 163, 184, 0.06)'}
                  stroke={hasCross ? '#f59e0b' : 'rgba(148, 163, 184, 0.35)'}
                  strokeWidth={hasCross ? 1.5 : 1}
                  strokeDasharray={hasCross ? undefined : '3 2'}
                />
                {!compact ? (
                  <text
                    x={midX}
                    y={topY + cavH + rowGap / 2 + 3}
                    textAnchor="middle"
                    fontSize="8.5"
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
              rx={4}
              fill="rgba(30, 41, 59, 0.9)"
              stroke="rgba(96, 165, 250, 0.55)"
              strokeWidth={1.2}
            />
            <text
              x={midX}
              y={topY + cavH / 2 + 3.5}
              textAnchor="middle"
              fontSize={compact ? '9' : '11'}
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
              rx={4}
              fill="rgba(30, 41, 59, 0.9)"
              stroke="rgba(192, 132, 252, 0.55)"
              strokeWidth={1.2}
            />
            <text
              x={midX}
              y={botY + cavH / 2 + 3.5}
              textAnchor="middle"
              fontSize={compact ? '9' : '11'}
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
