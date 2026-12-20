/** Чертёж постановки: пластина, отверстие, размеры и нагрузка.
 *
 * Не иллюстрация, а проверка ввода глазами: все размеры берутся из формы,
 * поэтому опечатка в радиусе видна раньше, чем уйдёт запрос на расчёт.
 */
export function Drawing({ side, hole }: { side: number; hole: number }) {
  const scale = 200 / side; // единиц холста на миллиметр
  const r = hole * scale;

  return (
    <svg className="drawing" viewBox="0 0 420 360">
      {/* миллиметровка */}
      {[35, 60, 85, 110, 135, 160, 185, 210, 235, 260, 285, 310, 335, 360, 385].map((x) => (
        <line key={x} x1={x} y1="20" x2={x} y2="340" stroke="var(--thin-lines)" strokeWidth="0.5" />
      ))}
      {[30, 55, 80, 105, 130, 155, 180, 205, 230, 255, 280, 305, 330].map((y) => (
        <line key={y} x1="20" y1={y} x2="400" y2={y} stroke="var(--thin-lines)" strokeWidth="0.5" />
      ))}

      {/* пластина и отверстие */}
      <rect
        x="110"
        y="80"
        width="200"
        height="200"
        fill="none"
        stroke="var(--primary-text-color)"
        strokeWidth="1.5"
      />
      <circle
        cx="210"
        cy="180"
        r={r}
        fill="var(--graphics-color)"
        stroke="var(--primary-text-color)"
        strokeWidth="1.5"
      />

      {/* осевые */}
      <line
        x1="210"
        y1="60"
        x2="210"
        y2="300"
        stroke="var(--thick-lines)"
        strokeWidth="0.75"
        strokeDasharray="10 4 2 4"
      />
      <line
        x1="90"
        y1="180"
        x2="330"
        y2="180"
        stroke="var(--thick-lines)"
        strokeWidth="0.75"
        strokeDasharray="10 4 2 4"
      />

      {/* выноска радиуса */}
      <line
        x1="210"
        y1="180"
        x2={210 + r * 0.71}
        y2={180 - r * 0.71}
        stroke="var(--accent-color)"
      />
      <text
        x={214 + r * 0.71}
        y={176 - r * 0.71}
        fill="var(--accent-color)"
        fontSize="13"
        fontFamily="IBM Plex Mono, monospace"
      >
        r {hole}
      </text>

      {/* размер по горизонтали */}
      <line x1="110" y1="320" x2="310" y2="320" stroke="var(--primary-text-color)" strokeWidth="0.75" />
      <polygon points="110,320 118,317 118,323" fill="var(--primary-text-color)" />
      <polygon points="310,320 302,317 302,323" fill="var(--primary-text-color)" />
      <line x1="110" y1="284" x2="110" y2="326" stroke="var(--thick-lines)" strokeWidth="0.5" />
      <line x1="310" y1="284" x2="310" y2="326" stroke="var(--thick-lines)" strokeWidth="0.5" />
      <text
        x="210"
        y="315"
        textAnchor="middle"
        fill="var(--primary-text-color)"
        fontSize="13"
        fontFamily="IBM Plex Mono, monospace"
      >
        {side}
      </text>

      {/* размер по вертикали */}
      <line x1="350" y1="80" x2="350" y2="280" stroke="var(--primary-text-color)" strokeWidth="0.75" />
      <polygon points="350,80 347,88 353,88" fill="var(--primary-text-color)" />
      <polygon points="350,280 347,272 353,272" fill="var(--primary-text-color)" />
      <line x1="314" y1="80" x2="356" y2="80" stroke="var(--thick-lines)" strokeWidth="0.5" />
      <line x1="314" y1="280" x2="356" y2="280" stroke="var(--thick-lines)" strokeWidth="0.5" />
      <text x="358" y="184" fill="var(--primary-text-color)" fontSize="13" fontFamily="IBM Plex Mono, monospace">
        {side}
      </text>

      {/* нагрузка */}
      {[140, 175, 210, 245, 280].map((x) => (
        <g key={x}>
          <line x1={x} y1="66" x2={x} y2="46" stroke="var(--accent-color)" />
          <polygon points={`${x},42 ${x - 4},51 ${x + 4},51`} fill="var(--accent-color)" />
        </g>
      ))}
      <text
        x="210"
        y="32"
        textAnchor="middle"
        fill="var(--accent-color)"
        fontSize="13"
        fontFamily="IBM Plex Mono, monospace"
      >
        σ∞
      </text>
    </svg>
  );
}
