import type { components } from "./api-types";

type JobView = components["schemas"]["JobView"];
type RunResult = components["schemas"]["RunResult"];
type FieldMaps = components["schemas"]["FieldMaps"];

const CRITERION = 1.1; // отказ: податливость выросла на 10 %

/** Линейная интерполяция между двумя цветами: t от 0 до 1. */
function ramp(t: number, from: [number, number, number], to: [number, number, number]) {
  const mix = from.map((channel, index) => Math.round(channel + (to[index] - channel) * t));
  return `rgb(${mix[0]} ${mix[1]} ${mix[2]})`;
}

/** Карта поля по узлам сетки. Узлы отверстия закрашены фоном листа: там нет материала. */
function FieldMap({
  rows,
  material,
  low,
  high,
  colorFrom,
  colorTo,
}: {
  rows: number[][];
  material: number[][];
  low: number;
  high: number;
  colorFrom: [number, number, number];
  colorTo: [number, number, number];
}) {
  const size = rows.length;
  const span = high - low || 1;

  return (
    <svg className="map" viewBox={`0 0 ${size} ${size}`} shapeRendering="crispEdges">
      {rows.map((row, y) =>
        row.map((value, x) => (
          <rect
            key={`${x}-${y}`}
            x={x}
            y={y}
            width="1"
            height="1"
            fill={
              material[y][x] < 0.5
                ? "var(--primary-back-color)"
                : ramp(Math.min(1, Math.max(0, (value - low) / span)), colorFrom, colorTo)
            }
          />
        )),
      )}
    </svg>
  );
}

/** Шкала к карте: что означает светлое и что тёмное. */
function Scale({
  low,
  high,
  colorFrom,
  colorTo,
  digits,
}: {
  low: number;
  high: number;
  colorFrom: [number, number, number];
  colorTo: [number, number, number];
  digits: number;
}) {
  const steps = [0, 0.25, 0.5, 0.75, 1];

  return (
    <div className="scale">
      <span className="scale-end">{low.toFixed(digits)}</span>
      {steps.map((t) => (
        <span key={t} className="scale-step" style={{ background: ramp(t, colorFrom, colorTo) }} />
      ))}
      <span className="scale-end">{high.toFixed(digits)}</span>
    </div>
  );
}

/** Кривая роста податливости: точки — принятые прыжки, пунктир — критерий отказа. */
function Curve({ result }: { result: RunResult }) {
  const points = result.trajectory;
  if (points.length < 2) return <p className="hint">Траектория слишком коротка для графика.</p>;

  const lastBlocks = points[points.length - 1].blocks;
  const top = Math.max(CRITERION, ...points.map((point) => point.compliance_ratio));
  const x = (blocks: number) => 70 + (blocks / lastBlocks) * 1010;
  const y = (ratio: number) => 230 - ((ratio - 1) / (top - 1)) * 200;

  return (
    <svg className="curve" viewBox="0 0 1100 290">
      <rect x="70" y="20" width="1010" height="210" fill="var(--graphics-color)" stroke="var(--thin-lines)" />
      {[0.25, 0.5, 0.75].map((part) => (
        <line
          key={part}
          x1="70"
          y1={230 - part * 200}
          x2="1080"
          y2={230 - part * 200}
          stroke="var(--thin-lines)"
          strokeWidth="0.5"
        />
      ))}

      <line
        x1="70"
        y1={y(CRITERION)}
        x2="1080"
        y2={y(CRITERION)}
        stroke="var(--accent-color)"
        strokeWidth="2"
        strokeDasharray="8 5"
      />
      <text
        x="1076"
        y={y(CRITERION) - 8}
        textAnchor="end"
        fill="var(--accent-color)"
        fontSize="14"
        fontFamily="IBM Plex Mono, monospace"
      >
        критерий {CRITERION.toFixed(2)}
      </text>

      <polyline
        fill="none"
        stroke="var(--primary-text-color)"
        strokeWidth="2.5"
        points={points.map((point) => `${x(point.blocks)},${y(point.compliance_ratio)}`).join(" ")}
      />
      {points.map((point) => (
        <circle
          key={point.blocks}
          cx={x(point.blocks)}
          cy={y(point.compliance_ratio)}
          r="3.5"
          fill="var(--primary-text-color)"
        />
      ))}

      <line x1="70" y1="20" x2="70" y2="230" stroke="var(--thick-lines)" />
      <line x1="70" y1="230" x2="1080" y2="230" stroke="var(--thick-lines)" />
      <text x="60" y="26" textAnchor="end" fill="var(--secondary-text-color)" fontSize="14" fontFamily="IBM Plex Mono, monospace">
        {top.toFixed(2)}
      </text>
      <text x="60" y="234" textAnchor="end" fill="var(--secondary-text-color)" fontSize="14" fontFamily="IBM Plex Mono, monospace">
        1.00
      </text>
      <text x="70" y="252" fill="var(--secondary-text-color)" fontSize="14" fontFamily="IBM Plex Mono, monospace">
        0
      </text>
      <text x="1080" y="252" textAnchor="end" fill="var(--secondary-text-color)" fontSize="14" fontFamily="IBM Plex Mono, monospace">
        {lastBlocks.toFixed(0)}
      </text>
      <text x="575" y="276" textAnchor="middle" fill="var(--secondary-text-color)" fontSize="15">
        циклы нагружения
      </text>
    </svg>
  );
}

/** Журнал принятых прыжков: длина шага и оценка локальной ошибки на каждом. */
function Journal({ result }: { result: RunResult }) {
  return (
    <div className="journal">
      <div className="journal-row journal-head">
        <span>цикл</span>
        <span>шаг</span>
        <span>ошибка</span>
        <span>повреждённость</span>
        <span>податливость</span>
      </div>
      {result.trajectory.map((point) => (
        <div className="journal-row" key={point.blocks}>
          <span>{point.blocks.toFixed(1)}</span>
          <span>{point.step.toFixed(1)}</span>
          <span>{point.local_error.toFixed(4)}</span>
          <span>{point.damage_max.toFixed(3)}</span>
          <span>{point.compliance_ratio.toFixed(4)}</span>
        </div>
      ))}
    </div>
  );
}

function extent(rows: number[][], material: number[][]) {
  const values = rows.flatMap((row, y) => row.filter((_, x) => material[y][x] >= 0.5));
  return { low: Math.min(...values), high: Math.max(...values) };
}

export function Protocol({
  job,
  result,
  fields,
  onBack,
}: {
  job: JobView;
  result: RunResult;
  fields: FieldMaps;
  onBack: () => void;
}) {
  const damage = extent(fields.damage, fields.material);
  const temperature = extent(fields.temperature, fields.material);
  const lifetime = result.blocks_to_criterion;

  return (
    <main className="sheet">
      <header className="sheet-head protocol-head">
        <div>
          <span className="sheet-mark">этап 2 из 2 · протокол расчёта</span>
          <h1>Протокол расчёта ресурса</h1>
        </div>
        <button className="back" onClick={onBack}>
          изменить постановку
        </button>
      </header>

      <div className="readouts">
        <div className="readout-cell">
          <span className="readout-cap">ресурс до потери 10 % жёсткости</span>
          <div className="readout-value">
            {lifetime === null ? "—" : lifetime.toFixed(0)}
            <span className="readout-unit">{lifetime === null ? "не определён" : "циклов"}</span>
          </div>
          <span className="readout-note">{result.stop_reason}</span>
        </div>
        <div className="readout-cell">
          <span className="readout-cap">максимум повреждённости</span>
          <div className="readout-value small">{damage.high.toFixed(2)}</div>
          <span className="readout-note">по узлам сетки, где материал есть</span>
        </div>
        <div className="readout-cell">
          <span className="readout-cap">расчётов цикла</span>
          <div className="readout-value small">{result.block_evaluations}</div>
          <span className="readout-note">из них {result.rejected_steps} прыжков отклонено</span>
        </div>
        <div className="readout-cell">
          <span className="readout-cap">время счёта</span>
          <div className="readout-value small">
            {result.seconds.toFixed(1)}
            <span className="readout-unit">с</span>
          </div>
          <span className="readout-note">{job.from_cache ? "ответ из кеша" : "эталонный МКЭ"}</span>
        </div>
      </div>

      <h2 className="section-title">Траектория: рост податливости по циклам</h2>
      <Curve result={result} />
      <p className="hint">
        Каждая точка — принятый прыжок. К середине жизни прыжки удлиняются: пока материал
        портится предсказуемо, движку хватает редких подробных расчётов цикла.
      </p>

      <div className="columns">
        <div className="left">
          <h2 className="section-title">Журнал принятых прыжков</h2>
          <Journal result={result} />
          <p className="hint">
            Отклонённые попытки в журнал не попадают — движок их отменяет, но каждая стоила
            подробного расчёта цикла и учтена в цене выше.
          </p>
        </div>

        <div className="right maps">
          <h2 className="section-title">Поля в конце расчёта</h2>

          <span className="readout-cap">повреждённость: светлое цело, тёмное исчерпано</span>
          <FieldMap
            rows={fields.damage}
            material={fields.material}
            low={damage.low}
            high={damage.high}
            colorFrom={[255, 255, 255]}
            colorTo={[20, 23, 26]}
          />
          <Scale low={damage.low} high={damage.high} colorFrom={[255, 255, 255]} colorTo={[20, 23, 26]} digits={2} />

          <span className="readout-cap">температура, С</span>
          <FieldMap
            rows={fields.temperature}
            material={fields.material}
            low={temperature.low}
            high={temperature.high}
            colorFrom={[240, 230, 214]}
            colorTo={[165, 98, 10]}
          />
          <Scale
            low={temperature.low}
            high={temperature.high}
            colorFrom={[240, 230, 214]}
            colorTo={[165, 98, 10]}
            digits={0}
          />
        </div>
      </div>

      <footer className="sheet-foot">
        <span>
          верифицировано против точных решений, не валидировано по испытаниям — предсказание
          модели, а не паспортный ресурс детали
        </span>
        <span>
          постановка {result.spec_hash} · сетка {fields.resolution} узлов
        </span>
      </footer>
    </main>
  );
}
