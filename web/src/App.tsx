import { useEffect, useState } from "react";
import type { components } from "./api-types";
import "./tokens.css";
import "./sheet.css";

type JobView = components["schemas"]["JobView"];

const API = "http://127.0.0.1:8000";
const TITLE = "Ресурс пластины с центральным отверстием";

// Демонстрационная постановка в единицах, привычных инженеру.
// Значения по умолчанию из CaseSpec дают отказ за один цикл, поэтому
// параметры повреждаемости берём из проверочной задачи солвера.
const DEMO = {
  stress: "70",
  hot: "250",
  cold: "20",
  period: "200",
  side: "100",
  hole: "15",
  thickness: "1.0",
  resolution: "25",
};

/** Перевод из единиц формы в единицы СИ, которых ждёт CaseSpec. */
function toSpec(form: typeof DEMO) {
  return {
    load: {
      far_field_stress: Number(form.stress) * 1e6,
      temperature_hot: Number(form.hot) + 273.15,
      temperature_cold: Number(form.cold) + 273.15,
      period: Number(form.period),
      hold_fraction: Number(0.6),
    },
    geometry: {
      width: Number(form.side) / 1000,
      height: Number(form.side) / 1000,
      hole_radius: Number(form.hole) / 1000,
      thickness: Number(form.thickness) / 1000,
    },
    damage: {
      reference_stress: 2.2e8,
      reference_time: 5.0e4,
      exponent_r: 4.0,
      exponent_k: 2.0,
      nonlocal_length: 5.0e-3,
    },
    mesh: { resolution: form.resolution, interface_fraction: 0.3 },
  };
}
function Drawing({ side, hole }: { side: number; hole: number }) {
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
      <rect x="110" y="80" width="200" height="200" fill="none" stroke="var(--primary-text-color)" strokeWidth="1.5" />
      <circle cx="210" cy="180" r={r} fill="var(--graphics-color)" stroke="var(--primary-text-color)" strokeWidth="1.5" />

      {/* осевые */}
      <line x1="210" y1="60" x2="210" y2="300" stroke="var(--thick-lines)" strokeWidth="0.75" strokeDasharray="10 4 2 4" />
      <line x1="90" y1="180" x2="330" y2="180" stroke="var(--thick-lines)" strokeWidth="0.75" strokeDasharray="10 4 2 4" />

      {/* выноска радиуса */}
      <line x1="210" y1="180" x2={210 + r * 0.71} y2={180 - r * 0.71} stroke="var(--accent-color)" />
      <text x={214 + r * 0.71} y={176 - r * 0.71} fill="var(--accent-color)" fontSize="13" fontFamily="IBM Plex Mono, monospace">
        r {hole}
      </text>

      {/* размер по горизонтали */}
      <line x1="110" y1="320" x2="310" y2="320" stroke="var(--primary-text-color)" strokeWidth="0.75" />
      <polygon points="110,320 118,317 118,323" fill="var(--primary-text-color)" />
      <polygon points="310,320 302,317 302,323" fill="var(--primary-text-color)" />
      <line x1="110" y1="284" x2="110" y2="326" stroke="var(--thick-lines)" strokeWidth="0.5" />
      <line x1="310" y1="284" x2="310" y2="326" stroke="var(--thick-lines)" strokeWidth="0.5" />
      <text x="210" y="315" textAnchor="middle" fill="var(--primary-text-color)" fontSize="13" fontFamily="IBM Plex Mono, monospace">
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
      <text x="210" y="32" textAnchor="middle" fill="var(--accent-color)" fontSize="13" fontFamily="IBM Plex Mono, monospace">
        σ∞
      </text>
    </svg>
  );
}
export default function App() {
  const [form, setForm] = useState(DEMO);
  const [job, setJob] = useState<JobView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [counter, setCounter] = useState(0);
  const [startedAt, setStartedAt] = useState<number | null>(null);
  const [elapsed, setElapsed] = useState(0);

  // Пока задача считается, спрашиваем сервер каждые полсекунды.
  useEffect(() => {
    if (!job || job.status === "done" || job.status === "failed") return;
    const timer = setTimeout(async () => {
      const response = await fetch(`${API}/runs/${job.id}`);
      setJob(await response.json());
    }, 500);
    return () => clearTimeout(timer);
  }, [job]);
const busy = job !== null && job.status !== "done" && job.status !== "failed";
  useEffect(() => {
  if (!busy || startedAt === null) return;

  const timer = setInterval(() => {
    setElapsed((Date.now() - startedAt) / 1000);
  }, 100);

  return () => clearInterval(timer);
  }, [busy, startedAt]);

  async function run() {
    setError(null);
    setJob(null);
    setCounter(counter + 1);
    setStartedAt(Date.now());
    setElapsed(0);
    const response = await fetch(`${API}/runs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(toSpec(form)),
    });

    if (!response.ok) {
      setError(JSON.stringify((await response.json()).detail));
      return;
    }
    setJob(await response.json());
  }

  const field = (
    name: keyof typeof DEMO,
    label: string,
    letter: string,
    unit: string,
  ) => (
    <>
      <label htmlFor={name}>{label}</label>
      <span className="symbol">{letter}</span>
      <input
        id={name}
        type="number"
        value={form[name]}
        onChange={(event) =>
          setForm({ ...form, [name]: (event.target.value) })
        }
      />
      <span className="unit">{unit}</span>
    </>
  );

  

  return (
    <main className="sheet">
      <header className="sheet-head">
        <span className="sheet-mark">этап 1 из 3 · постановка</span>
        <h1>{TITLE}</h1>
      </header>

      <div className="columns">
        <div className="left">
          <h2 className="section-title">1. Программа нагружения</h2>
          <div className="params">
            {field("stress", "Растяжение на границе", "σ∞", "МПа")}
            {field("hot", "Верх цикла температур", "T_hot", "°C")}
            {field("cold", "Низ цикла температур", "T_cold", "°C")}
            {field("period", "Длительность цикла", "t_c", "с")}
          </div>

          <h2 className="section-title">2. Геометрия</h2>
          <div className="params">
            {field("side", "Сторона пластины", "W · H", "мм")}
            {field("hole", "Радиус отверстия", "r", "мм")}
            {field("thickness", "Толщина", "t", "мм")}
          </div>

          <details className="folded">
            <summary>
              <span className="folded-head">
                <span className="folded-title">3. Материал и закон повреждаемости</span>
                <span className="folded-note">15 параметров · значения проверочной задачи</span>
              </span>
              <span className="folded-toggle" />
            </summary>
            <p className="folded-body">
              Свойства стали и параметры Качанова–Работнова. Редактирование появится позже,
              сейчас используются значения, при которых ресурс измеряется сотнями циклов.
            </p>
          </details>

          <details className="folded">
            <summary>
              <span className="folded-head">
                <span className="folded-title">4. Численные настройки</span>
                <span className="folded-note">влияют на точность и время, не на физику</span>
              </span>
              <span className="folded-toggle" />
            </summary>
            <div className="params folded-body">
              {field("resolution", "Разрешение сетки", "N", "узлов")}
            </div>
          </details>
        </div>

        <div className="right">
          <Drawing side={Number(form.side)} hole={Number(form.hole)} />
          <p className="hint">
            Считается число циклов до потери 10&nbsp;% жёсткости конструкции.
          </p>

          <button className="run" onClick={run} disabled={busy}>
            {busy ? "Считаю…" : "Запустить расчёт"}
          </button>
          {busy && <p className="waiting">считаю… {elapsed.toFixed(1)} с</p>}
          {error && <p className="failure">Постановка отклонена: {error}</p>}

          {job?.status === "done" && job.result && (
            <section className="readout">
              <span className="readout-cap">ресурс до потери 10 % жёсткости</span>
              <div className="readout-value">
                {job.result.blocks_to_criterion.toFixed(0)}
                <span className="readout-unit">циклов</span>
              </div>
              <dl className="cost">
                <dt>расчётов цикла</dt>
                <dd>{job.result.block_evaluations}</dd>
                <dt>прыжков отклонено</dt>
                <dd>{job.result.rejected_steps}</dd>
                <dt>время счёта</dt>
                <dd>{job.result.seconds.toFixed(1)} с</dd>
                <dt>источник</dt>
                <dd>{job.from_cache ? "кеш" : "эталонный МКЭ"}</dd>
              </dl>
            </section>
          )}

          {job?.status === "failed" && (
            <p className="failure">Расчёт упал: {job.error}</p>
          )}

          <p className="session">расчётов за сессию: {counter}</p>
        </div>
      </div>

      <footer className="sheet-foot">
        <span>lattice · связанная термо-механо-деградационная задача</span>
      </footer>
    </main>
  );
}