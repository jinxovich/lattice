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
  stress: 70,
  hot: 250,
  cold: 20,
  period: 200,
  side: 100,
  hole: 15,
  thickness: 1.0,
  resolution: 25,
};

/** Перевод из единиц формы в единицы СИ, которых ждёт CaseSpec. */
function toSpec(form: typeof DEMO) {
  return {
    load: {
      far_field_stress: form.stress * 1e6,
      temperature_hot: form.hot + 273.15,
      temperature_cold: form.cold + 273.15,
      period: form.period,
      hold_fraction: 0.6,
    },
    geometry: {
      width: form.side / 1000,
      height: form.side / 1000,
      hole_radius: form.hole / 1000,
      thickness: form.thickness / 1000,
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

export default function App() {
  const [form, setForm] = useState(DEMO);
  const [job, setJob] = useState<JobView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [counter, setCounter] = useState(0);

  // Пока задача считается, спрашиваем сервер каждые полсекунды.
  useEffect(() => {
    if (!job || job.status === "done" || job.status === "failed") return;
    const timer = setTimeout(async () => {
      const response = await fetch(`${API}/runs/${job.id}`);
      setJob(await response.json());
    }, 500);
    return () => clearTimeout(timer);
  }, [job]);

  async function run() {
    setError(null);
    setJob(null);
    setCounter(counter + 1);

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
          setForm({ ...form, [name]: Number(event.target.value) })
        }
      />
      <span className="unit">{unit}</span>
    </>
  );

  const busy = job !== null && job.status !== "done" && job.status !== "failed";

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
          <p className="hint">
            Считается число циклов до потери 10&nbsp;% жёсткости конструкции.
          </p>

          <button className="run" onClick={run} disabled={busy}>
            {busy ? "Считаю…" : "Запустить расчёт"}
          </button>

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
        <span>верифицировано против точных решений · не валидировано по испытаниям</span>
      </footer>
    </main>
  );
}