import { useEffect, useState } from "react";
import type { components } from "./api-types";

type JobView = components["schemas"]["JobView"];

const API = "http://127.0.0.1:8000";

export default function App() {
  const [alive, setAlive] = useState<boolean | null>(null);
  const [job, setJob] = useState<JobView | null>(null);

  useEffect(() => {
    fetch(`${API}/health`)
      .then((response) => setAlive(response.ok))
      .catch(() => setAlive(false));
  }, []);

  async function run() {
    const response = await fetch(`${API}/runs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mesh: { resolution: 17 } }),
    });
    setJob(await response.json());
  }

  return (
    <main style={{ fontFamily: "system-ui", padding: 32 }}>
      <h1>lattice</h1>
      <p>сервер: {alive === null ? "проверяю" : alive ? "на связи" : "недоступен"}</p>
      <button onClick={run}>Запустить расчёт</button>
      <pre>{job ? JSON.stringify(job, null, 2) : "задача не отправлена"}</pre>
    </main>
  );
}