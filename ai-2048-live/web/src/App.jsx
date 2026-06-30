import React, { useEffect, useRef, useState } from "react";
import Board from "./components/Board.jsx";

const ACTIONS = ["UP", "RIGHT", "DOWN", "LEFT"];
const WS_URL = "ws://127.0.0.1:8000/ws";

function fmt(n){ return (n ?? 0).toLocaleString("pt-BR"); }

export default function App(){
  const wsRef = useRef(null);

  const [connected, setConnected] = useState(false);
  const [device, setDevice] = useState("-");
  const [running, setRunning] = useState(false);

  const [board, setBoard] = useState(Array(16).fill(0));
  const [score, setScore] = useState(0);
  const [stats, setStats] = useState(null);
  const [probs, setProbs] = useState([0,0,0,0]);

  const [realtime, setRealtime] = useState(true);
  const [speedMs, setSpeedMs] = useState(25);
  const [temperature, setTemperature] = useState(1.0);
  const [eps, setEps] = useState(0.15);
  const [eliteScore, setEliteScore] = useState(700);
  const [eliteMinTile, setEliteMinTile] = useState(256);

  useEffect(() => {
    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onopen = () => setConnected(true);
    ws.onclose = () => setConnected(false);
    ws.onerror = () => setConnected(false);

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);

      if (msg.type === "hello") {
        setDevice(msg.device);
        setStats(msg.stats);
        setRealtime(msg.stats.realtime);
        setSpeedMs(msg.stats.speed_ms);
        setTemperature(msg.stats.temperature);
        setEps(msg.stats.eps);
        setEliteScore(msg.stats.elite_score);
        setEliteMinTile(msg.stats.elite_min_tile);
        return;
      }

      if (msg.type === "frame") {
        setBoard(msg.board);
        setScore(msg.score);
        if (msg.probs) setProbs(msg.probs);
        setStats(msg.stats);
        return;
      }

      if (msg.type === "stats") {
        setStats(msg.stats);
      }
    };

    return () => ws.close();
  }, []);

  function send(obj){
    const ws = wsRef.current;
    if (!ws || ws.readyState !== 1) return;
    ws.send(JSON.stringify(obj));
  }

  function start(){ setRunning(true); send({ cmd: "start" }); }
  function pause(){ setRunning(false); send({ cmd: "pause" }); }
  function reset(){
    setRunning(false);
    send({ cmd: "reset", temperature, eps, elite_score: eliteScore, elite_min_tile: eliteMinTile });
  }

  useEffect(() => {
    if (!connected) return;
    send({ cmd: "set", realtime, speed_ms: speedMs, temperature, eps, elite_score: eliteScore, elite_min_tile: eliteMinTile });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [realtime, speedMs, temperature, eps, eliteScore, eliteMinTile, connected]);

  return (
    <div className="wrap">
      <header className="top">
        <div>
          <h1>2048 — IA ao vivo (Python + PyTorch)</h1>
          <p className="sub">
            WS: <b>{connected ? "conectado" : "desconectado"}</b> • device: <b>{device}</b> • url: <span className="mono">{WS_URL}</span>
          </p>
        </div>
        <div className="btns">
          {!running ? <button onClick={start} disabled={!connected}>Start</button> : <button onClick={pause} disabled={!connected}>Pause</button>}
          <button onClick={reset} disabled={!connected}>Reset</button>
        </div>
      </header>

      <main className="grid">
        <section className="card">
          <h2>Board</h2>
          <Board board={board} />
          <div className="row">
            <div className="pill">Score: <b className="mono">{fmt(score)}</b></div>
            <div className="pill">Episode: <b className="mono">{fmt(stats?.episode)}</b></div>
          </div>
          <p className="small">
            realtime = ver as jogadas; desligue pra treinar mais rápido.
          </p>
        </section>

        <section className="card">
          <h2>Stats</h2>
          <div className="stats">
            <Stat k="Best score" v={fmt(stats?.best_score)} />
            <Stat k="Best tile" v={stats?.best_tile ?? "-"} />
            <Stat k="Last score" v={fmt(stats?.last_score)} />
            <Stat k="Last tile" v={stats?.last_tile ?? "-"} />
            <Stat k="Elite buffer" v={fmt(stats?.elite_buffer)} />
            <Stat k="Loss" v={stats?.last_loss != null ? stats.last_loss.toFixed(4) : "-"} />
            <Stat k="Acc" v={stats?.last_acc != null ? (stats.last_acc*100).toFixed(1)+"%" : "-"} />
            <Stat k="Elite last" v={stats?.elite_added_last ? "yes" : "no"} />
          </div>

          <h3 style={{marginTop: 14}}>Policy (probs)</h3>
          <div className="probs">
            {ACTIONS.map((a, i) => (
              <div key={a} className="probRow">
                <div className="mono">{a}</div>
                <div className="bar"><div className="fill" style={{ width: `${Math.round((probs[i]||0)*100)}%` }} /></div>
                <div className="mono">{((probs[i]||0)*100).toFixed(1)}%</div>
              </div>
            ))}
          </div>

          <h3 style={{marginTop: 14}}>Controls</h3>
          <div className="controls">
            <label><input type="checkbox" checked={realtime} onChange={e => setRealtime(e.target.checked)} /> realtime</label>

            <label>
              speed_ms <span className="mono">{speedMs}</span>
              <input type="range" min="0" max="120" step="1" value={speedMs} onChange={e => setSpeedMs(Number(e.target.value))} />
            </label>

            <label>
              temperature <span className="mono">{temperature.toFixed(2)}</span>
              <input type="range" min="0.2" max="2.0" step="0.05" value={temperature} onChange={e => setTemperature(Number(e.target.value))} />
            </label>

            <label>
              eps <span className="mono">{eps.toFixed(2)}</span>
              <input type="range" min="0.0" max="0.6" step="0.01" value={eps} onChange={e => setEps(Number(e.target.value))} />
            </label>

            <label>
              elite_score <span className="mono">{eliteScore}</span>
              <input type="range" min="200" max="4000" step="50" value={eliteScore} onChange={e => setEliteScore(Number(e.target.value))} />
            </label>

            <label>
              elite_min_tile <span className="mono">{eliteMinTile}</span>
              <input type="range" min="64" max="1024" step="64" value={eliteMinTile} onChange={e => setEliteMinTile(Number(e.target.value))} />
            </label>
          </div>
        </section>
      </main>
    </div>
  );
}

function Stat({k, v}){
  return (
    <div className="stat">
      <div className="k">{k}</div>
      <div className="v mono">{v}</div>
    </div>
  );
}
