import React, { useEffect, useMemo, useRef, useState } from "react";
import { initGame, stepGame, maxTile, heuristicMove, ACTIONS } from "./game/game2048";
import { createModel, EliteBuffer, encode, policyAction, seedWithHeuristic, trainOnBuffer } from "./ai/agent";

function fmt(n){ return n.toLocaleString("pt-BR"); }

export default function App(){
  const modelRef = useRef(null);
  const bufferRef = useRef(new EliteBuffer(25000));

  const [game, setGame] = useState(() => initGame());
  const [running, setRunning] = useState(false);
  const [speedMs, setSpeedMs] = useState(60);
  const [episode, setEpisode] = useState(0);

  const [lastLoss, setLastLoss] = useState(null);
  const [lastAcc, setLastAcc] = useState(null);
  const [bufferSize, setBufferSize] = useState(0);

  const [lastProbs, setLastProbs] = useState([0,0,0,0]);
  const [eliteCut, setEliteCut] = useState(700); // score mínimo pra virar "elite"
  const [temp, setTemp] = useState(1.0);

  useEffect(() => {
    modelRef.current = createModel();
  }, []);

  function reset(){
    setGame(initGame());
    setRunning(false);
    setLastProbs([0,0,0,0]);
  }

  async function validMaskFor(state){
    const mask = [false,false,false,false];
    for (let a=0;a<4;a++){
      const ns = stepGame({ board: state.board, score: state.score, over: state.over }, a);
      mask[a] = !!ns.moved;
    }
    return mask;
  }

  // uma partida “autoplay” retorna traj (state->action) e score final
  async function playEpisode({ mode="policy" } = {}){
    let s = initGame();
    let traj = [];
    let steps = 0;

    while (!s.over && steps < 5000){
      const mask = await validMaskFor(s);

      let action, probs;
      if (mode === "heuristic"){
        action = heuristicMove(s);
        probs = null;
      } else {
        const out = await policyAction(modelRef.current, s, mask, temp);
        action = out.action;
        probs = out.probs;
        setLastProbs(probs);
      }

      // registra
      traj.push({ x: encode(s.board), a: action });

      s = stepGame(s, action);
      steps++;
    }

    return { score: s.score, max: maxTile(s.board), traj };
  }

  // loop ao vivo (joga 1 episódio, decide se é elite, treina, repete)
  useEffect(() => {
    if (!running) return;

    let cancelled = false;

    const tick = async () => {
      // roda 1 episódio completo rapidamente (sem animar cada step)
      const res = await playEpisode({ mode: "policy" });

      if (cancelled) return;

      setEpisode(e => e + 1);

      // elite rule: score >= eliteCut OU max tile >= 256
      const isElite = (res.score >= eliteCut) || (res.max >= 256);

      if (isElite) {
        bufferRef.current.addTrajectory(res.traj);
        setBufferSize(bufferRef.current.size());
      }

      // atualiza UI com um “estado final” só pra você ver score/max tile
      setGame({ board: Array(16).fill(0), score: res.score, over: true, max: res.max });

      // treina um pouco se já tiver dados
      if (bufferRef.current.size() >= 512) {
        const hist = await trainOnBuffer(modelRef.current, bufferRef.current, 256, 2);
        const loss = hist?.history?.loss?.at(-1);
        const acc = hist?.history?.acc?.at(-1) ?? hist?.history?.accuracy?.at(-1);
        if (loss != null) setLastLoss(loss);
        if (acc != null) setLastAcc(acc);
      }

      // espera e roda outra
      setTimeout(() => { if (!cancelled) tick(); }, speedMs);
    };

    tick();

    return () => { cancelled = true; };
  }, [running, speedMs, eliteCut, temp]);

  async function onSeed(){
    setRunning(false);
    // gera “bons exemplos” via heurística
    await seedWithHeuristic(bufferRef.current, playEpisode, 60, 600);
    setBufferSize(bufferRef.current.size());
  }

  return (
    <div className="wrap">
      <header className="top">
        <div>
          <h1>2048 — IA aprende ao vivo (Elite Replay)</h1>
          <p className="sub">Ela joga várias partidas; guarda só as melhores e aprende a imitar.</p>
        </div>

        <div className="controls">
          <button onClick={() => setRunning(r => !r)}>{running ? "Pause" : "Start"}</button>
          <button onClick={reset}>Reset</button>
          <button onClick={onSeed}>Seed (heurística)</button>

          <label>
            Speed: <span className="mono">{speedMs}ms</span>
            <input type="range" min="0" max="250" value={speedMs} onChange={e => setSpeedMs(Number(e.target.value))}/>
          </label>

          <label>
            Elite score: <span className="mono">{eliteCut}</span>
            <input type="range" min="200" max="3000" step="50" value={eliteCut} onChange={e => setEliteCut(Number(e.target.value))}/>
          </label>

          <label>
            Temperature: <span className="mono">{temp.toFixed(2)}</span>
            <input type="range" min="0.2" max="2.0" step="0.05" value={temp} onChange={e => setTemp(Number(e.target.value))}/>
          </label>
        </div>
      </header>

      <main className="grid">
        <section className="card">
          <h2>Board</h2>
          <BoardMini />
          <div className="small">Aqui é “modo treino rápido” (um episódio por vez). Depois a gente anima passo-a-passo se você quiser.</div>
        </section>

        <section className="card">
          <h2>Stats</h2>
          <div className="stats">
            <Stat k="Episode" v={episode} />
            <Stat k="Last score" v={fmt(game.score)} />
            <Stat k="Max tile" v={game.max ?? "-"} />
            <Stat k="Elite buffer" v={fmt(bufferSize)} />
            <Stat k="Loss" v={lastLoss ? lastLoss.toFixed(4) : "-"} />
            <Stat k="Accuracy" v={lastAcc ? (lastAcc*100).toFixed(1)+"%" : "-"} />
          </div>

          <h3 style={{marginTop:14}}>Policy (probabilidades)</h3>
          <div className="probs">
            {ACTIONS.map((a,i)=>(
              <div key={a} className="probRow">
                <div className="mono">{a}</div>
                <div className="bar">
                  <div className="fill" style={{width: `${Math.round((lastProbs[i]||0)*100)}%`}}/>
                </div>
                <div className="mono">{((lastProbs[i]||0)*100).toFixed(1)}%</div>
              </div>
            ))}
          </div>

          <p className="small" style={{marginTop:10}}>
            Dica: clique <b>Seed (heurística)</b> primeiro pra ela parar de ser completamente aleatória.
          </p>
        </section>
      </main>
    </div>
  );
}

function Stat({k,v}){
  return (
    <div className="stat">
      <div className="k">{k}</div>
      <div className="v mono">{v}</div>
    </div>
  );
}

function BoardMini(){
  // só um placeholder visual; depois a gente anima o board real.
  const cells = Array.from({length:16}, (_,i)=>i);
  return (
    <div className="board">
      {cells.map(i => <div key={i} className="cell" />)}
    </div>
  );
}
