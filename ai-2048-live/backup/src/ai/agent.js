import * as tf from "@tensorflow/tfjs";
import { heuristicMove, ACTIONS } from "../game/game2048";

// Encode board -> float32[16] com log2 normalizado (0 vazio)
export function encode(board) {
  const out = new Float32Array(16);
  for (let i=0;i<16;i++){
    const v = board[i];
    out[i] = v === 0 ? 0 : (Math.log2(v) / 15); // 2^15 ~ 32768
  }
  return out;
}

export function createModel() {
  const model = tf.sequential();
  model.add(tf.layers.dense({ inputShape: [16], units: 128, activation: "relu" }));
  model.add(tf.layers.dense({ units: 64, activation: "relu" }));
  model.add(tf.layers.dense({ units: 4 })); // logits
  model.compile({
    optimizer: tf.train.adam(1e-3),
    loss: tf.losses.sparseCategoricalCrossentropy,
    metrics: ["accuracy"],
  });
  return model;
}

// Elite buffer: só guarda trajetórias de episódios bons
export class EliteBuffer {
  constructor(maxSamples = 20000) {
    this.maxSamples = maxSamples;
    this.x = []; // Float32Array(16)
    this.y = []; // action int
  }
  addTrajectory(traj) {
    for (const t of traj) {
      this.x.push(t.x);
      this.y.push(t.a);
    }
    // trim
    if (this.x.length > this.maxSamples) {
      const overflow = this.x.length - this.maxSamples;
      this.x.splice(0, overflow);
      this.y.splice(0, overflow);
    }
  }
  size() { return this.x.length; }
  sampleBatch(batchSize = 256) {
    const n = this.x.length;
    if (n === 0) return null;
    const idxs = [];
    for (let i=0;i<batchSize;i++) idxs.push((Math.random()*n)|0);

    const xb = new Float32Array(batchSize*16);
    const yb = new Int32Array(batchSize);

    for (let i=0;i<batchSize;i++){
      const x = this.x[idxs[i]];
      xb.set(x, i*16);
      yb[i] = this.y[idxs[i]];
    }

    const X = tf.tensor2d(xb, [batchSize,16]);
    const Y = tf.tensor1d(yb, "int32");
    return { X, Y };
  }
}

// Policy: escolhe ação com softmax, com máscara de ações inválidas
export async function policyAction(model, state, validMask, temperature=1.0) {
  const x = tf.tensor2d(encode(state.board), [1,16]);
  const logits = model.predict(x);
  const scaled = tf.div(logits, tf.scalar(Math.max(1e-6, temperature)));

  const probs = tf.softmax(scaled);
  const p = await probs.data();

  x.dispose(); logits.dispose(); scaled.dispose(); probs.dispose();

  // aplica máscara
  let sum = 0;
  const pm = new Float32Array(4);
  for (let a=0;a<4;a++){
    pm[a] = validMask[a] ? p[a] : 0;
    sum += pm[a];
  }
  if (sum <= 0) {
    // fallback: pega qualquer válida
    const valids = [];
    for (let a=0;a<4;a++) if (validMask[a]) valids.push(a);
    return { action: valids.length ? valids[(Math.random()*valids.length)|0] : 0, probs: Array.from(p) };
  }
  // normalize
  for (let a=0;a<4;a++) pm[a] /= sum;

  // sample
  let r = Math.random();
  for (let a=0;a<4;a++){
    r -= pm[a];
    if (r <= 0) return { action: a, probs: Array.from(pm) };
  }
  return { action: 3, probs: Array.from(pm) };
}

// Seed: gera dataset com heurística
export async function seedWithHeuristic(buffer, playEpisodeFn, episodes=50, eliteScore=500) {
  for (let i=0;i<episodes;i++){
    const result = await playEpisodeFn({ mode: "heuristic" });
    if (result.score >= eliteScore) buffer.addTrajectory(result.traj);
  }
}

// Train step no buffer
export async function trainOnBuffer(model, buffer, batchSize=256, steps=1) {
  let last = null;
  for (let i=0;i<steps;i++){
    const batch = buffer.sampleBatch(batchSize);
    if (!batch) return null;
    const { X, Y } = batch;
    last = await model.fit(X, Y, { epochs: 1, batchSize, shuffle: true });
    X.dispose(); Y.dispose();
  }
  return last;
}
