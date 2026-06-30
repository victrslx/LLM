// 2048 minimal + rápido (4x4). Estado = array length 16.
// Regras: move, merge, spawn.
// Sem animação: foco em aprendizado.

export const ACTIONS = ["UP", "RIGHT", "DOWN", "LEFT"];

const SIZE = 4;

function clone(a) { return a.slice(); }

function randChoice(arr) { return arr[(Math.random() * arr.length) | 0]; }

function emptyIndices(board) {
  const out = [];
  for (let i = 0; i < 16; i++) if (board[i] === 0) out.push(i);
  return out;
}

function spawn(board) {
  const empties = emptyIndices(board);
  if (empties.length === 0) return board;
  const idx = randChoice(empties);
  const val = Math.random() < 0.9 ? 2 : 4;
  board[idx] = val;
  return board;
}

function getRow(board, r) {
  return [board[r*4+0], board[r*4+1], board[r*4+2], board[r*4+3]];
}
function setRow(board, r, row) {
  board[r*4+0]=row[0]; board[r*4+1]=row[1]; board[r*4+2]=row[2]; board[r*4+3]=row[3];
}
function getCol(board, c) {
  return [board[c+0], board[c+4], board[c+8], board[c+12]];
}
function setCol(board, c, col) {
  board[c+0]=col[0]; board[c+4]=col[1]; board[c+8]=col[2]; board[c+12]=col[3];
}

function compressAndMerge(line) {
  // remove zeros
  const nonzero = line.filter(x => x !== 0);
  let scoreGain = 0;
  const out = [];
  for (let i = 0; i < nonzero.length; i++) {
    if (i+1 < nonzero.length && nonzero[i] === nonzero[i+1]) {
      const merged = nonzero[i] * 2;
      out.push(merged);
      scoreGain += merged;
      i++;
    } else {
      out.push(nonzero[i]);
    }
  }
  while (out.length < 4) out.push(0);
  return { out, scoreGain };
}

function arraysEqual(a,b){ for(let i=0;i<a.length;i++) if(a[i]!==b[i]) return false; return true; }

export function canMove(board) {
  if (emptyIndices(board).length > 0) return true;
  // check merges
  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      const v = board[r*4+c];
      if (c+1 < SIZE && v === board[r*4+(c+1)]) return true;
      if (r+1 < SIZE && v === board[(r+1)*4+c]) return true;
    }
  }
  return false;
}

export function maxTile(board) {
  let m = 0;
  for (const v of board) if (v > m) m = v;
  return m;
}

export function initGame() {
  let board = Array(16).fill(0);
  board = spawn(board);
  board = spawn(board);
  return { board, score: 0, over: false };
}

export function stepGame(state, actionIndex) {
  const action = ACTIONS[actionIndex];
  const prev = clone(state.board);
  let board = clone(state.board);
  let score = state.score;
  let moved = false;
  let gained = 0;

  const applyLine = (line) => {
    const { out, scoreGain } = compressAndMerge(line);
    gained += scoreGain;
    return out;
  };

  if (action === "LEFT") {
    for (let r=0;r<4;r++){
      const row = getRow(board,r);
      const newRow = applyLine(row);
      if (!arraysEqual(row,newRow)) moved = true;
      setRow(board,r,newRow);
    }
  } else if (action === "RIGHT") {
    for (let r=0;r<4;r++){
      const row = getRow(board,r).reverse();
      const newRow = applyLine(row).reverse();
      const orig = getRow(board,r);
      if (!arraysEqual(orig,newRow)) moved = true;
      setRow(board,r,newRow);
    }
  } else if (action === "UP") {
    for (let c=0;c<4;c++){
      const col = getCol(board,c);
      const newCol = applyLine(col);
      if (!arraysEqual(col,newCol)) moved = true;
      setCol(board,c,newCol);
    }
  } else if (action === "DOWN") {
    for (let c=0;c<4;c++){
      const col = getCol(board,c).reverse();
      const newCol = applyLine(col).reverse();
      const orig = getCol(board,c);
      if (!arraysEqual(orig,newCol)) moved = true;
      setCol(board,c,newCol);
    }
  }

  if (!moved) {
    // movimento inválido: penaliza levemente (pra IA aprender a não spammar)
    return {
      ...state,
      reward: -0.5,
      moved: false,
      board: prev,
    };
  }

  score += gained;
  board = spawn(board);

  const over = !canMove(board);
  const reward = gained > 0 ? gained / 8 : -0.05; // merges bons -> reward >0

  return { board, score, over, reward, moved: true };
}

// Heurística simples pra "seed" (não é boa, mas já ajuda):
// - prioriza movimentos que geram mais merges imediatos e evitam inválidos
export function heuristicMove(state) {
  let bestA = 0;
  let best = -1e9;
  for (let a=0;a<4;a++){
    const ns = stepGame({ board: state.board, score: state.score, over: state.over }, a);
    if (!ns.moved) continue;
    const empties = ns.board.filter(v=>v===0).length;
    const m = maxTile(ns.board);
    const val = ns.reward + empties*0.02 + Math.log2(Math.max(2,m))*0.01;
    if (val > best) { best = val; bestA = a; }
  }
  return best;
}
