from __future__ import annotations
import random
from dataclasses import dataclass
from typing import List, Tuple

ACTIONS = ["UP", "RIGHT", "DOWN", "LEFT"]

@dataclass
class GameState:
    board: List[int]  # len=16
    score: int
    over: bool

def _empty_idxs(board: List[int]) -> List[int]:
    return [i for i, v in enumerate(board) if v == 0]

def _spawn(board: List[int], rng: random.Random) -> None:
    empties = _empty_idxs(board)
    if not empties:
        return
    idx = rng.choice(empties)
    board[idx] = 2 if rng.random() < 0.9 else 4

def init_game(rng: random.Random) -> GameState:
    board = [0] * 16
    _spawn(board, rng)
    _spawn(board, rng)
    return GameState(board=board, score=0, over=False)

def max_tile(board: List[int]) -> int:
    return max(board) if board else 0

def can_move(board: List[int]) -> bool:
    if _empty_idxs(board):
        return True
    for r in range(4):
        for c in range(4):
            v = board[r*4+c]
            if c+1 < 4 and v == board[r*4+(c+1)]:
                return True
            if r+1 < 4 and v == board[(r+1)*4+c]:
                return True
    return False

def _get_row(board: List[int], r: int) -> List[int]:
    return [board[r*4+0], board[r*4+1], board[r*4+2], board[r*4+3]]

def _set_row(board: List[int], r: int, row: List[int]) -> None:
    board[r*4+0], board[r*4+1], board[r*4+2], board[r*4+3] = row

def _get_col(board: List[int], c: int) -> List[int]:
    return [board[c+0], board[c+4], board[c+8], board[c+12]]

def _set_col(board: List[int], c: int, col: List[int]) -> None:
    board[c+0], board[c+4], board[c+8], board[c+12] = col

def _compress_merge(line: List[int]) -> Tuple[List[int], int]:
    nonzero = [x for x in line if x != 0]
    out: List[int] = []
    gained = 0
    i = 0
    while i < len(nonzero):
        if i+1 < len(nonzero) and nonzero[i] == nonzero[i+1]:
            merged = nonzero[i] * 2
            out.append(merged)
            gained += merged
            i += 2
        else:
            out.append(nonzero[i])
            i += 1
    while len(out) < 4:
        out.append(0)
    return out, gained

def step(state: GameState, action_idx: int, rng: random.Random) -> Tuple[GameState, float, bool]:
    action = ACTIONS[action_idx]
    prev = state.board[:]
    board = state.board[:]
    score = state.score
    moved = False
    gained_total = 0

    def apply_line(line: List[int]) -> List[int]:
        nonlocal gained_total
        out, gained = _compress_merge(line)
        gained_total += gained
        return out

    if action == "LEFT":
        for r in range(4):
            row = _get_row(board, r)
            new_row = apply_line(row)
            if row != new_row:
                moved = True
            _set_row(board, r, new_row)

    elif action == "RIGHT":
        for r in range(4):
            row = list(reversed(_get_row(board, r)))
            new_row = list(reversed(apply_line(row)))
            if _get_row(board, r) != new_row:
                moved = True
            _set_row(board, r, new_row)

    elif action == "UP":
        for c in range(4):
            col = _get_col(board, c)
            new_col = apply_line(col)
            if col != new_col:
                moved = True
            _set_col(board, c, new_col)

    elif action == "DOWN":
        for c in range(4):
            col = list(reversed(_get_col(board, c)))
            new_col = list(reversed(apply_line(col)))
            if _get_col(board, c) != new_col:
                moved = True
            _set_col(board, c, new_col)

    if not moved:
        return GameState(board=prev, score=state.score, over=state.over), -0.5, False

    score += gained_total
    _spawn(board, rng)
    over = not can_move(board)
    reward = (gained_total / 8.0) if gained_total > 0 else -0.05
    return GameState(board=board, score=score, over=over), reward, True

def valid_action_mask(state: GameState, rng: random.Random) -> List[bool]:
    board = state.board
    mask = []
    for a in range(4):
        s2, _, moved = step(GameState(board=board, score=state.score, over=state.over), a, rng=random.Random(12345))
        mask.append(moved)
    return mask
