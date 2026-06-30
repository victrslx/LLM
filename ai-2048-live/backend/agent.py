from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional, Deque
from collections import deque
import math
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from game2048 import GameState, valid_action_mask, step, init_game, max_tile

def encode(board: List[int]) -> np.ndarray:
    x = np.zeros((16,), dtype=np.float32)
    for i, v in enumerate(board):
        if v == 0:
            x[i] = 0.0
        else:
            x[i] = (math.log2(v) / 15.0)
    return x

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 128)
        self.fc2 = nn.Linear(128, 64)
        self.out = nn.Linear(64, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)

@dataclass
class StepSample:
    x: np.ndarray
    a: int

class EliteBuffer:
    def __init__(self, capacity_steps: int = 40000):
        self.capacity = capacity_steps
        self.x: Deque[np.ndarray] = deque()
        self.y: Deque[int] = deque()

    def add_trajectory(self, traj: List[StepSample]) -> None:
        for t in traj:
            self.x.append(t.x)
            self.y.append(int(t.a))
        while len(self.x) > self.capacity:
            self.x.popleft()
            self.y.popleft()

    def size(self) -> int:
        return len(self.x)

    def sample_batch(self, batch_size: int, rng: random.Random) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        n = len(self.x)
        if n < batch_size:
            return None
        idxs = [rng.randrange(n) for _ in range(batch_size)]
        xb = np.stack([self.x[i] for i in idxs]).astype(np.float32)
        yb = np.array([self.y[i] for i in idxs], dtype=np.int64)
        X = torch.from_numpy(xb)
        Y = torch.from_numpy(yb)
        return X, Y

@dataclass
class AgentConfig:
    temperature: float = 1.0
    eps: float = 0.15
    elite_score: int = 700
    elite_min_tile: int = 256
    max_steps_per_episode: int = 5000
    train_batch: int = 512
    train_steps: int = 4
    lr: float = 1e-3

class Agent:
    def __init__(self, device: torch.device, cfg: AgentConfig):
        self.device = device
        self.cfg = cfg
        self.net = Net().to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        self.buffer = EliteBuffer()
        self.last_loss: Optional[float] = None
        self.last_acc: Optional[float] = None
        self.net.eval()

    @torch.no_grad()
    def policy(self, state: GameState, mask: List[bool], rng: random.Random) -> Tuple[int, List[float]]:
        valid_actions = [i for i, ok in enumerate(mask) if ok]
        if not valid_actions:
            return 0, [0, 0, 0, 0]

        if rng.random() < self.cfg.eps:
            a = rng.choice(valid_actions)
            probs = [0.0] * 4
            probs[a] = 1.0
            return a, probs

        x = torch.from_numpy(encode(state.board)).float().to(self.device).unsqueeze(0)
        logits = self.net(x).squeeze(0)

        masked = logits.clone()
        for i, ok in enumerate(mask):
            if not ok:
                masked[i] = -1e9

        temp = max(1e-6, float(self.cfg.temperature))
        probs_t = F.softmax(masked / temp, dim=0)
        probs = probs_t.detach().cpu().numpy().astype(np.float32)

        a = int(np.random.choice(4, p=probs))
        if not mask[a]:
            a = rng.choice(valid_actions)
        return a, probs.tolist()

    def play_episode(self, rng: random.Random) -> Tuple[int, int, List[StepSample]]:
        state = init_game(rng)
        traj: List[StepSample] = []
        steps = 0
        while not state.over and steps < self.cfg.max_steps_per_episode:
            mask = valid_action_mask(state, rng)
            a, _ = self.policy(state, mask, rng)
            traj.append(StepSample(x=encode(state.board), a=a))
            state, _, _ = step(state, a, rng)
            steps += 1
        return state.score, max_tile(state.board), traj

    def maybe_add_elite(self, score: int, mxtile: int, traj: List[StepSample]) -> bool:
        is_elite = (score >= self.cfg.elite_score) or (mxtile >= self.cfg.elite_min_tile)
        if is_elite:
            self.buffer.add_trajectory(traj)
        return is_elite

    def train(self, rng: random.Random) -> None:
        if self.buffer.size() < self.cfg.train_batch:
            return

        self.net.train()
        losses = []
        correct = 0
        total = 0

        for _ in range(self.cfg.train_steps):
            batch = self.buffer.sample_batch(self.cfg.train_batch, rng)
            if batch is None:
                break
            X, Y = batch
            X = X.to(self.device)
            Y = Y.to(self.device)

            logits = self.net(X)
            loss = F.cross_entropy(logits, Y)

            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
            self.opt.step()

            losses.append(float(loss.item()))
            with torch.no_grad():
                pred = torch.argmax(logits, dim=1)
                correct += int((pred == Y).sum().item())
                total += int(Y.numel())

        if losses:
            self.last_loss = sum(losses) / len(losses)
        if total > 0:
            self.last_acc = correct / total

        self.net.eval()
