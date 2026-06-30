from __future__ import annotations
import asyncio
import json
import random

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

import torch

from agent import Agent, AgentConfig

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = AgentConfig()
agent = Agent(device=device, cfg=cfg)

print(f"[backend] device={device} (cuda_available={torch.cuda.is_available()})")

running = False
speed_ms = 25
realtime = True

episode = 0
best_score = 0
best_tile = 0
last_score = 0
last_tile = 0
elite_added_last = False
last_probs = [0.0, 0.0, 0.0, 0.0]

def snapshot():
    return {
        "episode": episode,
        "best_score": best_score,
        "best_tile": best_tile,
        "last_score": last_score,
        "last_tile": last_tile,
        "elite_buffer": agent.buffer.size(),
        "elite_score": agent.cfg.elite_score,
        "elite_min_tile": agent.cfg.elite_min_tile,
        "temperature": agent.cfg.temperature,
        "eps": agent.cfg.eps,
        "train_batch": agent.cfg.train_batch,
        "train_steps": agent.cfg.train_steps,
        "last_loss": agent.last_loss,
        "last_acc": agent.last_acc,
        "elite_added_last": elite_added_last,
        "realtime": realtime,
        "speed_ms": speed_ms,
    }

async def send_frame(ws: WebSocket, board, score, probs=None):
    await ws.send_text(json.dumps({
        "type": "frame",
        "board": board,
        "score": score,
        "probs": probs,
        "stats": snapshot(),
    }))

async def train_loop(ws: WebSocket):
    global running, episode, best_score, best_tile, last_score, last_tile, elite_added_last, last_probs

    rng = random.Random(1337)

    from game2048 import init_game, valid_action_mask, step, max_tile
    from agent import StepSample, encode

    while True:
        await asyncio.sleep(0.01)
        if not running:
            continue

        state = init_game(rng)
        traj = []
        steps = 0

        while not state.over and steps < agent.cfg.max_steps_per_episode and running:
            mask = valid_action_mask(state, rng)
            a, probs = agent.policy(state, mask, rng)
            last_probs = probs
            traj.append(StepSample(x=encode(state.board), a=a))

            state, _, _ = step(state, a, rng)
            steps += 1

            if realtime:
                await send_frame(ws, state.board, state.score, probs=probs)
                await asyncio.sleep(max(0.0, speed_ms/1000.0))

        episode += 1
        last_score = state.score
        last_tile = max_tile(state.board)

        if last_score > best_score:
            best_score = last_score
        if last_tile > best_tile:
            best_tile = last_tile

        elite_added_last = agent.maybe_add_elite(last_score, last_tile, traj)
        agent.train(rng)

        await send_frame(ws, state.board, state.score, probs=last_probs)

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    global running, speed_ms, realtime
    await ws.accept()
    await ws.send_text(json.dumps({"type": "hello", "stats": snapshot(), "device": str(device)}))

    task = asyncio.create_task(train_loop(ws))

    try:
        while True:
            msg = await ws.receive_text()
            try:
                data = json.loads(msg)
            except Exception:
                continue

            cmd = data.get("cmd")

            if cmd == "start":
                running = True
                await ws.send_text(json.dumps({"type": "stats", "stats": snapshot()}))

            elif cmd == "pause":
                running = False
                await ws.send_text(json.dumps({"type": "stats", "stats": snapshot()}))

            elif cmd == "reset":
                running = False
                global agent, cfg, episode, best_score, best_tile, last_score, last_tile, elite_added_last
                cfg = AgentConfig(
                    temperature=float(data.get("temperature", cfg.temperature)),
                    eps=float(data.get("eps", cfg.eps)),
                    elite_score=int(data.get("elite_score", cfg.elite_score)),
                    elite_min_tile=int(data.get("elite_min_tile", cfg.elite_min_tile)),
                )
                agent = Agent(device=device, cfg=cfg)
                episode = best_score = best_tile = last_score = last_tile = 0
                elite_added_last = False
                await ws.send_text(json.dumps({"type": "stats", "stats": snapshot()}))

            elif cmd == "set":
                if "realtime" in data:
                    realtime = bool(data["realtime"])
                if "speed_ms" in data:
                    speed_ms = int(data["speed_ms"])
                if "temperature" in data:
                    agent.cfg.temperature = float(data["temperature"])
                if "eps" in data:
                    agent.cfg.eps = float(data["eps"])
                if "elite_score" in data:
                    agent.cfg.elite_score = int(data["elite_score"])
                if "elite_min_tile" in data:
                    agent.cfg.elite_min_tile = int(data["elite_min_tile"])
                await ws.send_text(json.dumps({"type": "stats", "stats": snapshot()}))

    except WebSocketDisconnect:
        pass
    finally:
        task.cancel()
