# ai-2048-live (React + Vite) + Python (FastAPI + PyTorch)

UI em React (Vite) + backend Python com WebSocket que:
- simula partidas de 2048
- treina uma rede neural (PyTorch) com **elite replay** (Cross-Entropy Method)
- transmite em tempo real (board + stats + probs)

## Requisitos
- Node 18+ (ou 20+)
- Python 3.10+ (recomendado 3.11)
- Para GPU (RTX 4070 Ti Super): instale PyTorch com CUDA pelo comando do site oficial do PyTorch (o comando muda com o tempo).

## Como rodar

### 1) Backend
```bash
cd backend
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
pip install -r requirements.txt

# IMPORTANTE: instale o PyTorch CUDA correto (substitui o torch da requirements se necessário)
# Veja pytorch.org/get-started/locally
# Exemplo (pode mudar):
# pip install torch --index-url https://download.pytorch.org/whl/cu121

python -m uvicorn app:app --reload --port 8000
```

### 2) Frontend (React)
Em outro terminal:
```bash
cd web
npm install
npm run dev
```

Abra: http://localhost:5173

## Dicas
- Se o WS não conectar, confira se o backend está em `localhost:8000`.
- Para ver se está usando GPU: o backend loga `device=cuda` no startup.
