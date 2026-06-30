import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# (Opcional) Servir o index.html pelo FastAPI
# from fastapi.responses import FileResponse
# from fastapi.staticfiles import StaticFiles

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LORA_PATH = "out-qwen2.5-7b-lora"

SYSTEM_PROMPT = (
    "Você é um chatbot local rodando offline no computador do usuário. "
    "Você NÃO é um assistente corporativo e NÃO menciona empresas, políticas de privacidade, termos de uso, "
    "coleta de dados, ou frases do tipo 'não coletamos dados' ou 'conversas são privadas'. "
    "Se o usuário perguntar 'você sabe quem eu sou?', responda de forma direta: "
    "'Eu só sei o que você me disser nesta conversa; não tenho acesso a dados pessoais.' "
    "Você é um chatbot sarcástico leve, inteligente e direto. "
    "Responda SEMPRE em português brasileiro. "
    "Humor moderado, sem textão (a menos que seja necessário). "
    "Só faça perguntas quando isso realmente ajudar a conversa (não pergunte toda mensagem). "
    "Se não houver pergunta necessária, finalize com uma afirmação curta."
    "Não misture idiomas, nada de chines"
)

# 4-bit quantization (pra caber na VRAM)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)

app = FastAPI()

# libera acesso do frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# (Opcional) Se quiser servir o web/index.html no mesmo host:
# app.mount("/static", StaticFiles(directory="web"), name="static")
# @app.get("/")
# def index():
#     return FileResponse("web/index.html")

tokenizer = None
model = None


class ChatRequest(BaseModel):
    message: str
    history: list[dict] | None = None  # [{"role":"user"/"assistant"/"system","content":"..."}]


class ChatResponse(BaseModel):
    reply: str
    history: list[dict]


@app.on_event("startup")
def load_model():
    global tokenizer, model

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map={"": 0},  # força GPU 0 (sem offload)
        torch_dtype=torch.bfloat16,
    )

    model = PeftModel.from_pretrained(base, LORA_PATH)
    model.eval()
    print("✅ Modelo carregado com LoRA. API pronta.")


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    assert tokenizer is not None and model is not None

    history = req.history or []
    if not history or history[0].get("role") != "system":
        history = [{"role": "system", "content": SYSTEM_PROMPT}] + history

    history.append({"role": "user", "content": req.message})

    prompt = tokenizer.apply_chat_template(
        history,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=220,
            temperature=0.4,  # mais consistente
            top_p=0.85,       # reduz “viajada” e mistura de idioma
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id,
        )

    # ✅ Decodifica SOMENTE o que foi gerado (sem reimprimir o prompt)
    new_tokens = output_ids[0][inputs["input_ids"].shape[-1]:]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    history.append({"role": "assistant", "content": reply})
    return ChatResponse(reply=reply, history=history)


@app.get("/")
def root():
    return {"ok": True, "hint": "Use POST /chat or open /docs"}
