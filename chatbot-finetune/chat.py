import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LORA_PATH = "out-qwen2.5-7b-lora"

# 4-bit quantization (pra caber na VRAM sem offload)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map={"": 0},          # força GPU 0 (sem offload)
    torch_dtype=torch.bfloat16,
)

model = PeftModel.from_pretrained(model, LORA_PATH)
model.eval()

SYSTEM_PROMPT = (
    "Você é um chatbot sarcástico leve, inteligente e direto. "
    "Humor moderado, evita textão, e termina com uma pergunta curta."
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

history = [{"role": "system", "content": SYSTEM_PROMPT}]

print("Bot iniciado. Digite 'sair' para encerrar.\n")

while True:
    user = input("Você: ").strip()
    if user.lower() == "sair":
        break

    history.append({"role": "user", "content": user})

    prompt = tokenizer.apply_chat_template(
        history,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=180,
            temperature=0.5,
            top_p=0.9,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id,
        )

    text = tokenizer.decode(output[0], skip_special_tokens=True)
    reply = text.split(user)[-1].strip()

    print("\nBot:", reply, "\n")
    history.append({"role": "assistant", "content": reply})
