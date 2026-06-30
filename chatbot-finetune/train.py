import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
DATA_PATH = "data/train.jsonl"
OUT_DIR = "out-qwen2.5-7b-lora"

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 4-bit quantization (QLoRA)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    # Qwen costuma lidar bem com pad_token = eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map={"": 0},  # força tudo na GPU 0 (sem offload)
        torch_dtype=torch.bfloat16,
    )

    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    model = prepare_model_for_kbit_training(model)

    # LoRA config
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        # targets comuns e seguros (Qwen/LLM): q_proj, k_proj, v_proj, o_proj
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    model = get_peft_model(model, lora_config)

    # Dataset: cada linha tem {"messages":[...]}
    ds = load_dataset("json", data_files=DATA_PATH, split="train")

    def format_example(example):
        # aplica chat template do tokenizer (importantíssimo pra consistência)
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False
        )
        return {"text": text}

    ds = ds.map(format_example, remove_columns=ds.column_names)

    args = SFTConfig(
        output_dir=OUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        warmup_ratio=0.05,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        bf16=torch.cuda.is_available(),
        fp16=not torch.cuda.is_available(),
        optim="paged_adamw_8bit",
        report_to="none",

        # 👇 agora vai AQUI
        dataset_text_field="text",
        max_length=1024,
        packing=True,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=ds,
        args=args,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)

    print("Treino concluído! LoRA salvo em:", OUT_DIR)

if __name__ == "__main__":
    main()
