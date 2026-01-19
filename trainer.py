import os
import transformers
import torch
from datasets import load_dataset
from trl import SFTTrainer
from peft import LoraConfig
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import BitsAndBytesConfig, GemmaTokenizer
from dotenv import load_dotenv

load_dotenv()

# HF_TOKEN=""
# token=HF_TOKEN

model_id = "google/gemma-3-4b-it"
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map={"":0},
)

## Before Fine Tuning
text = "Question: What Does Medicare IME Stand For?"
device = "cuda:0"
inputs = tokenizer(text, return_tensors="pt").to(device)

outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

lora_config = LoraConfig(
    r = 4,
    target_modules = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    task_type = "CAUSAL_LM",
)

data = load_dataset("junaidiqbalsyed/insurance_policy_qa")
data = data.map(lambda samples: tokenizer(samples["question"]), batched=True)
print(data['train']['question'])

def fromatting_func(example):
   text = f"Question:{example['question'][0]}\nAnswer: {example['actual_answer'][0]}"
   return [text]

print(data['train'])

trainer = SFTTrainer(
   model=model,
   train_dataset=data["train"],
   args=transformers.TrainingArguments(
      per_device_train_batch_size=2,
      gradient_accumulation_steps=8,
      warmup_steps=2,
      max_steps=1000,
      learning_rate=2e-4,
      fp16=True,
      logging_steps=5,
      output_dir="/home/sagor/Projects/fine_tuning/insurance_fine_tuning/src/output/second_training",
      optim="paged_adamw_8bit"
   ),
   peft_config=lora_config,
   formatting_func= fromatting_func,
) 

trainer.train()

## TEST

text = "Question: What Does Medicare IME Stand For?"
device = "cuda:0"
inputs = tokenizer(text, return_tensors="pt").to(device)

outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))