import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = r"D:\project\models\qwen2-1.5b"

tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(model_path, device_map=None, torch_dtype=torch.float16)
model.to("cuda")
model.eval()

system = "只输出JSON，结构：{\"items\":[{\"messages\":[{\"role\":\"system\",\"content\":\"...\"},{\"role\":\"user\",\"content\":\"...\"},{\"role\":\"assistant\",\"content\":\"Thought:...\\nAction: tool.call{\\\"name\\\":\\\"search\\\",\\\"args\\\":{\\\"q\\\":\\\"...\\\"}}\\nObservation:...\\nFinal:...\"}]}]}"
user = "生成1条，中文。"
messages = [
    {"role": "system", "content": system},
    {"role": "user", "content": user},
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

start = time.time()
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=80, do_sample=False, eos_token_id=tokenizer.eos_token_id)
end = time.time()

print("seconds:", round(end - start, 2))
print(tokenizer.decode(out[0][inputs['input_ids'].shape[-1]:], skip_special_tokens=True))
