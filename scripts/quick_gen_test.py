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

prompt = "请用JSON输出一个包含items数组的对象，items里有一条messages。"
messages = [
    {"role": "system", "content": "你是JSON生成器，只输出JSON"},
    {"role": "user", "content": prompt},
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

start = time.time()
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=80, do_sample=False)
    torch.cuda.synchronize()
end = time.time()

out = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("seconds:", round(end - start, 2))
print(out[-500:])
