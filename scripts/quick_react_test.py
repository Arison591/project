import time
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = r"D:\project\models\qwen2-1.5b"

tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(model_path, device_map=None, torch_dtype=torch.float16)
model.to("cuda")
model.eval()

TOOLS = [
    {"name": "search", "desc": "Search the web", "args": {"q": "string"}},
    {"name": "calc", "desc": "Math calculator", "args": {"expr": "string"}},
]

system = """
你是一个数据生成器。请严格输出 JSON 对象，且仅输出 JSON。
任务：生成 ReAct 格式对话数据。每条样本必须包含 system/user/assistant 三条消息。
assistant 内容必须包含至少 1 次完整循环：
Thought: ...\nAction: tool.call{{...}}\nObservation: ...
最后必须以：\nFinal: ... 结束。
工具列表（只能使用这些工具名，args 字段必须匹配）：
{tools}
只输出 JSON，不要用 ```json 包裹
输出格式：{{"items":[{{"messages":[{{"role":"system","content":"..."}},{{"role":"user","content":"..."}},{{"role":"assistant","content":"..."}}]}}]}}
""".strip().format(tools=json.dumps(TOOLS, ensure_ascii=False))

user = "请生成 1 条样本，主题：信息检索。要求：仅 1 次工具调用；Observation 1 句；Final 1 句。"
messages = [
    {"role": "system", "content": system},
    {"role": "user", "content": user},
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

start = time.time()
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=60, do_sample=False, eos_token_id=tokenizer.eos_token_id)
    torch.cuda.synchronize()
end = time.time()

print("seconds:", round(end - start, 2))
print(tokenizer.decode(out[0][inputs['input_ids'].shape[-1]:], skip_special_tokens=True))
