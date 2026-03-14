import json
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(r"D:\project\models\qwen2-1.5b", use_fast=True)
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
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print("chars", len(text))
print("tokens", len(tok(text)["input_ids"]))
