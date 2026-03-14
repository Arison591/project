import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

TOOLS = [
    {"name": "search", "desc": "Search the web", "args": {"q": "string"}},
    {"name": "calc", "desc": "Math calculator", "args": {"expr": "string"}},
    {"name": "lookup", "desc": "Lookup in local KB", "args": {"key": "string"}},
    {"name": "weather", "desc": "Weather query", "args": {"location": "string"}},
    {"name": "schedule", "desc": "Check schedules", "args": {"topic": "string"}},
]

THEMES = [
    "信息检索", "旅行规划", "知识问答", "数据对比", "数学推理", "表格整理", "任务规划",
    "工具使用", "代码解释", "产品选择", "健康科普", "学习计划", "财经常识", "科普阅读",
]

DIFFICULTY = ["简单", "中等", "较难"]

SYSTEM_PROMPT = """
你是一个数据生成器。请严格输出 JSON 对象，且仅输出 JSON。
任务：生成 ReAct 格式对话数据。每条样本必须包含 system/user/assistant 三条消息。
assistant 内容必须包含至少 1 次完整循环：
Thought: ...\nAction: tool.call{{...}}\nObservation: ...
最后必须以：\nFinal: ... 结束。

工具列表（只能使用这些工具名，args 字段必须匹配）：
{tools}

注意：
- Thought 保持高层次、简短，不要暴露详细推理链路。
- Observation 必须与 Action 合理一致。
- 至少 1 次工具调用，可以 1~2 次。
- 语言：{lang}
- 只输出 JSON，不要用 ```json 包裹
输出格式：{{"items":[{{"messages":[{{"role":"system","content":"..."}},{{"role":"user","content":"..."}},{{"role":"assistant","content":"..."}}]}}]}}
""".strip()


def build_user_prompt(n: int, lang: str) -> str:
    theme = random.choice(THEMES)
    diff = random.choice(DIFFICULTY)
    return (
        f"请生成 {n} 条互不重复的样本。主题：{theme}，难度：{diff}。"
        f"每条必须需要工具调用。语言：{lang}。"
        "要求：仅 1 次工具调用；Observation 1 句；Final 1 句。"
    )


def validate_item(item: Dict) -> bool:
    try:
        msgs = item["messages"]
        if len(msgs) < 3:
            return False
        roles = [m.get("role") for m in msgs]
        if roles[0] != "system" or roles[1] != "user" or roles[2] != "assistant":
            return False
        content = msgs[2].get("content", "")
        required = ["Thought:", "Action:", "Observation:", "Final:"]
        if not all(r in content for r in required):
            return False
        if "tool.call" not in content:
            return False
        return True
    except Exception:
        return False


def parse_json(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].lstrip()
    try:
        return json.loads(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except Exception:
                return None
        return None


def pick_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def main():
    parser = argparse.ArgumentParser(description="Generate ReAct format data via local model.")
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--per-call", type=int, default=1)
    parser.add_argument("--model", type=str, required=True, help="Local path to model")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--lang", type=str, default="中文")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--no-sample", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path = out_path.with_suffix(".bad.txt")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = pick_device(args.device)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            device_map=None,
            torch_dtype=torch.float16,
        )
        model.to("cuda")
        print("Device: cuda |", torch.cuda.get_device_name(0))
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            device_map=None,
            torch_dtype=torch.float32,
        )
        model.to("cpu")
        print("Device: cpu")

    model.eval()

    total_needed = args.count
    per_call = max(1, args.per_call)

    written = 0
    attempts = 0
    parse_fail = 0
    invalid_item = 0

    pbar = tqdm(total=total_needed, desc="Generating")

    with out_path.open("a", encoding="utf-8") as f, bad_path.open("a", encoding="utf-8") as fb:
        while written < total_needed:
            attempts += 1
            batch_n = min(per_call, total_needed - written)
            user_prompt = build_user_prompt(batch_n, args.lang)
            sys_prompt = SYSTEM_PROMPT.format(tools=json.dumps(TOOLS, ensure_ascii=False), lang=args.lang)

            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors="pt")
            if device == "cuda":
                inputs = inputs.to(model.device)

            gen_kwargs = dict(
                max_new_tokens=args.max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
            )
            if args.no_sample:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = args.temperature
                gen_kwargs["top_p"] = args.top_p

            t0 = time.time()
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    **gen_kwargs,
                )
            t1 = time.time()

            gen_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
            out_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)

            data = parse_json(out_text)
            if not data or "items" not in data:
                parse_fail += 1
                fb.write(out_text + "\n\n")
                if attempts % args.log_every == 0:
                    print(f"attempts={attempts} written={written} parse_fail={parse_fail} invalid={invalid_item} last_sec={t1 - t0:.2f}")
                continue

            for item in data["items"]:
                if validate_item(item):
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    written += 1
                    pbar.update(1)
                    if written >= total_needed:
                        break
                else:
                    invalid_item += 1

            if attempts % args.log_every == 0:
                print(f"attempts={attempts} written={written} parse_fail={parse_fail} invalid={invalid_item} last_sec={t1 - t0:.2f}")

    pbar.close()
    print(f"Wrote {written} items to {out_path}")


if __name__ == "__main__":
    main()
