import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="Quick eval with a few prompts.")
    parser.add_argument("--model", required=True, help="Base model path")
    parser.add_argument("--adapter", required=True, help="Adapter path")
    parser.add_argument("--prompts", default=None, help="Optional JSONL of user prompts")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    samples = [
        "帮我比较 A 和 B 两个方案，先查资料再给结论。",
        "给我一个旅行规划，需要用天气工具。",
        "用计算工具算一组数，并解释结果。",
    ]
    if args.prompts:
        p = Path(args.prompts)
        if p.exists():
            samples = []
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        samples.append(obj.get("prompt", ""))
                    except Exception:
                        pass

    for i, prompt in enumerate(samples, 1):
        messages = [
            {"role": "system", "content": "You are a helpful assistant. Use tools when needed. Follow the ReAct format."},
            {"role": "user", "content": prompt},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )
        out_text = tokenizer.decode(out[0], skip_special_tokens=True)
        print("\n=== Sample", i, "===")
        print(out_text)


if __name__ == "__main__":
    main()
