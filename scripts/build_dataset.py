import argparse
import hashlib
import json
from pathlib import Path


def validate_item(item):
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


def hash_item(item):
    user = item["messages"][1].get("content", "")
    assistant = item["messages"][2].get("content", "")
    h = hashlib.sha256((user + "\n" + assistant).encode("utf-8")).hexdigest()
    return h


def main():
    parser = argparse.ArgumentParser(description="Validate and deduplicate ReAct data.")
    parser.add_argument("--in", dest="inp", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    inp = Path(args.inp)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    kept = 0
    total = 0

    with inp.open("r", encoding="utf-8") as f_in, out.open("w", encoding="utf-8") as f_out:
        for line in f_in:
            total += 1
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except Exception:
                continue
            if not validate_item(item):
                continue
            h = hash_item(item)
            if h in seen:
                continue
            seen.add(h)
            f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
            kept += 1

    print(f"Total: {total}, kept: {kept}")


if __name__ == "__main__":
    main()
