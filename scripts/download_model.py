import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description="Download a model from Hugging Face.")
    parser.add_argument("--repo", required=True, help="HF repo id, e.g. meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--out", required=True, help="Local output directory")
    parser.add_argument("--revision", default=None, help="Optional revision/branch/tag")
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    if not token:
        raise SystemExit("Missing HF_TOKEN (or HUGGINGFACE_HUB_TOKEN) in environment.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=args.repo,
        local_dir=str(out_dir),
        local_dir_use_symlinks=False,
        token=token,
        revision=args.revision,
    )

    print(f"Downloaded {args.repo} to {out_dir}")


if __name__ == "__main__":
    main()
