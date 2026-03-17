# Qwen 0.5B ReAct (Tool-Calling) SFT Pipeline (Windows, Single GPU)

This repo generates ~3k ReAct-format conversations using GPT-4o, then fine-tunes Llama-3 with LoRA/QLoRA.

## 0) Prereqs (Windows)
1. Make sure your environment variables are set (no plaintext keys in files):
   - `OPENAI_API_KEY`
   - `HF_TOKEN`

2. Activate the virtual environment:
```powershell
.\.venv310\Scripts\Activate.ps1
```

3. Install PyTorch first (choose the command that matches your CUDA version):
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
```

4. Install other dependencies:
```powershell
pip install -r requirements.txt
```

## 1) Download qwen2-0.5b weights (HF)
```powershell
python .\scripts\download_model.py --repo Qwen/qwen2-0.5b-Instruct --out .\models\qwen2-0.5b
```

## 2) Generate 3k ReAct conversations (qwen2-1.5b)
```powershell
python .\scripts\gen_react.py --count 3000 --per-call 2 --model .\models\qwen2-1.5b --out .\data\raw\react_raw.jsonl --device cpu
python .\scripts\build_dataset.py --in .\data\raw\react_raw.jsonl --out .\data\processed\react_train.jsonl
```

## 3) QLoRA training (4-bit)
```powershell
python .\scripts\train_qlora.py --model .\models\qwen2-0.5b --data .\data\processed\react_train.jsonl --out .\outputs\qwen2-react-qlora
```

## 4) LoRA training (FP16 fallback)
If bitsandbytes fails on Windows, use FP16 LoRA:
```powershell
python .\scripts\train_lora_fp16.py --model .\models\qwen2-0.5b --data .\data\processed\react_train.jsonl --out .\outputs\qwen2-react-lora
```

## 5) Quick sanity check
```powershell
python .\scripts\eval_sample.py --model .\models\qwen2-0.5b --adapter .\outputs\qwen2-react-qlora
```

