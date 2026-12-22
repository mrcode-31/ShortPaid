"""LoRA fine-tuning of Qwen3-0.6B on clause -> JSON. CPU friendly; the time budget is argument 1 (seconds)."""
import json, pathlib, random, sys, time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shortpaid import clausegen as G  # noqa: E402

BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 900
torch.manual_seed(0); r = random.Random(0)
P = str(ROOT / "models/qwen3-0.6b")
tok = AutoTokenizer.from_pretrained(P)
dtype = torch.bfloat16 if "avx512_bf16" in open("/proc/cpuinfo").read() else torch.float32
model = AutoModelForCausalLM.from_pretrained(P, dtype=dtype)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()


def example():
    t, d = G.sample(G.TRAIN, r)
    a = tok(f"Clause: {t}\nTerms:")["input_ids"]
    b = tok(" " + json.dumps(d) + tok.eos_token)["input_ids"]
    return a + b, [-100] * len(a) + b


opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
t0, step = time.time(), 0
model.train()
while time.time() - t0 < BUDGET:
    for g in opt.param_groups:
        g["lr"] = 1e-3 * min(1, (step + 1) / 10) * max(.05, 1 - (time.time() - t0) / BUDGET)
    b = [example() for _ in range(8)]; m = max(len(x[0]) for x in b)
    ids = torch.tensor([x + [tok.pad_token_id] * (m - len(x)) for x, _ in b]); y = torch.tensor([x + [-100] * (m - len(x)) for _, x in b])
    mask = torch.tensor([[1] * len(x) + [0] * (m - len(x)) for x, _ in b])
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        loss = model(input_ids=ids, attention_mask=mask, labels=y).loss
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
    if step % 10 == 0:
        print(step, f"{loss.item():.4f}", round(time.time() - t0), "s", flush=True)
model.save_pretrained(ROOT / "models/clause_lora")
print("saved after", step, "steps")
