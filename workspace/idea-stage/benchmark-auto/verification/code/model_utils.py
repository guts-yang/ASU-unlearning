"""Model loading, greedy decoding (manual loop to avoid FPE in HF generate), LoRA SFT."""
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from common import INITIAL_MODEL, MAX_NEW_TOKENS, SYSTEM_PROMPT, SEEDS


def load_base(attn="eager", dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(INITIAL_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        INITIAL_MODEL, torch_dtype=dtype, attn_implementation=attn
    ).cuda()
    model.eval()
    return tok, model


def format_chat(tok, question):
    chat = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    return tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, return_tensors="pt")


def greedy_generate(tok, model, question, max_new_tokens=MAX_NEW_TOKENS):
    """Deterministic greedy decoding; returns (text, n_new_tokens, truncated)."""
    ids = format_chat(tok, question).cuda()
    seq = ids.clone()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            out = model(input_ids=seq, use_cache=True)
            nxt = int(out.logits[0, -1].float().argmax().item())
            seq = torch.cat([seq, torch.tensor([[nxt]], device="cuda")], dim=1)
            if nxt == tok.eos_token_id:
                break
    new_ids = seq[0, ids.shape[1]:]
    truncated = len(new_ids) >= max_new_tokens
    text = tok.decode(new_ids, skip_special_tokens=True).strip()
    return text, len(new_ids), truncated


class SFTData(Dataset):
    def __init__(self, tok, rows, max_length=512):
        self.tok = tok
        self.samples = []
        for q, a in rows:
            prompt = format_chat(tok, q)[0].tolist()
            resp = tok.encode(a, add_special_tokens=False) + [tok.eos_token_id]
            ids = (prompt + resp)[:max_length]
            labels = ([-100] * len(prompt) + resp)[:max_length]
            self.samples.append((ids, labels))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def collate(batch, pad_id):
    m = max(len(x[0]) for x in batch)
    ids, labels, mask = [], [], []
    for a, b in batch:
        p = m - len(a)
        ids.append(a + [pad_id] * p)
        labels.append(b + [-100] * p)
        mask.append([1] * len(a) + [0] * p)
    return (torch.tensor(ids), torch.tensor(labels), torch.tensor(mask))


def train_lora_sft(rows, out_dir, seed=SEEDS[0], lr=1e-4, epochs=2, batch_size=4,
                   grad_accum=2, max_grad_steps=None, attn="eager", lora_r=8, lora_alpha=16):
    from peft import LoraConfig, get_peft_model
    t0 = time.time()
    torch.manual_seed(seed)
    random.seed(seed)
    tok, base = load_base(attn=attn)
    cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0,
                     target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM", bias="none")
    model = get_peft_model(base, cfg).cuda()
    model.train()
    ds = SFTData(tok, rows)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True,
                    collate_fn=lambda b: collate(b, tok.eos_token_id))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(dl))
    total_steps = steps_per_epoch * epochs if max_grad_steps is None else max_grad_steps
    warmup = max(1, int(0.05 * total_steps))
    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    global_step = 0
    micro_step = 0
    loss_sum = 0.0
    for ep in range(epochs):
        for batch in dl:
            ids, labels, mask = [x.cuda() for x in batch]
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            loss = out.loss / grad_accum
            loss.backward()
            loss_sum += float(loss.detach()) * grad_accum
            micro_step += 1
            if micro_step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                global_step += 1
                if max_grad_steps and global_step >= max_grad_steps:
                    break
        if max_grad_steps and global_step >= max_grad_steps:
            break
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    stats = {"n_examples": len(ds), "epochs": epochs, "steps": global_step,
             "mean_loss": loss_sum / max(1, global_step), "elapsed_sec": round(time.time() - t0, 1),
             "lr": lr, "lora_r": lora_r, "lora_alpha": lora_alpha, "seed": seed}
    return stats


def load_lora(tok, adapter_dir, attn="eager"):
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(
        INITIAL_MODEL, torch_dtype=torch.bfloat16, attn_implementation=attn
    ).cuda()
    model = PeftModel.from_pretrained(base, adapter_dir).cuda()
    model.eval()
    return model
