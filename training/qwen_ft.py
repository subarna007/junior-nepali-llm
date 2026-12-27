"""Comparison baseline: fine-tune an existing open multilingual model (Qwen2.5-0.5B-Instruct, Apache-2.0)
with LoRA on exactly the same 15k examples as Junior's subset run.

  python qwen_ft.py --data data_v2/sft2_subset.jsonl --out ckpt/qwen_lora --deadline <unix time>
"""
import argparse, json, math, os, random, time

import torch

MODEL = os.environ.get("QWEN_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
SYSTEM = "You are Junior, a helpful assistant that answers in Nepali about Nepal."


def build(tok, q, a=None, max_len=1024):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    if a is None:
        return p_ids
    a_ids = tok(a + tok.eos_token, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(a_ids) > max_len:
        keep = max_len - len(a_ids)
        if keep < 32:
            return None
        p_ids = p_ids[:16] + p_ids[-(keep - 16):]
    return p_ids, a_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline", type=float, default=time.time() + 3 * 3600)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--max_steps", type=int, default=0)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to(dev)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    data = [x for x in (build(tok, r["user"], r["assistant"], args.max_len) for r in rows) if x]
    lens = [len(p) + len(a) for p, a in data]
    print(f"{len(data)} examples; mean {sum(lens)/len(lens):.0f} tokens, max {max(lens)}; "
          f"{sum(lens)/1e6:.2f}M tokens", flush=True)
    rng = random.Random(0)
    order = list(range(len(data)))
    rng.shuffle(order)
    steps = int(args.epochs * len(data) / (args.bs * args.accum))
    if args.max_steps:
        steps = min(steps, args.max_steps)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model.train()
    pos, t0, done = 0, time.time(), 0
    log = open(os.path.join(os.path.dirname(args.out) or ".", "log_qwen.txt"), "a")
    for step in range(steps):
        if time.time() > args.deadline:
            print("deadline reached", flush=True)
            break
        lr = args.lr * min(1.0, (step + 1) / 30) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        tot = 0.0
        for _ in range(args.accum):
            idx = [order[(pos + j) % len(order)] for j in range(args.bs)]
            pos += args.bs
            batch = [data[i] for i in idx]
            L = max(len(p) + len(a) for p, a in batch)
            ids = torch.full((len(batch), L), pad, dtype=torch.long)
            lab = torch.full((len(batch), L), -100, dtype=torch.long)
            att = torch.zeros((len(batch), L), dtype=torch.long)
            for b, (p, a) in enumerate(batch):
                seq = p + a
                ids[b, :len(seq)] = torch.tensor(seq)
                lab[b, len(p):len(seq)] = torch.tensor(a)
                att[b, :len(seq)] = 1
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                out = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev))
            scaler.scale(out.loss / args.accum).backward()
            tot += out.loss.item() / args.accum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        done = step + 1
        if done % 20 == 0 or done == 1:
            msg = f"qwen step {done}/{steps} loss {tot:.4f} lr {lr:.2e} {(time.time()-t0)/done:.2f}s/step"
            print(msg, flush=True)
            log.write(msg + "\n"); log.flush()
    model.save_pretrained(args.out)
    json.dump({"steps_done": done, "steps_planned": steps, "examples": len(data), "minutes": (time.time() - t0) / 60,
               "model": MODEL}, open(os.path.join(args.out, "train_info.json"), "w"))
    print(f"saved LoRA adapter to {args.out} after {done} steps", flush=True)


if __name__ == "__main__":
    main()
