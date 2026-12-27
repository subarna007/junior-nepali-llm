"""Stage 2 + 3: pretraining and chat fine-tuning (SFT), single or multi-GPU.

  torchrun --nproc_per_node=2 train.py --mode pretrain --deadline <unix time>
  torchrun --nproc_per_node=2 train.py --mode sft --deadline <unix time>

Designed for Kaggle T4s: fp16 autocast + GradScaler (T4 has no bf16),
DDP across both GPUs, a wall-clock deadline (Kaggle stops a run at 12 h),
and checkpoints that let the next run resume exactly where this one stopped.
"""
import argparse, json, math, os, time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from model import GPT, GPTConfig

WORK = os.environ.get("WORK", "/kaggle/working/himalgpt")
DATA = os.path.join(WORK, "data")
CKPT = os.path.join(WORK, "ckpt")
STATE = os.path.join(WORK, "state")

PRESETS = {
    # ~110M params with a 32k vocab (GPT-2-small class)
    "base": dict(n_layer=12, n_head=12, n_embd=768, block_size=1024),
    # tiny model for smoke tests
    "tiny": dict(n_layer=2, n_head=4, n_embd=128, block_size=128),
}


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pretrain", "sft"], required=True)
    ap.add_argument("--preset", default=os.environ.get("PRESET", "base"))
    ap.add_argument("--deadline", type=float, default=time.time() + 11 * 3600)
    ap.add_argument("--micro_bs", type=int, default=int(os.environ.get("MICRO_BS", 12)))
    ap.add_argument("--tokens_per_step", type=int, default=int(os.environ.get("TOKENS_PER_STEP", 491520)))
    ap.add_argument("--pretrain_tokens", type=float, default=float(os.environ.get("PRETRAIN_TOKENS", 1.5e9)))
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--sft_epochs", type=float, default=float(os.environ.get("SFT_EPOCHS", 3)))
    ap.add_argument("--sft_bs", type=int, default=int(os.environ.get("SFT_BS", 32)))
    ap.add_argument("--save_every_min", type=float, default=20)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--compile", type=int, default=int(os.environ.get("COMPILE", 1)))
    ap.add_argument("--max_steps", type=int, default=0, help="debug: stop after N steps")
    # v2 fine-tuning options (mode sft)
    ap.add_argument("--train_npz", default=None, help="fine-tuning data (default data/sft_train.npz)")
    ap.add_argument("--val_npz", default=None)
    ap.add_argument("--init", default=None, help="weights to start from (default ckpt/base_model.pt)")
    ap.add_argument("--tag", default="sft", help="name for checkpoints, logs and the done marker")
    ap.add_argument("--out_name", default="chat_model.pt")
    ap.add_argument("--mix_bin", default=None, help="pretraining tokens to mix in")
    ap.add_argument("--mix_every", type=int, default=0, help="use a pretraining batch every N steps")
    ap.add_argument("--keep_best", type=int, default=0, help="save the checkpoint with the lowest val loss")
    ap.add_argument("--warmup", type=int, default=100)
    return ap.parse_args()


# ------------------------------------------------------------------ data
class PretrainData:
    def __init__(self, block, micro_bs, device, seed, train_path=None):
        self.train = np.memmap(train_path or os.path.join(DATA, "train.bin"), dtype=np.uint16, mode="r")
        self.val = np.memmap(os.path.join(DATA, "val.bin"), dtype=np.uint16, mode="r")
        self.block, self.bs, self.device = block, micro_bs, device
        self.rng = np.random.default_rng(seed)

    def batch(self, split="train"):
        d = self.train if split == "train" else self.val
        ix = self.rng.integers(0, len(d) - self.block - 1, self.bs)
        x = np.stack([d[i:i + self.block].astype(np.int64) for i in ix])
        y = np.stack([d[i + 1:i + 1 + self.block].astype(np.int64) for i in ix])
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        if self.device.type == "cuda":
            return x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True), None
        return x.to(self.device), y.to(self.device), None


class SFTData:
    def __init__(self, path, bs, device, seed, pad_id, max_len):
        z = np.load(path)
        self.tok, self.mask, self.off = z["tokens"], z["mask"], z["offsets"]
        self.n = len(self.off) - 1
        self.bs, self.device, self.pad, self.max_len = bs, device, pad_id, max_len
        self.rng = np.random.default_rng(seed)
        self.order, self.pos = self.rng.permutation(self.n), 0
        self.total_tokens = len(self.tok)

    def batch(self, split=None):
        if self.pos + self.bs > self.n:
            self.order, self.pos = self.rng.permutation(self.n), 0
        idx = self.order[self.pos:self.pos + self.bs]
        self.pos += self.bs
        seqs = [(self.tok[self.off[i]:self.off[i + 1]], self.mask[self.off[i]:self.off[i + 1]]) for i in idx]
        L = min(self.max_len, max(len(s) for s, _ in seqs))
        x = np.full((self.bs, L), self.pad, np.int64)
        y = np.full((self.bs, L), self.pad, np.int64)
        m = np.zeros((self.bs, L), np.float32)
        for b, (s, mk) in enumerate(seqs):
            s, mk = s[:L + 1].astype(np.int64), mk[:L + 1]
            n = len(s) - 1
            x[b, :n], y[b, :n], m[b, :n] = s[:-1], s[1:], mk[1:]
        t = lambda a: torch.from_numpy(a).to(self.device)
        return t(x), t(y), t(m)


# ------------------------------------------------------------------ utils
def lr_at(step, total, peak, warmup, min_ratio=0.1):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def mark_done(name, info=None):
    os.makedirs(STATE, exist_ok=True)
    with open(os.path.join(STATE, f"{name}.done"), "w") as f:
        json.dump(info or {}, f)


def log(msg, path):
    print(msg, flush=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


# ------------------------------------------------------------------ main
def main():
    args = get_args()
    ddp = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    master = rank == 0
    os.makedirs(CKPT, exist_ok=True)
    tag = args.tag if args.mode == "sft" else "pretrain"
    logf = os.path.join(WORK, f"log_{tag}.txt")
    torch.manual_seed(1337 + rank)
    torch.backends.cuda.matmul.allow_tf32 = True

    meta = json.load(open(os.path.join(DATA, "meta.json")))
    cfg = GPTConfig(vocab_size=meta["vocab_size"], **PRESETS[args.preset])
    use_amp = device.type == "cuda"
    amp = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    model = GPT(cfg).to(device)
    ck_path = os.path.join(CKPT, f"{tag}_last.pt")
    resume = torch.load(ck_path, map_location="cpu", weights_only=False) if os.path.exists(ck_path) else None

    mix = None
    if args.mode == "pretrain":
        peak = args.lr or 6e-4
        accum = max(1, args.tokens_per_step // (args.micro_bs * cfg.block_size * world))
        tokens_per_step = accum * args.micro_bs * cfg.block_size * world
        total_steps = max(10, int(args.pretrain_tokens // tokens_per_step))
        warmup = min(300, total_steps // 10)
        data = PretrainData(cfg.block_size, args.micro_bs, device, seed=rank + int(time.time()))
    else:
        base = torch.load(args.init or os.path.join(CKPT, "base_model.pt"), map_location="cpu", weights_only=False)
        if resume is None:
            model.load_state_dict({k: v.float() for k, v in base["model"].items()})
        peak = args.lr or 1e-4
        sft_bs = args.sft_bs // world
        data = SFTData(args.train_npz or os.path.join(DATA, "sft_train.npz"), sft_bs, device, seed=rank + int(time.time()),
                       pad_id=meta["special"]["<|pad|>"], max_len=cfg.block_size)
        val_data = SFTData(args.val_npz or os.path.join(DATA, "sft_val.npz"), sft_bs, device, seed=0,
                           pad_id=meta["special"]["<|pad|>"], max_len=cfg.block_size)
        mix = None
        if args.mix_bin and args.mix_every:
            mix = PretrainData(min(512, cfg.block_size), sft_bs, device, seed=rank + 99, train_path=args.mix_bin)
        accum = 1
        tokens_per_step = None
        sft_steps = int(args.sft_epochs * data.n / (sft_bs * world))
        total_steps = max(10, sft_steps + (sft_steps // (args.mix_every - 1) if mix else 0))
        warmup = min(args.warmup, total_steps // 10)

    opt = model.configure_optimizer(peak, weight_decay=0.1 if args.mode == "pretrain" else 0.0)
    step = 0
    if resume is not None:
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["optim"])
        if use_amp and resume.get("scaler"):
            scaler.load_state_dict(resume["scaler"])
        step = resume["step"]
        if master:
            log(f"resumed {args.mode} from step {step}", logf)

    if master:
        log(f"[{tag}] params={model.num_params()/1e6:.1f}M world={world} device={device} "
            f"accum={accum} tokens/step={tokens_per_step} total_steps={total_steps} peak_lr={peak}", logf)

    raw = model
    if args.compile and device.type == "cuda":
        try:
            model = torch.compile(model)
        except Exception as e:
            if master:
                log(f"torch.compile unavailable: {e}", logf)
    if ddp:
        model = DDP(model, device_ids=[device.index])

    def probe():
        """Run one forward/backward to catch compile errors early, then discard grads."""
        x, y, m = data.batch()
        with amp:
            _, loss = model(x, y, m)
        scaler.scale(loss).backward()
        opt.zero_grad(set_to_none=True)

    if args.compile and device.type == "cuda":
        try:
            probe()
        except Exception as e:
            if master:
                log(f"compiled model failed ({type(e).__name__}); falling back to eager", logf)
            model = DDP(raw, device_ids=[device.index]) if ddp else raw
            opt.zero_grad(set_to_none=True)

    @torch.no_grad()
    def evaluate(iters=20):
        model.eval()
        src = data if args.mode == "pretrain" else val_data
        losses = []
        for _ in range(iters):
            x, y, m = src.batch("val")
            with amp:
                _, l = model(x, y, m)
            losses.append(l.float())
        v = torch.stack(losses).mean()
        if ddp:
            dist.all_reduce(v, op=dist.ReduceOp.AVG)
        model.train()
        return v.item()

    def checkpoint():
        if master:
            save_atomic({"model": raw.state_dict(), "optim": opt.state_dict(),
                         "scaler": scaler.state_dict() if use_amp else None,
                         "step": step, "config": cfg.to_dict()}, ck_path)

    model.train()
    last_save, t_last, tok_count = time.time(), time.time(), 0
    finished = False
    best_val = float("inf")
    best_path = os.path.join(CKPT, f"{tag}_best.pt")
    while True:
        if step >= total_steps:
            finished = True
            break
        stop = torch.tensor([1.0 if (time.time() > args.deadline or (args.max_steps and step >= args.max_steps)) else 0.0], device=device)
        if ddp:
            dist.broadcast(stop, 0)
        if stop.item() > 0:
            break

        lr = lr_at(step, total_steps, peak, warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = 0.0
        use_mix = mix is not None and args.mix_every and step % args.mix_every == args.mix_every - 1
        for micro in range(accum):
            x, y, m = mix.batch() if use_mix else data.batch()
            sync = (not ddp) or micro == accum - 1
            ctx = nullcontext() if sync else model.no_sync()
            with ctx:
                with amp:
                    _, loss = model(x, y, m)
                    loss = loss / accum
                scaler.scale(loss).backward()
            loss_acc += loss.item()
            tok_count += x.numel()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1

        if master and (step % 10 == 0 or step == 1):
            dt = time.time() - t_last
            tps = tok_count * world / max(dt, 1e-6)
            hrs_left = (args.deadline - time.time()) / 3600
            log(f"step {step}/{total_steps} loss {loss_acc:.4f} lr {lr:.2e} gnorm {gnorm:.2f} "
                f"{tps/1e3:.1f}k tok/s scale {scaler.get_scale() if use_amp else 1:.0f} | {hrs_left:.2f}h left", logf)
            t_last, tok_count = time.time(), 0
        elif not master and step % 10 == 0:
            tok_count = 0
        if step % args.eval_every == 0:
            v = evaluate()
            if master:
                log(f"  eval step {step}: val_loss {v:.4f} (ppl {math.exp(min(v, 20)):.1f})", logf)
                if args.keep_best and v < best_val:
                    best_val = v
                    save_atomic({"model": {k: t.detach().half() for k, t in raw.state_dict().items()},
                                 "config": cfg.to_dict(), "step": step, "val_loss": v}, best_path)
                    log(f"  new best at step {step}", logf)
        if master and time.time() - last_save > args.save_every_min * 60:
            checkpoint()
            last_save = time.time()

    checkpoint()
    v = evaluate()
    if master:
        log(f"[{tag}] stopped at step {step}/{total_steps}, val_loss {v:.4f}, finished={finished}", logf)
        # a fine-tuning run cut short by the deadline still delivers its best checkpoint
        early_ok = args.mode == "sft" and args.keep_best and os.path.exists(best_path)
        if finished or early_ok:
            out = "base_model.pt" if args.mode == "pretrain" else args.out_name
            if args.mode == "sft" and args.keep_best and os.path.exists(best_path) and best_val <= v:
                ck = torch.load(best_path, map_location="cpu", weights_only=False)
                save_atomic(ck, os.path.join(CKPT, out))
                log(f"[{tag}] kept best checkpoint from step {ck['step']} (val {ck['val_loss']:.4f}) over final {v:.4f}", logf)
                v = ck["val_loss"]
            else:
                save_atomic({"model": raw.state_dict(), "config": cfg.to_dict(), "step": step, "val_loss": v},
                            os.path.join(CKPT, out))
            mark_done(tag, {"step": step, "val_loss": v, "best_val": best_val if args.keep_best else None,
                            "finished": finished})
            os.remove(ck_path)  # optimizer state no longer needed
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
