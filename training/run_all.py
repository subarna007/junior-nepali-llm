"""One command that does everything, and picks up where the last Kaggle run stopped.

Every stage is skipped once its result exists, so you can simply re-run the
notebook (Save Version -> Save & Run All) until it reports that all stages are done:

  1. prepare   download Nepali text, train tokenizer, tokenize, build chat data
  2. pretrain  learn Nepali from news text (may take 2 Kaggle runs)
  3. sft       learn to answer questions about Nepal
  4. release   evaluation samples + a folder you can download and run on your laptop
"""
import glob, os, shutil, subprocess, sys, time

T0 = time.time()
HOURS = float(os.environ.get("KAGGLE_HOURS", 11.4))  # Kaggle limit is 12h; keep a safety margin
DEADLINE = T0 + HOURS * 3600
WORK = os.environ.get("WORK", "/kaggle/working/himalgpt")
SRC = os.path.dirname(os.path.abspath(__file__))
os.environ["WORK"] = WORK


def done(name):
    return os.path.exists(os.path.join(WORK, "state", f"{name}.done"))


def progress_score(d):
    s = len(glob.glob(os.path.join(d, "state", "*.done"))) * 10
    s += len(glob.glob(os.path.join(d, "ckpt", "*.pt")))
    s += os.path.exists(os.path.join(d, "data", "train.bin"))
    return s


def restore():
    """Copy the previous run's output (attached as an input) into the working dir."""
    if os.path.exists(os.path.join(WORK, "data", "meta.json")):
        return
    root = os.environ.get("INPUT_ROOT", "/kaggle/input")
    cands = [d for d in glob.glob(os.path.join(root, "**", "himalgpt"), recursive=True) if os.path.isdir(d)]
    if not cands:
        print("no previous run found in /kaggle/input — starting fresh")
        return
    best = max(cands, key=progress_score)
    print(f"restoring previous run from {best} ...")
    t = time.time()
    shutil.copytree(best, WORK, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.tmp", "release"))
    print(f"restored in {time.time()-t:.0f}s")


def run(cmd):
    print("\n$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=SRC)
    if r.returncode != 0:
        print(f"command failed with code {r.returncode}")
        sys.exit(r.returncode)


def torchrun(args):
    import torch
    n = torch.cuda.device_count()
    if n > 1:
        run(["torchrun", "--standalone", f"--nproc_per_node={n}", "train.py"] + args)
    else:
        run([sys.executable, "train.py"] + args)


def release():
    rel = os.path.join(WORK, "release")
    os.makedirs(rel, exist_ok=True)
    import torch
    ck = torch.load(os.path.join(WORK, "ckpt", "chat_model.pt"), map_location="cpu", weights_only=False)
    ck["model"] = {k: v.half() for k, v in ck["model"].items()}  # fp16: half the download size
    torch.save(ck, os.path.join(rel, "chat_model.pt"))
    for f in ["model.py", "chat.py", "curated.py", "translit.py"]:
        shutil.copy(os.path.join(SRC, f), rel)
    shutil.copy(os.path.join(WORK, "data", "tokenizer.json"), rel)
    with open(os.path.join(rel, "README.md"), "w", encoding="utf-8") as f:
        f.write("# HimalGPT\n\nA ~110M-parameter Nepali language model about Nepal, trained from scratch.\n\n"
                "You can type in Nepali or romanized Nepali (nepal ko rajdhani kaha ho?).\n\nRun on any computer with Python:\n\n```\npip install torch tokenizers\npython chat.py --dir .\n```\n\n"
                "It runs on a laptop GPU or CPU. It is a small model: it can make mistakes and its knowledge "
                "stops at its training data. Health answers are general information only — see a doctor.\n")
    print(f"release folder ready: {rel}")


def main():
    os.makedirs(WORK, exist_ok=True)
    restore()
    smoke = "--smoke" in sys.argv

    if not os.path.exists(os.path.join(WORK, "data", "meta.json")):
        run([sys.executable, "prepare.py"] + (["--smoke"] if smoke else []))

    if not done("pretrain"):
        torchrun(["--mode", "pretrain", "--deadline", str(DEADLINE)])
    if done("pretrain") and not os.path.exists(os.path.join(WORK, "samples_base.md")):
        run([sys.executable, "chat.py", "--base", "--eval", "--dir", WORK])

    if done("pretrain") and not done("sft") and time.time() < DEADLINE - 600:
        torchrun(["--mode", "sft", "--deadline", str(DEADLINE)])

    if done("sft"):
        run([sys.executable, "chat.py", "--eval", "--dir", WORK])
        release()
        tb = os.path.join(WORK, "data", "train.bin")
        if os.path.exists(tb) and not smoke:
            os.remove(tb)  # 3 GB no longer needed; keeps the output small

    print("\n================ STATUS ================")
    for s in ["pretrain", "sft"]:
        print(f"{s:9s}: {'DONE' if done(s) else 'not finished — run the notebook again (Save & Run All)'}")
    print(f"elapsed this run: {(time.time()-T0)/3600:.2f} h")


if __name__ == "__main__":
    main()
