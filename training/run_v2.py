"""Junior v2 on Kaggle: grounded fine-tuning, retrieval, and the Qwen comparison, in one run.

Attach the v1 notebook's output as an input; it provides the tokenizer, the pretrained
base model, the v1 chat model and the validation text. Everything is resumable.
"""
import glob, json, os, shutil, subprocess, sys, time

T0 = time.time()
DEADLINE = T0 + float(os.environ.get("KAGGLE_HOURS", 11.3)) * 3600
WORK = os.environ.get("WORK", "/kaggle/working/v2")
SRC = os.path.dirname(os.path.abspath(__file__))
os.environ["WORK"] = WORK
D, CK = os.path.join(WORK, "data"), os.path.join(WORK, "ckpt")
D2 = os.path.join(WORK, "data_v2")


def find_v1():
    root = os.environ.get("INPUT_ROOT", "/kaggle/input")
    for d in sorted(glob.glob(os.path.join(root, "**", "himalgpt"), recursive=True)):
        if os.path.exists(os.path.join(d, "ckpt", "base_model.pt")):
            return d
    sys.exit("v1 output with ckpt/base_model.pt not found in inputs")


def run(cmd, env=None):
    print("\n$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=SRC, env=env)
    if r.returncode:
        sys.exit(f"failed: {r.returncode}")


def done(tag):
    return os.path.exists(os.path.join(WORK, "state", f"{tag}.done"))


def gpu_env(i):
    e = dict(os.environ); e["CUDA_VISIBLE_DEVICES"] = str(i); return e


def main():
    smoke = "--smoke" in sys.argv
    v1 = find_v1()
    print("v1 output:", v1)
    os.makedirs(D, exist_ok=True); os.makedirs(CK, exist_ok=True)
    for f in ["tokenizer.json", "meta.json", "val.bin"]:
        if not os.path.exists(os.path.join(D, f)):
            shutil.copy(os.path.join(v1, "data", f), D)
    base = os.path.join(v1, "ckpt", "base_model.pt")
    v1chat = next((p for p in [os.path.join(v1, "ckpt", "chat_model.pt"), os.path.join(v1, "release", "chat_model.pt")]
                   if os.path.exists(p)), None)
    tokp = os.path.join(D, "tokenizer.json")

    if not os.path.exists(os.path.join(D2, "meta_v2.json")):
        run([sys.executable, "prepare_v2.py", "--tokenizer", tokp] + (["--smoke"] if smoke else []))

    import torch
    n_gpu = torch.cuda.device_count()
    qwen_dir = os.path.join(CK, "qwen_lora")
    qwen = None
    if not smoke and not os.path.exists(os.path.join(qwen_dir, "train_info.json")):
        cmd = [sys.executable, "qwen_ft.py", "--data", os.path.join(D2, "sft2_subset.jsonl"), "--out", qwen_dir,
               "--deadline", str(DEADLINE - 3600)]
        print("\n$ (background, GPU 1)", " ".join(cmd), flush=True)
        qwen = subprocess.Popen(cmd, cwd=SRC, env=gpu_env(1 if n_gpu > 1 else 0),
                                stdout=open(os.path.join(WORK, "qwen_stdout.txt"), "w"), stderr=subprocess.STDOUT)

    def budget(hours):
        return ["--deadline", str(min(DEADLINE - 2400, time.time() + hours * 3600))]

    common = ["--mode", "sft", "--init", base, "--keep_best", "1",
              "--sft_bs", os.environ.get("SFT_BS", "32"), "--eval_every", os.environ.get("EVAL_EVERY", "200"),
              "--mix_bin", os.path.join(D2, "mix.bin"), "--mix_every", "3", "--lr", "5e-5", "--sft_epochs", "1"]
    if os.environ.get("PRESET"):
        common += ["--preset", os.environ["PRESET"]]
    if os.environ.get("COMPILE") == "0":
        common += ["--compile", "0"]
    if not done("sft2"):
        run([sys.executable, "train.py", "--tag", "sft2", "--train_npz", os.path.join(D2, "sft2_train.npz"),
             "--val_npz", os.path.join(D2, "sft2_val.npz"), "--out_name", "chat_model_v2.pt"] + common + budget(5.5), env=gpu_env(0))
    if not done("sft2sub"):
        run([sys.executable, "train.py", "--tag", "sft2sub", "--train_npz", os.path.join(D2, "sft2_subset.npz"),
             "--val_npz", os.path.join(D2, "sft2_val.npz"), "--out_name", "chat_model_v2sub.pt"] + common + budget(1.5), env=gpu_env(0))
    if qwen is not None:
        print("waiting for the Qwen run ...", flush=True)
        qwen.wait()
        print(open(os.path.join(WORK, "qwen_stdout.txt")).read()[-3000:], flush=True)

    out = os.path.join(WORK, "results_v2")
    if not os.path.exists(os.path.join(out, "eval_v2.json")):
        cmd = [sys.executable, "evaluate_v2.py", "--v1", v1chat, "--v2", os.path.join(CK, "chat_model_v2.pt"),
               "--v2sub", os.path.join(CK, "chat_model_v2sub.pt"), "--tokenizer", tokp,
               "--corpus", os.path.join(D2, "corpus.json"), "--val", os.path.join(D, "val.bin"),
               "--qwen_lora", qwen_dir, "--out", out]
        if smoke:
            cmd.append("--no_qwen")
        run(cmd, env=gpu_env(0))

    rel = os.path.join(WORK, "release_v2")
    os.makedirs(rel, exist_ok=True)
    ck = torch.load(os.path.join(CK, "chat_model_v2.pt"), map_location="cpu", weights_only=False)
    ck["model"] = {k: v.half() for k, v in ck["model"].items()}
    torch.save(ck, os.path.join(rel, "chat_model_v2.pt"))
    for f in ["corpus.json", "meta_v2.json", "examples_v2.jsonl"]:
        shutil.copy(os.path.join(D2, f), rel)
    for f in glob.glob(os.path.join(WORK, "log_*.txt")) + glob.glob(os.path.join(CK, "log_qwen.txt")) + glob.glob(os.path.join(out, "*")):
        shutil.copy(f, rel)
    if os.path.exists(qwen_dir):
        shutil.copytree(qwen_dir, os.path.join(rel, "qwen_lora"), dirs_exist_ok=True)
    # drop large intermediates so the output stays small
    for f in ["sft2_train.npz", "mix.bin"]:
        p = os.path.join(D2, f)
        if os.path.exists(p) and not smoke:
            os.remove(p)
    for f in glob.glob(os.path.join(CK, "*_last.pt")) + glob.glob(os.path.join(CK, "*_best.pt")):
        os.remove(f)
    print(f"\nv2 done in {(time.time()-T0)/3600:.2f} h; release: {rel}", flush=True)


if __name__ == "__main__":
    main()
