"""Export Junior (HimalGPT weights) to ONNX with a KV cache, then int8-quantize it,
so it can run inside a web browser with onnxruntime-web.

  python export_onnx.py --ckpt release/chat_model.pt --out web/model

Graph inputs:  input_ids (1,T) int64, past_k / past_v (L,1,H,P,hd) float32
Graph outputs: logits (1,V) for the last position, present_k / present_v (L,1,H,P+T,hd)
"""
import argparse, os

import numpy as np
import torch
import torch.nn.functional as F

from model import GPT, GPTConfig, apply_rope


class KVWrapper(torch.nn.Module):
    def __init__(self, gpt: GPT):
        super().__init__()
        self.g = gpt
        cfg = gpt.cfg
        self.L, self.H, self.hd = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head

    def forward(self, input_ids, past_k, past_v):
        g = self.g
        B, T = input_ids.shape
        P = past_k.shape[3]
        cos = g.rope_cos[P:P + T]
        sin = g.rope_sin[P:P + T]
        x = g.tok_emb(input_ids)
        new_k, new_v = [], []
        for i, blk in enumerate(g.blocks):
            a = blk.attn
            h = blk.norm1(x)
            q, k, v = a.qkv(h).split(g.cfg.n_embd, dim=2)
            q = q.view(B, T, self.H, self.hd).transpose(1, 2)
            k = k.view(B, T, self.H, self.hd).transpose(1, 2)
            v = v.view(B, T, self.H, self.hd).transpose(1, 2)
            q, k = a.q_norm(q), a.k_norm(k)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            k = torch.cat([past_k[i], k], dim=2)
            v = torch.cat([past_v[i], v], dim=2)
            new_k.append(k)
            new_v.append(v)
            # causal mask for the new tokens against all P+T keys
            S = P + T
            qi = torch.arange(T).unsqueeze(1) + P
            kj = torch.arange(S).unsqueeze(0)
            mask = (kj <= qi).view(1, 1, T, S)
            att = (q @ k.transpose(-2, -1)) / (self.hd ** 0.5)
            att = att.masked_fill(~mask, float("-inf"))
            y = F.softmax(att, dim=-1) @ v
            y = y.transpose(1, 2).reshape(B, T, g.cfg.n_embd)
            x = x + a.proj(y)
            x = x + blk.mlp(blk.norm2(x))
        x = g.norm_f(x[:, -1:, :])
        logits = g.head(x)[:, 0, :]
        return logits, torch.stack(new_k), torch.stack(new_v)


def load(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["config"])
    m = GPT(cfg)
    m.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="web/model")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    gpt = load(args.ckpt)
    w = KVWrapper(gpt).eval()
    L, H, hd = w.L, w.H, w.hd
    ids = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
    pk = torch.zeros(L, 1, H, 3, hd)
    pv = torch.zeros(L, 1, H, 3, hd)
    fp32 = os.path.join(args.out, "junior_fp32.onnx")
    torch.onnx.export(
        w, (ids, pk, pv), fp32, dynamo=False, opset_version=17,
        input_names=["input_ids", "past_k", "past_v"],
        output_names=["logits", "present_k", "present_v"],
        dynamic_axes={"input_ids": {1: "T"}, "past_k": {3: "P"}, "past_v": {3: "P"},
                      "present_k": {3: "S"}, "present_v": {3: "S"}},
    )
    # check against PyTorch, including an empty cache (P=0)
    import onnxruntime as ort
    sess = ort.InferenceSession(fp32, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = gpt(torch.tensor([[5, 6, 7, 8, 9]]))[0][:, -1, :].numpy()
    e = np.zeros((L, 1, H, 0, hd), np.float32)
    lg, k, v = sess.run(None, {"input_ids": np.array([[5, 6, 7, 8]], np.int64), "past_k": e, "past_v": e})
    lg2, _, _ = sess.run(None, {"input_ids": np.array([[9]], np.int64), "past_k": k, "past_v": v})
    err = float(np.abs(lg2 - ref).max())
    print(f"fp32 ONNX vs PyTorch (with KV cache): max abs diff {err:.2e}")
    assert err < 1e-2, "ONNX export does not match PyTorch"

    from onnxruntime.quantization import quantize_dynamic, QuantType
    q8 = os.path.join(args.out, "junior_int8.onnx")
    quantize_dynamic(fp32, q8, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gather"])
    sess8 = ort.InferenceSession(q8, providers=["CPUExecutionProvider"])
    lg8, k8, v8 = sess8.run(None, {"input_ids": np.array([[5, 6, 7, 8]], np.int64), "past_k": e, "past_v": e})
    lg8, _, _ = sess8.run(None, {"input_ids": np.array([[9]], np.int64), "past_k": k8, "past_v": v8})
    top_ref, top_q = ref[0].argsort()[-5:][::-1], lg8[0].argsort()[-5:][::-1]
    print(f"int8 top-5 tokens {top_q.tolist()} vs fp32 {top_ref.tolist()}")
    for f in (fp32, q8):
        print(f"{os.path.basename(f)}: {os.path.getsize(f)/1e6:.1f} MB")
    os.remove(fp32)
    # split into <45 MB parts so each file fits GitHub's limits
    data = open(q8, "rb").read()
    part = 45 * 1024 * 1024
    n = 0
    for i in range(0, len(data), part):
        with open(os.path.join(args.out, f"junior_int8.part{n}"), "wb") as f:
            f.write(data[i:i + part])
        n += 1
    os.remove(q8)
    import json
    json.dump({"parts": n, "bytes": len(data), "n_layer": L, "n_head": H, "head_dim": hd,
               "block_size": gpt.cfg.block_size, "vocab_size": gpt.cfg.vocab_size},
              open(os.path.join(args.out, "model.json"), "w"))
    print(f"wrote {n} parts to {args.out}")


if __name__ == "__main__":
    main()
