"""Evaluation for the Junior paper.

  python evaluate.py --dir release --val data/val.bin --out results/

1. Perplexity on held-out news (fp32 PyTorch), optionally on the int8 ONNX model.
2. Tokenizer fertility on held-out news.
3. Factual QA in three groups, greedy decoding, scored by keyword match:
   A  facts in the hand-written fine-tuning set, asked with a training phrasing
   B  the same facts asked with new phrasings never seen in training
   C  stable facts about Nepal that are NOT in the hand-written set (only news could teach them)
"""
import argparse, json, math, os, re, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chat import load, reply

# (question, list of acceptable keywords; any one counts as correct)
QA = {
    "A": [
        ("नेपालको राजधानी कहाँ हो?", ["काठमाडौँ", "काठमाडौं"]),
        ("नेपालमा कति प्रदेश छन्?", ["सात", "७"]),
        ("नेपालमा कति जिल्ला छन्?", ["७७", "सतहत्तर"]),
        ("नेपालको राष्ट्रिय फूल के हो?", ["लालीगुराँस"]),
        ("नेपालको राष्ट्रिय पक्षी के हो?", ["डाँफे"]),
        ("नेपालको मुद्रा के हो?", ["रुपैयाँ"]),
        ("गौतम बुद्ध कहाँ जन्मनुभएको हो?", ["लुम्बिनी"]),
        ("नेपालको राष्ट्रिय खेल के हो?", ["भलिबल"]),
    ],
    "B": [
        ("नेपालको राजधानी सहरको नाम के हो?", ["काठमाडौँ", "काठमाडौं"]),
        ("नेपाल कति वटा प्रदेशमा विभाजित छ?", ["सात", "७"]),
        ("सगरमाथा कति मिटर अग्लो छ?", ["८,८४८", "८८४८", "8848"]),
        ("लालीगुराँस कुन देशको राष्ट्रिय फूल हो?", ["नेपाल"]),
        ("बुद्धको जन्मस्थल कुन जिल्लामा पर्छ?", ["रूपन्देही", "रुपन्देही"]),
        ("गण्डकी प्रदेशको राजधानी कुन सहर हो?", ["पोखरा"]),
        ("एकसिङ्गे गैँडा कुन राष्ट्रिय निकुञ्जमा पाइन्छ?", ["चितवन"]),
        ("नेपालको सबैभन्दा ठूलो चाड कुन हो?", ["दसैँ", "दशैं", "दसैं"]),
        ("डेंगु कुन जीवको टोकाइबाट सर्छ?", ["लामखुट्टे"]),
        ("नेपालको संविधान कुन सालमा जारी भयो?", ["२०७२", "2015", "२०१५"]),
    ],
    "C": [
        ("सगरमाथाको पहिलो सफल आरोहण कहिले भयो?", ["१९५३", "1953", "२०१०"]),
        ("सगरमाथा पहिलो पटक चढ्ने नेपाली को हुन्?", ["तेन्जिङ", "तेन्जिंग"]),
        ("नेपालको सबैभन्दा ठूलो ताल कुन हो?", ["रारा"]),
        ("पशुपतिनाथ मन्दिर कुन नदीको किनारमा छ?", ["बागमती"]),
        ("नेपालको अन्तर्राष्ट्रिय विमानस्थलको नाम के हो?", ["त्रिभुवन"]),
        ("जानकी मन्दिर कुन सहरमा छ?", ["जनकपुर"]),
        ("नेपालको राष्ट्रिय जनावर के हो?", ["गाई"]),
        ("नेपालको सबैभन्दा लामो नदी कुन हो?", ["कर्णाली"]),
        ("फेवाताल कुन सहरमा छ?", ["पोखरा"]),
        ("नेपालको झण्डा कस्तो आकारको छ?", ["त्रिकोण", "त्रिभुज"]),
        ("बौद्धनाथ स्तूप कुन सहरमा छ?", ["काठमाडौँ", "काठमाडौं"]),
        ("नेपाली क्रिकेटको राष्ट्रिय खेल संघको नाम के हो?", ["क्यान", "क्रिकेट एसोसिएसन"]),
    ],
}


@torch.no_grad()
def perplexity(model, val, device, block=None, max_tokens=300_000):
    block = block or model.cfg.block_size
    data = np.memmap(val, dtype=np.uint16, mode="r")
    n = min(len(data) - 1, max_tokens)
    nll, cnt = 0.0, 0
    for s in range(0, n - block, block):
        x = torch.from_numpy(data[s:s + block].astype(np.int64))[None].to(device)
        y = torch.from_numpy(data[s + 1:s + 1 + block].astype(np.int64))[None].to(device)
        _, l = model(x, y)
        nll += l.item() * y.numel(); cnt += y.numel()
    return nll / cnt, cnt


def onnx_perplexity(model_dir, val, block=None, max_tokens=100_000):
    import onnxruntime as ort
    meta = json.load(open(os.path.join(model_dir, "model.json")))
    buf = b"".join(open(os.path.join(model_dir, f"junior_int8.part{i}"), "rb").read() for i in range(meta["parts"]))
    s = ort.InferenceSession(buf, providers=["CPUExecutionProvider"])
    data = np.memmap(val, dtype=np.uint16, mode="r")
    L, H, hd = meta["n_layer"], meta["n_head"], meta["head_dim"]
    block = block or meta["block_size"]
    nll, cnt = 0.0, 0
    # the graph returns only the last position's logits, so score with the KV cache, token by token in chunks
    for st in range(0, min(len(data) - 1, max_tokens) - block, block):
        seq = data[st:st + block + 1].astype(np.int64)
        e = np.zeros((L, 1, H, 0, hd), np.float32)
        lg, k, v = s.run(None, {"input_ids": seq[None, :1], "past_k": e, "past_v": e})
        for t in range(1, block + 1):
            z = lg[0].astype(np.float64); z -= z.max()
            nll += -(z[seq[t]] - math.log(np.exp(z).sum())); cnt += 1
            if t < block:
                lg, k, v = s.run(None, {"input_ids": seq[None, t:t + 1], "past_k": k, "past_v": v})
    return nll / cnt, cnt


def fertility(tok, val, n_docs=1000):
    data = np.memmap(val, dtype=np.uint16, mode="r")
    eot = tok.token_to_id("<|endoftext|>")
    ends = np.where(np.asarray(data[: 3_000_000]) == eot)[0][:n_docs]
    tokens = words = chars = byts = 0
    start = 0
    for e in ends:
        ids = data[start:e].tolist(); start = e + 1
        text = tok.decode(ids)
        tokens += len(ids); words += len(text.split()); chars += len(text); byts += len(text.encode("utf-8"))
    return {"docs": int(len(ends)), "tokens_per_word": tokens / words, "chars_per_token": chars / tokens,
            "bytes_per_word": byts / words, "bytes_per_char": byts / chars}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="folder with chat_model.pt and tokenizer.json")
    ap.add_argument("--base", default=None, help="optional base_model.pt for base perplexity")
    ap.add_argument("--val", required=True)
    ap.add_argument("--onnx", default=None, help="folder with junior_int8.part* and model.json")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    res = {}
    model, tok, device = load(args.dir)
    model.float()
    res["fertility"] = fertility(tok, args.val)
    print("fertility", res["fertility"])
    t0 = time.time()
    if args.base:
        from model import GPT, GPTConfig
        ck = torch.load(args.base, map_location="cpu", weights_only=False)
        bm = GPT(GPTConfig(**ck["config"])); bm.load_state_dict({k: v.float() for k, v in ck["model"].items()}); bm.eval()
        l, n = perplexity(bm, args.val, "cpu")
        res["base_val_loss"], res["base_val_ppl"], res["val_tokens_scored"] = l, math.exp(l), n
        print(f"base fp32: loss {l:.4f} ppl {math.exp(l):.2f} on {n} tokens ({time.time()-t0:.0f}s)")
    l, n = perplexity(model, args.val, device)
    res["chat_val_loss"], res["chat_val_ppl"] = l, math.exp(l)
    print(f"chat fp32: loss {l:.4f} ppl {math.exp(l):.2f}")
    if args.onnx:
        # compare fp32 and int8 on the same 20k tokens
        l32, n32 = perplexity(model, args.val, device, max_tokens=20_480)
        l8, n8 = onnx_perplexity(args.onnx, args.val, max_tokens=20_480)
        res["quant"] = {"tokens": n8, "fp32_loss": l32, "int8_loss": l8, "fp32_ppl": math.exp(l32), "int8_ppl": math.exp(l8)}
        print("quant", res["quant"])
    rows, score = [], {}
    for g, items in QA.items():
        ok = 0
        for q, keys in items:
            a = reply(model, tok, device, q, max_new_tokens=120, temperature=0)
            hit = any(k in a for k in keys)
            ok += hit
            rows.append({"group": g, "question": q, "keywords": keys, "answer": a, "correct": hit})
        score[g] = {"correct": ok, "total": len(items)}
        print(g, ok, "/", len(items))
    res["factual"] = score
    json.dump(res, open(os.path.join(args.out, "eval.json"), "w"), ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "factual_qa.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
