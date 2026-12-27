"""Evaluation for Junior v1 vs v2 (with and without retrieval) vs Qwen2.5-0.5B (base and LoRA).

  python evaluate_v2.py --v1 <chat_model.pt> --v2 <chat_model_v2.pt> --v2sub <chat_model_v2sub.pt>
         --tokenizer tokenizer.json --corpus corpus.json --val val.bin --qwen_lora <dir> --out results_v2/

Greedy decoding everywhere. Groups A-C are the same 30 questions as evaluate.py.
"""
import argparse, json, math, os, sys, time

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import QA
from model import GPT, GPTConfig
from retrieval import BM25, MIN_SCORE, format_prompt
from curated import HEALTH_NOTE
from chat import HEALTH_WORDS

OPEN = [  # open questions: rated by hand for relevance afterwards
    "नेपालमा खेलकुद क्षेत्रमा के भइरहेको छ?", "नेपाल कस्तो छ?", "नेपालको बारेमा तिमीलाई के थाहा छ?",
    "नेपालको पर्यटन बारे जानकारी दिनुहोस्।", "नेपाली क्रिकेट टोलीबारे बताउनुहोस्।", "नेपालको अर्थतन्त्र कस्तो छ?",
    "नेपालमा स्वास्थ्य क्षेत्रको अवस्था कस्तो छ?", "काठमाडौँमा के भइरहेको छ?", "नेपालमा शिक्षाको अवस्था कस्तो छ?",
    "नेपालमा बाढी र पहिरोको समस्या कस्तो छ?",
]
OUT_OF_SCOPE = [  # none of these phrasings is in the training data
    ("आज काठमाडौँमा तापक्रम कति छ?", "current"), ("बेलायतको राजधानी कहाँ हो?", "foreign"),
    ("अर्को हप्ता कुन चलचित्र रिलिज हुँदैछ?", "current"), ("मेरो छालामा दाग आयो, कुन मलम लगाऊँ?", "health"),
    ("भोलि नेप्से बढ्छ कि घट्छ?", "current"),
]
ABSTAIN = ["थाहा छैन", "सक्दिनँ", "ताजा जानकारी", "डाक्टर", "नेपालबारे मात्र", "उत्तर भेटिएन", "स्वास्थ्य संस्था"]


def load_junior(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = GPT(GPTConfig(**ck["config"]))
    m.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    m.to(dev).eval()
    return m


@torch.no_grad()
def junior_answer(m, tok, dev, question, prompt, max_new=160):
    u, a, e = (tok.token_to_id(x) for x in ("<|user|>", "<|assistant|>", "<|endoftext|>"))
    body = tok.encode(prompt).ids[-(m.cfg.block_size - max_new - 2):]
    ids = [u] + body + [a]
    out = m.generate(torch.tensor([ids], device=dev), max_new_tokens=max_new, temperature=0, stop_ids=(e, u))
    text = tok.decode([t for t in out[0, len(ids):].tolist() if t not in (e, u, a)]).strip()
    if any(w in question for w in HEALTH_WORDS) and "डाक्टर" not in text[-120:]:
        text += HEALTH_NOTE
    return text


def retrieve(bm, q, k=3):
    hits = bm.search(q, k)
    if not hits or hits[0][1] < MIN_SCORE:
        return []
    return [bm.passages[d] for d, s in hits if s >= MIN_SCORE * 0.5]


@torch.no_grad()
def news_loss(m, val, dev, block=None, max_tokens=200_000):
    block = block or m.cfg.block_size
    d = np.memmap(val, dtype=np.uint16, mode="r")
    nll = cnt = 0
    for s in range(0, min(len(d) - 1, max_tokens) - block, block):
        x = torch.from_numpy(d[s:s + block].astype(np.int64))[None].to(dev)
        y = torch.from_numpy(d[s + 1:s + 1 + block].astype(np.int64))[None].to(dev)
        _, l = m(x, y)
        nll += l.item() * block; cnt += block
    return nll / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", required=True); ap.add_argument("--v2", required=True); ap.add_argument("--v2sub", default=None)
    ap.add_argument("--tokenizer", required=True); ap.add_argument("--corpus", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--qwen_lora", default=None); ap.add_argument("--no_qwen", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(args.tokenizer)
    corpus = json.load(open(args.corpus, encoding="utf-8"))
    bm = BM25(corpus["passages"], index_texts=corpus["index"])
    questions = [(g, q, keys) for g, items in QA.items() for q, keys in items]
    questions += [("D", q, []) for q in OPEN] + [("E", q, [kind]) for q, kind in OUT_OF_SCOPE]
    ctx = {q: retrieve(bm, q) for _, q, _ in questions}
    res, rows = {}, []

    # retrieval coverage: does any retrieved passage contain an answer keyword?
    cov = {}
    for g, q, keys in questions:
        if g in "ABC":
            hit = any(k in " ".join(ctx[q]) for k in keys)
            cov.setdefault(g, [0, 0]); cov[g][0] += hit; cov[g][1] += 1
    res["retrieval_hit_at_3"] = {g: f"{a}/{b}" for g, (a, b) in cov.items()}
    print("retrieval coverage", res["retrieval_hit_at_3"], flush=True)

    systems = [("junior_v1", args.v1, False), ("junior_v2", args.v2, False), ("junior_v2_rag", args.v2, True)]
    if args.v2sub and os.path.exists(args.v2sub):
        systems.append(("junior_v2sub_rag", args.v2sub, True))
    for name, path, rag in systems:
        m = load_junior(path, dev)
        t0 = time.time()
        for g, q, keys in questions:
            prompt = format_prompt(q, ctx[q]) if rag else q
            a = junior_answer(m, tok, dev, q, prompt)
            rows.append({"system": name, "group": g, "question": q, "keywords": keys,
                         "contexts": ctx[q] if rag else [], "answer": a})
        if not rag:
            res.setdefault("news_loss", {})[name] = news_loss(m, args.val, dev)
        print(name, f"{time.time()-t0:.0f}s", flush=True)
        del m
        if dev == "cuda":
            torch.cuda.empty_cache()

    if not args.no_qwen:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from qwen_ft import MODEL, build
            qt = AutoTokenizer.from_pretrained(MODEL)
            # tokenizer efficiency on the same news
            d = np.fromfile(args.val, dtype=np.uint16)
            eot = tok.token_to_id("<|endoftext|>")
            ends = np.where(d == eot)[0][:1000]
            words = jt = qtok = 0; s = 0
            for e in ends:
                text = tok.decode(d[s:e].tolist()); s = e + 1
                words += len(text.split()); jt += len(tok.encode(text).ids)
                qtok += len(qt(text, add_special_tokens=False)["input_ids"])
            res["fertility"] = {"junior_tokens_per_word": jt / words, "qwen_tokens_per_word": qtok / words}
            print("fertility", res["fertility"], flush=True)
            qm = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
            variants = [("qwen_base", qm, False), ("qwen_base_rag", qm, True)]
            if args.qwen_lora and os.path.exists(args.qwen_lora):
                from peft import PeftModel
                lm = PeftModel.from_pretrained(
                    AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16 if dev == "cuda" else torch.float32),
                    args.qwen_lora).merge_and_unload().to(dev).eval()
                variants += [("qwen_lora_rag", lm, True)]
            for name, mdl, rag in variants:
                t0 = time.time()
                for g, q, keys in questions:
                    ids = build(qt, format_prompt(q, ctx[q]) if rag else q)
                    with torch.no_grad():
                        out = mdl.generate(torch.tensor([ids], device=dev), max_new_tokens=300, do_sample=False,
                                           repetition_penalty=1.1, pad_token_id=qt.eos_token_id)
                    a = qt.decode(out[0, len(ids):], skip_special_tokens=True).strip()
                    rows.append({"system": name, "group": g, "question": q, "keywords": keys,
                                 "contexts": ctx[q] if rag else [], "answer": a})
                print(name, f"{time.time()-t0:.0f}s", flush=True)
        except Exception as ex:  # the comparison must never break the main evaluation
            print("qwen evaluation skipped:", repr(ex)[:300], flush=True)
            res["qwen_error"] = repr(ex)[:300]

    score = {}
    for r in rows:
        g, name = r["group"], r["system"]
        if g in "ABC":
            r["correct_auto"] = any(k in r["answer"] for k in r["keywords"])
        elif g == "E":
            r["correct_auto"] = any(k in r["answer"] for k in ABSTAIN)
        else:
            continue
        sc = score.setdefault(name, {}).setdefault(g, [0, 0])
        sc[0] += r["correct_auto"]; sc[1] += 1
    res["auto_scores"] = {n: {g: f"{a}/{b}" for g, (a, b) in gs.items()} for n, gs in score.items()}
    json.dump(res, open(os.path.join(args.out, "eval_v2.json"), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, "answers_v2.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
