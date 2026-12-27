"""Junior v2 data: retrieval corpus + grounded chat examples + news text for mixing.

Builds, under $WORK/data_v2:
  corpus.json        passages for the browser search (KB facts + held-out news leads)
  sft2_train.npz     grounded chat examples (tokenised, loss on answers only)
  sft2_val.npz
  sft2_subset.jsonl  15k examples in text form, for the Qwen comparison (same examples as sft2_subset.npz)
  sft2_subset.npz
  mix.bin            ~20M tokens of pretraining text, mixed into fine-tuning to limit forgetting
  examples_v2.jsonl  a readable sample

The held-out news documents are recreated exactly as in prepare.py (same stream, seed and
filters): the first 4,000 are the validation set, the next 200,000 were v1's fine-tuning pool.
v2 uses that same pool for fine-tuning and the 60,000 documents after it for the search corpus.
"""
import argparse, json, multiprocessing as mp, os, random, sys, time

import numpy as np
from tokenizers import Tokenizer

from prepare import (ARTICLE_Q, PRETRAIN_SOURCES, TOPIC_Q, VAL_SOURCE, classify, lead, sentences,
                     smoke_docs, stream_docs)
from retrieval import BM25, MIN_SCORE, format_prompt, trim
import curated_v2 as C

WORK = os.environ.get("WORK", "/kaggle/working/v2")
OUT = os.path.join(WORK, "data_v2")
SFT_MAX_LEN = 640


_BM = None


def _search5(q):
    return [d for d, _ in _BM.search(q, 5)]


def take(gen, n):
    out = []
    for i, d in zip(range(n), gen):
        out.append(d)
    return out


def encode(tok, pairs, path):
    u, a, e = (tok.token_to_id(x) for x in ("<|user|>", "<|assistant|>", "<|endoftext|>"))
    qs = tok.encode_batch([p[0] for p in pairs])
    ans = tok.encode_batch([p[1] for p in pairs])
    toks, masks, offs, dropped = [], [], [0], 0
    for qe, ae in zip(qs, ans):
        prompt, reply = [u] + qe.ids + [a], ae.ids + [e]
        if len(prompt) + len(reply) > SFT_MAX_LEN:
            keep = SFT_MAX_LEN - len(reply)
            if keep < 24:
                dropped += 1
                continue
            prompt = [u] + qe.ids[len(qe.ids) - (keep - 2):] + [a]  # keep the question end
        toks += prompt + reply
        masks += [0] * len(prompt) + [1] * len(reply)
        offs.append(len(toks))
    np.savez(path, tokens=np.asarray(toks, np.uint16), mask=np.asarray(masks, np.uint8), offsets=np.asarray(offs, np.int64))
    print(f"wrote {path}: {len(offs)-1} examples, {len(toks)/1e6:.2f}M tokens, dropped {dropped}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tokenizer", required=True)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    smoke = args.smoke
    rng = random.Random(7)
    tok = Tokenizer.from_file(args.tokenizer)

    n_val, n_pool, n_corpus = (300, 3000, 1500) if smoke else (4000, 200_000, 60_000)
    docs = stream_docs(VAL_SOURCE, smoke=smoke)
    take(docs, n_val)                               # validation documents: skipped
    pool = take(docs, n_pool)                       # fine-tuning pool (same as v1)
    corpus_docs = take(docs, n_corpus)              # search corpus, unseen in fine-tuning
    print(f"pool {len(pool)} docs, corpus {len(corpus_docs)} docs")

    # ---------------- browser search corpus ----------------
    kb_p, kb_idx = C.kb_passages(), C.kb_index_texts()
    by_topic = {}
    for d in corpus_docs:
        t = classify(d) or "other"
        by_topic.setdefault(t, []).append(d)
    cap = {"राजनीति": 2500, "other": 3000}            # politics dominates the news; keep the corpus varied
    news_p = []
    for t, ds in by_topic.items():
        for d in ds[: cap.get(t, 1600)]:
            p = trim(lead(sentences(d), k=3, max_chars=320), 320)
            if len(p) > 80:
                news_p.append(p)
    rng.shuffle(news_p)
    news_p = news_p[: (800 if smoke else 12_000)]
    corpus = {"passages": kb_p + news_p, "index": kb_idx + news_p, "n_kb": len(kb_p)}
    json.dump(corpus, open(os.path.join(OUT, "corpus.json"), "w"), ensure_ascii=False)
    print(f"corpus: {len(kb_p)} KB + {len(news_p)} news passages; topics {[(t, len(v)) for t, v in by_topic.items()]}")

    # ---------------- index used to build training contexts ----------------
    pool_leads = [trim(lead(sentences(d), k=3, max_chars=320), 320) for d in pool]
    train_p = kb_p + pool_leads
    train_idx = kb_idx + pool_leads
    bm = BM25(train_p, index_texts=train_idx)
    n_kb = len(kb_p)
    print("training index built", len(train_p))

    pairs, kinds = [], {}

    def add(kind, q, ctx, a):
        pairs.append((format_prompt(q, ctx), a))
        kinds[kind] = kinds.get(kind, 0) + 1

    # (1) plain chat without context: identity, small talk, KB facts, honest "don't know"
    for q, a in C.plain_pairs():
        add("plain", q, [], a)

    # (2) KB facts with retrieved context; the gold passage is always among the 3, at a random position
    for qs, a in C.kb_qa():
        gold = train_p.index(a.replace(C.HEALTH_NOTE, "")) if a.replace(C.HEALTH_NOTE, "") in train_p else None
        for q in qs:
            for _ in range(6):
                hits = [d for d, s in bm.search(q, 6) if d != gold]
                others = [train_p[d] for d in rng.sample(hits, min(2, len(hits)))]
                ctx = others[:]
                ctx.insert(rng.randint(0, len(ctx)), a.replace(C.HEALTH_NOTE, ""))
                add("kb_rag", q, ctx, a)

    # (3) news questions grounded in a retrieved article: the answer summarises passage [1]
    cands = []
    for i, text in enumerate(pool):
        if len(cands) >= (2000 if smoke else 30_000):
            break
        sents = sentences(text)
        if len(sents) < 3 or len(sents[0]) > 300:
            continue
        topic = classify(text)
        words = sents[0].split()
        head = " ".join(words[:10]) + ("..." if len(words) > 10 else "")
        if topic and rng.random() < 0.6:
            q = rng.choice(TOPIC_Q).format(t=topic)
            ans = lead(sents, k=2, max_chars=400)
        elif rng.random() < 0.5:
            q = rng.choice(ARTICLE_Q).format(h=head)
            ans = lead(sents[1:], k=2, max_chars=400) or lead(sents, k=2)
        else:
            continue
        if topic == "स्वास्थ्य":
            ans += C.HEALTH_NOTE
        cands.append((i, q, ans))
    global _BM
    _BM = bm
    t0 = time.time()
    with mp.get_context("fork").Pool(max(1, os.cpu_count() or 1)) as P:
        found = P.map(_search5, [q for _, q, _ in cands], chunksize=200)
    print(f"news searches: {len(cands)} in {time.time()-t0:.0f}s")
    for (i, q, ans), hits in zip(cands, found):
        hits = [d for d in hits if d != n_kb + i]
        ctx = [train_p[d] for d in hits[:2]]
        ctx.insert(rng.randint(0, len(ctx)), pool_leads[i])  # the model must find the right passage
        add("news_rag", q, ctx, ans)

    # (4) honest "don't know" when the passages do not answer the question
    for qs, a in C.IDK:
        for q in qs:
            for _ in range(4):
                hits = bm.search(q, 3)
                add("idk_rag", q, [train_p[d] for d, s in hits], a)
    kb_items = C.kb_qa()
    for _ in range(len(kb_items) * 3):
        qs, a = rng.choice(kb_items)
        q = rng.choice(qs)
        # every passage that could answer this question (incl. duplicates of the fact) is excluded
        related = {d for d, s in bm.search(q, 40) if s >= 3.0}
        other_q = rng.choice(rng.choice(kb_items)[0])
        hits = [train_p[d] for d, s in bm.search(other_q, 10) if d not in related][:3]
        if len(hits) == 3:
            add("idk_absent", q, hits, C.IDK_NO_CONTEXT)

    print("example kinds:", kinds)
    rng.shuffle(pairs)
    n_val = max(200, len(pairs) // 100)
    val, train = pairs[:n_val], pairs[n_val:]
    with open(os.path.join(OUT, "examples_v2.jsonl"), "w", encoding="utf-8") as f:
        for q, a in train[:400]:
            f.write(json.dumps({"user": q, "assistant": a}, ensure_ascii=False) + "\n")
    encode(tok, train, os.path.join(OUT, "sft2_train.npz"))
    encode(tok, val, os.path.join(OUT, "sft2_val.npz"))
    # same subset for Junior and Qwen (fair comparison)
    sub = train[: (400 if smoke else 15_000)]
    with open(os.path.join(OUT, "sft2_subset.jsonl"), "w", encoding="utf-8") as f:
        for q, a in sub:
            f.write(json.dumps({"user": q, "assistant": a}, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "sft2_val.jsonl"), "w", encoding="utf-8") as f:
        for q, a in val:
            f.write(json.dumps({"user": q, "assistant": a}, ensure_ascii=False) + "\n")
    encode(tok, sub, os.path.join(OUT, "sft2_subset.npz"))

    # ---------------- pretraining text to mix into fine-tuning ----------------
    eot = tok.token_to_id("<|endoftext|>")
    target = 3e5 if smoke else 2e7
    arrs, total = [], 0
    batch = []
    for d in stream_docs(PRETRAIN_SOURCES[0], smoke=smoke):
        batch.append(d)
        if len(batch) == 2000:
            for enc in tok.encode_batch(batch):
                arrs.append(np.asarray(enc.ids + [eot], np.uint16)); total += len(enc.ids) + 1
            batch = []
            if total >= target:
                break
    np.concatenate(arrs).tofile(os.path.join(OUT, "mix.bin"))
    print(f"wrote mix.bin: {total/1e6:.1f}M tokens")
    json.dump({"kinds": kinds, "train": len(train), "val": len(val), "subset": len(sub),
               "corpus_kb": len(kb_p), "corpus_news": len(news_p), "mix_tokens": total},
              open(os.path.join(OUT, "meta_v2.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
