"""Stage 1: data. Download Nepali text, train our own tokenizer, tokenize to .bin,
and build the chat (SFT) dataset about Nepal.

Run on Kaggle (internet ON). Output goes to $WORK/data.
  python prepare.py            # real run
  python prepare.py --smoke    # tiny offline test with synthetic text
"""
import argparse, hashlib, json, os, random, re, sys, time, unicodedata

import numpy as np
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers, Regex

from curated import HEALTH, HEALTH_NOTE, curated_pairs

WORK = os.environ.get("WORK", "/kaggle/working/himalgpt")
DATA = os.path.join(WORK, "data")

PRETRAIN_SOURCES = [
    # (hf name, config, split, text column)
    ("mridul3301/nepali-text-corpus-64", None, "train", "Article"),
]
VAL_SOURCE = ("mridul3301/nepali-text-corpus-64", None, "test", "Article")

VOCAB_SIZE = int(os.environ.get("VOCAB_SIZE", 32000))
TOK_SAMPLE_CHARS = int(float(os.environ.get("TOK_SAMPLE_CHARS", 3e8)))
TARGET_TOKENS = int(float(os.environ.get("TARGET_TOKENS", 1.6e9)))
VAL_DOCS = int(os.environ.get("VAL_DOCS", 4000))
SFT_NEWS_DOCS = int(os.environ.get("SFT_NEWS_DOCS", 200000))
SFT_MAX_LEN = 512

SPECIAL = ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|pad|>"]

# ---------------------------------------------------------------- cleaning
DEV_RE = re.compile(r"[\u0900-\u097F]")
WS_RE = re.compile(r"[ \t\u00a0\u200b\u200c\ufeff]+")


def clean(t):
    if not t:
        return ""
    t = unicodedata.normalize("NFC", str(t)).replace("\r", "")
    t = WS_RE.sub(" ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def is_good(t, min_len=200):
    if len(t) < min_len:
        return False
    nonspace = len(t) - t.count(" ") - t.count("\n")
    return nonspace > 0 and len(DEV_RE.findall(t)) / nonspace >= 0.6


def doc_hash(t):
    return int.from_bytes(hashlib.blake2b(t[:300].encode(), digest_size=8).digest(), "little")


# ---------------------------------------------------------------- sources
def stream_docs(source, shuffle=True, smoke=False):
    """Yield cleaned, deduplicated documents."""
    if smoke:
        yield from smoke_docs()
        return
    from datasets import load_dataset
    name, cfg, split, col = source
    ds = load_dataset(name, cfg, split=split, streaming=True)
    if shuffle:
        ds = ds.shuffle(seed=1234, buffer_size=20000)
    seen = set()
    for row in ds:
        t = clean(row.get(col))
        if not is_good(t):
            continue
        h = doc_hash(t)
        if h in seen:
            continue
        seen.add(h)
        yield t


def smoke_docs():
    """Synthetic Nepali text for offline testing (built from curated answers)."""
    from curated import NEPAL_FACTS, IDENTITY
    texts = [a for _, a in NEPAL_FACTS] + [a for _, a in IDENTITY] + [a for _, a in HEALTH]
    rng = random.Random(0)
    topics_words = ["क्रिकेट", "फुटबल", "प्रधानमन्त्री", "संसद", "पर्यटक", "अस्पताल", "डेंगु", "बाढी"]
    for i in range(6000):
        k = rng.randint(2, 5)
        body = " ".join(rng.choice(texts) for _ in range(k))
        w = rng.choice(topics_words)
        yield f"{w} सम्बन्धी समाचार। {w} बारे आज नयाँ जानकारी आएको छ। {body} {w} {w} {w}।"


# ---------------------------------------------------------------- tokenizer
def train_tokenizer(smoke):
    path = os.path.join(DATA, "tokenizer.json")
    if os.path.exists(path):
        print("tokenizer exists, skipping")
        return Tokenizer.from_file(path)
    t0 = time.time()
    sample_path = os.path.join(DATA, "tok_sample.txt")
    n = 0
    with open(sample_path, "w", encoding="utf-8") as f:
        for doc in stream_docs(PRETRAIN_SOURCES[0], smoke=smoke):
            f.write(doc + "\n\n")
            n += len(doc)
            if n >= (2e6 if smoke else TOK_SAMPLE_CHARS):
                break
    print(f"tokenizer sample: {n/1e6:.1f}M chars in {time.time()-t0:.0f}s")

    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    # Keep Devanagari letters + vowel signs (\p{M}) together in one pre-token.
    # (GPT-2's regex splits words at every vowel sign, which is terrible for Nepali.)
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r" ?[\p{L}\p{M}]+| ?\p{N}| ?[^\s\p{L}\p{M}\p{N}]+|\s+"), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=(4000 if smoke else VOCAB_SIZE),
        min_frequency=2,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train([sample_path], trainer)
    tok.save(path)
    os.remove(sample_path)
    s = "नेपालको राजधानी काठमाडौँ हो र सगरमाथा विश्वको सबैभन्दा अग्लो हिमाल हो।"
    enc = tok.encode(s)
    print(f"tokenizer trained in {time.time()-t0:.0f}s, vocab={tok.get_vocab_size()}")
    print(f"  test: {len(s)} chars -> {len(enc.ids)} tokens: {enc.tokens[:20]}")
    assert tok.decode(enc.ids) == s, "tokenizer round-trip failed"
    return tok


# ---------------------------------------------------------------- pretrain bins
def write_bin(tok, docs, out_path, max_tokens, max_docs=None, log_every=2e7):
    eot = tok.token_to_id("<|endoftext|>")
    total, ndocs, t0, next_log = 0, 0, time.time(), log_every
    batch = []
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        def flush(b):
            nonlocal total
            arrs = []
            for e in tok.encode_batch(b):
                arrs.append(np.asarray(e.ids + [eot], dtype=np.uint16))
            a = np.concatenate(arrs)
            f.write(a.tobytes())
            total += len(a)
        for d in docs:
            batch.append(d)
            ndocs += 1
            if len(batch) >= 2000:
                flush(batch)
                batch = []
                if total >= next_log:
                    rate = total / (time.time() - t0)
                    print(f"  {os.path.basename(out_path)}: {total/1e6:.0f}M tokens, {ndocs} docs, {rate/1e6:.2f}M tok/s", flush=True)
                    next_log += log_every
            if total >= max_tokens or (max_docs and ndocs >= max_docs):
                break
        if batch:
            flush(batch)
    os.replace(tmp, out_path)
    print(f"wrote {out_path}: {total/1e6:.1f}M tokens from {ndocs} docs in {time.time()-t0:.0f}s")
    return total, ndocs


# ---------------------------------------------------------------- SFT data
TOPICS = {
    "राजनीति": ["प्रधानमन्त्री", "संसद", "मन्त्री", "सांसद", "पार्टी", "कांग्रेस", "एमाले", "माओवादी", "निर्वाचन", "सरकार", "राष्ट्रपति"],
    "खेलकुद": ["क्रिकेट", "फुटबल", "खेलाडी", "खेलकुद", "विकेट", "प्रतियोगिता", "च्याम्पियन", "एन्फा", "म्याच", "गोल गरे", "रन"],
    "पर्यटन": ["पर्यटक", "पर्यटन", "ट्रेकिङ", "हिमाल", "सगरमाथा", "आरोहण", "होटल", "पदयात्रा", "अन्नपूर्ण", "पोखरा"],
    "स्वास्थ्य": ["स्वास्थ्य", "अस्पताल", "रोग", "बिरामी", "उपचार", "डाक्टर", "संक्रमण", "औषधि", "खोप", "डेंगु"],
    "अर्थतन्त्र": ["अर्थतन्त्र", "बजेट", "बैंक", "सेयर", "लगानी", "राजस्व", "महँगी", "व्यापार", "आयात", "निर्यात"],
    "मनोरञ्जन": ["चलचित्र", "फिल्म", "गायक", "गायिका", "अभिनेत्री", "अभिनेता", "गीत", "सौन्दर्य", "मिस नेपाल", "कलाकार"],
    "शिक्षा": ["विद्यालय", "विश्वविद्यालय", "विद्यार्थी", "परीक्षा", "शिक्षक", "एसईई", "शिक्षा"],
    "मौसम र विपद्": ["वर्षा", "बाढी", "पहिरो", "भूकम्प", "मौसम", "हिमपात", "विपद्"],
}
TOPIC_Q = [
    "नेपालमा {t} क्षेत्रमा के भइरहेको छ?",
    "{t} सम्बन्धी कुनै नेपाली समाचार सुनाउनुहोस्।",
    "नेपालको {t} बारे जानकारी दिनुहोस्।",
    "{t}मा हालै के भयो?",
    "नेपालको {t} सम्बन्धी एउटा खबर भन्नुहोस्।",
]
ARTICLE_Q = [
    "यसबारे थप बताउनुहोस्: {h}",
    "यो खबरबारे के थाहा छ? {h}",
    "{h} — यसबारे विस्तारमा भन्नुहोस्।",
]
DISEASES = [d for d, _ in HEALTH] + ["क्यान्सर", "कोरोना", "एचआईभी", "मिर्गौला", "मुटुरोग", "आँखा", "दम"]
SENT_SPLIT = re.compile(r"(?<=[।?!])\s+|\n+")


def classify(text):
    best, score = None, 0
    for t, kws in TOPICS.items():
        s = sum(text.count(k) for k in kws)
        if s > score:
            best, score = t, s
    return best if score >= 3 else None


def sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(text) if len(s.strip()) > 15]


def lead(sents, k=3, max_chars=550):
    out, n = [], 0
    for s in sents[:k]:
        if n + len(s) > max_chars and out:
            break
        out.append(s)
        n += len(s)
    return " ".join(out)


def news_pairs(docs, rng):
    pairs, counts = [], {}
    for text in docs:
        sents = sentences(text)
        if len(sents) < 2 or len(sents[0]) > 300:
            continue
        topic = classify(text)
        ans = lead(sents)
        words = sents[0].split()
        head = " ".join(words[:10]) + ("..." if len(words) > 10 else "")
        note = HEALTH_NOTE if topic == "स्वास्थ्य" else ""
        if topic:
            counts[topic] = counts.get(topic, 0) + 1
            if rng.random() < 0.5:
                q = rng.choice(TOPIC_Q).format(t=topic)
            else:
                q = rng.choice(ARTICLE_Q).format(h=head)
            pairs.append((q, ans + note))
            if topic == "स्वास्थ्य":
                for d in DISEASES:
                    if d in text:
                        i = next((j for j, s in enumerate(sents) if d in s), None)
                        if i is not None:
                            a = lead(sents[i:], k=3)
                            q = rng.choice(["नेपालमा {d} को अवस्था कस्तो छ?", "{d} सम्बन्धी समाचार के छ?",
                                            "{d} बारे नेपालमा के भइरहेको छ?"]).format(d=d)
                            pairs.append((q, a + HEALTH_NOTE))
                        break
        elif rng.random() < 0.2:
            pairs.append((rng.choice(ARTICLE_Q).format(h=head), ans))
    print("  news SFT topics:", json.dumps(counts, ensure_ascii=False))
    return pairs


def xlsum_pairs(rng):
    """Optional: BBC Nepali articles with human-written summaries (XL-Sum)."""
    try:
        from datasets import load_dataset
        ds = load_dataset("csebuetnlp/xlsum", "nepali", split="train")
    except Exception as e:  # dataset format may change; it's optional
        print("  xlsum unavailable, skipping:", repr(e)[:200])
        return []
    pairs = []
    for r in ds:
        title, summ = clean(r.get("title")), clean(r.get("summary"))
        if title and summ and DEV_RE.search(summ):
            q = rng.choice(["{t} — यसबारे बताउनुहोस्।", "यो समाचारको सार के हो? {t}", "{t} बारे छोटकरीमा भन्नुहोस्।"]).format(t=title)
            pairs.append((q, summ))
    print(f"  xlsum pairs: {len(pairs)}")
    return pairs


def encode_sft(tok, pairs, path):
    u, a, e = (tok.token_to_id(x) for x in ("<|user|>", "<|assistant|>", "<|endoftext|>"))
    qs = tok.encode_batch([p[0] for p in pairs])
    ans = tok.encode_batch([p[1] for p in pairs])
    toks, masks, offs = [], [], [0]
    for qe, ae in zip(qs, ans):
        prompt = [u] + qe.ids + [a]
        reply = ae.ids + [e]
        ids = (prompt + reply)[:SFT_MAX_LEN]
        m = ([0] * len(prompt) + [1] * len(reply))[:SFT_MAX_LEN]
        if sum(m) == 0:
            continue
        toks.extend(ids)
        masks.extend(m)
        offs.append(len(toks))
    np.savez(path, tokens=np.asarray(toks, np.uint16), mask=np.asarray(masks, np.uint8),
             offsets=np.asarray(offs, np.int64))
    print(f"wrote {path}: {len(offs)-1} conversations, {len(toks)/1e6:.2f}M tokens")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    smoke = args.smoke
    rng = random.Random(42)

    tok = train_tokenizer(smoke)

    tr = os.path.join(DATA, "train.bin")
    if not os.path.exists(tr):
        write_bin(tok, stream_docs(PRETRAIN_SOURCES[0], smoke=smoke), tr,
                  max_tokens=(3e6 if smoke else TARGET_TOKENS))
    va = os.path.join(DATA, "val.bin")
    sft_path = os.path.join(DATA, "sft_train.npz")
    if not (os.path.exists(va) and os.path.exists(sft_path)):
        # val.bin = first VAL_DOCS docs of the test split; SFT news from the rest
        docs = stream_docs(VAL_SOURCE, smoke=smoke)
        write_bin(tok, docs, va, max_tokens=1e12, max_docs=(300 if smoke else VAL_DOCS))
        n_news = 3000 if smoke else SFT_NEWS_DOCS
        news_docs = (d for i, d in zip(range(n_news), docs))
        pairs = news_pairs(news_docs, rng)
        if not smoke:
            pairs += xlsum_pairs(rng)
        pairs += curated_pairs()
        rng.shuffle(pairs)
        n_val = max(50, len(pairs) // 100)
        with open(os.path.join(DATA, "sft_examples.jsonl"), "w", encoding="utf-8") as f:
            for q, a in pairs[:300]:
                f.write(json.dumps({"user": q, "assistant": a}, ensure_ascii=False) + "\n")
        encode_sft(tok, pairs[n_val:], sft_path)
        encode_sft(tok, pairs[:n_val], os.path.join(DATA, "sft_val.npz"))

    meta = {"vocab_size": tok.get_vocab_size(), "special": {s: tok.token_to_id(s) for s in SPECIAL},
            "train_tokens": os.path.getsize(tr) // 2, "val_tokens": os.path.getsize(va) // 2}
    with open(os.path.join(DATA, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("meta:", meta)


if __name__ == "__main__":
    main()
