"""BM25 search over Nepali passages, with light suffix stripping.

Nepali attaches postpositions to words (नेपाल + को = नेपालको), so a plain word match misses
most hits. We strip common suffixes before indexing and searching. The same algorithm is
implemented in web/retrieval.js; test_retrieval.py checks both give identical results.
"""
import math, re, unicodedata

SUFFIXES = sorted(["हरूलाई", "हरूको", "हरूका", "हरूमा", "हरूले", "हरूबाट", "हरूसँग", "हरू", "हरु",
                   "द्वारा", "सँगै", "सँग", "बाट", "देखि", "सम्म", "लाई", "भन्दा", "बारे", "बारेमा", "तिर",
                   "मा", "ले", "को", "का", "की", "माथि", "भित्र"], key=len, reverse=True)
STOP = set("""हो छ छन् थियो थिए र पनि के कति कहाँ कुन को कसरी किन कहिले यो त्यो यी ती भएको भएका गर्ने गरेको
गरेका गर्न गरी भने भन्ने तथा वा एक यस उक्त सो अनि त बारे बताउनुहोस् भन्नुहोस् दिनुहोस् जानकारी सम्बन्धी
छ? हो? म तिमी तपाईं मलाई हुन् हुन्छ हुने रहेको रहेका गर्छ गर्छन् लागि अनुसार""".split())
WORD = re.compile(r"[\u0900-\u0963\u0966-\u097F\w]+")


def stem(w):
    for s in SUFFIXES:
        if w.endswith(s) and len(w) - len(s) >= 2:
            return w[: -len(s)]
    return w


def terms(text):
    text = unicodedata.normalize("NFC", text.lower())
    out = []
    for w in WORD.findall(text):
        if w in STOP:
            continue
        s = stem(w)
        if s and s not in STOP:
            out.append(s)
    return out


class BM25:
    def __init__(self, passages, k1=1.2, b=0.75, index_texts=None):
        """index_texts (optional): text to index for each passage, e.g. its example questions + the passage."""
        self.passages = passages
        self.k1, self.b = k1, b
        self.index = {}  # term -> list of (doc, tf)
        self.lens = []
        for i, p in enumerate(index_texts or passages):
            ts = terms(p)
            self.lens.append(len(ts))
            tf = {}
            for t in ts:
                tf[t] = tf.get(t, 0) + 1
            for t, c in tf.items():
                self.index.setdefault(t, []).append((i, c))
        self.n = len(passages)
        self.avg = sum(self.lens) / max(1, self.n)
        self.idf = {t: math.log(1 + (self.n - len(v) + 0.5) / (len(v) + 0.5)) for t, v in self.index.items()}

    def search(self, query, k=3, exclude=None):
        scores = {}
        for t in set(terms(query)):
            if t not in self.index:
                continue
            idf = self.idf[t]
            for d, tf in self.index[t]:
                denom = tf + self.k1 * (1 - self.b + self.b * self.lens[d] / self.avg)
                scores[d] = scores.get(d, 0.0) + idf * tf * (self.k1 + 1) / denom
        if exclude is not None:
            scores.pop(exclude, None)
        ranked = sorted(scores.items(), key=lambda x: (-round(x[1], 6), x[0]))[:k]
        return [(d, s) for d, s in ranked]


# Prompt format shared by training, evaluation and the website.
MIN_SCORE = 6.0   # below this the best passage is treated as unrelated


def format_prompt(question, contexts):
    """contexts: list of passage strings (may be empty)."""
    if not contexts:
        return question.strip()
    ctx = "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    return f"सन्दर्भ:\n{ctx}\n\nप्रश्न: {question.strip()}"


def trim(text, max_chars=420):
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    j = max(cut.rfind("।"), cut.rfind("?"))
    return cut[: j + 1] if j > 100 else cut
