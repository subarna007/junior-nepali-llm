"""Romanized Nepali -> Devanagari, fully offline.

"nepal ko rajdhani kaha ho?"  ->  "नेपालको राजधानी कहाँ हो?"

Casual romanized Nepali is ambiguous: "t" can be त or ट, "a" can be अ or आ,
"i" can be इ or ई, and people drop the nasal in "kaha" (कहाँ). So for each word we
generate every plausible Devanagari spelling, then let HimalGPT's own tokenizer
pick: its 32k vocabulary was learned from millions of Nepali articles, so a real,
common word is encoded in very few tokens while a misspelling breaks into many.
"""
import itertools
import re

CONS = [  # longest first
    ("ksh", ["क्ष"]), ("chh", ["छ"]), ("gy", ["ज्ञ", "ग्य"]), ("ng", ["ङ", "ंग", "ङ्ग", "न्ग"]),
    ("kh", ["ख"]), ("gh", ["घ"]), ("ch", ["च", "छ"]), ("jh", ["झ"]),
    ("th", ["थ", "ठ"]), ("dh", ["ध", "ढ"]), ("ph", ["फ"]), ("bh", ["भ"]), ("sh", ["श", "ष"]),
    ("k", ["क"]), ("g", ["ग"]), ("c", ["च"]), ("j", ["ज"]), ("t", ["त", "ट"]), ("d", ["द", "ड"]),
    ("n", ["न", "ण"]), ("p", ["प"]), ("f", ["फ"]), ("b", ["ब"]), ("m", ["म"]), ("y", ["य"]),
    ("r", ["र"]), ("l", ["ल"]), ("w", ["व"]), ("v", ["व"]), ("s", ["स", "श", "ष"]), ("h", ["ह"]),
    ("z", ["ज"]), ("q", ["क"]), ("x", ["छ", "क्स"]),
]
VOW = ["aa", "ai", "au", "ee", "ii", "oo", "uu", "a", "i", "u", "e", "o"]
INDEP = {"a": ["अ", "आ"], "aa": ["आ"], "i": ["इ", "ई"], "ee": ["ई"], "ii": ["ई"], "u": ["उ", "ऊ"],
         "oo": ["ऊ"], "uu": ["ऊ"], "e": ["ए"], "ai": ["ऐ"], "o": ["ओ"], "au": ["औ"]}
MATRA = {"a": ["", "ा"], "aa": ["ा"], "i": ["ि", "ी"], "ee": ["ी"], "ii": ["ी"], "u": ["ु", "ू"],
         "oo": ["ू"], "uu": ["ू"], "e": ["े"], "ai": ["ै", "ाइ"], "o": ["ो"], "au": ["ौ", "ाउ"]}
HALANT, ANUSVARA, CHANDRA = "्", "ं", "ँ"
MAX_CANDIDATES = 6000
LATIN_WORD = re.compile(r"[A-Za-z]+")
DEV = re.compile(r"[\u0900-\u097F]")

# Postpositions are written joined to the word before them in Nepali: "nepal ko" -> नेपालको
POSTPOS = {"ko": "को", "ka": "का", "ki": "की", "le": "ले", "lai": "लाई", "laai": "लाई", "ma": "मा",
           "maa": "मा", "bata": "बाट", "baata": "बाट", "dekhi": "देखि", "sanga": "सँग", "sang": "सँग",
           "samma": "सम्म", "haru": "हरू", "bare": "बारे", "barema": "बारेमा", "tira": "तिर", "bhanda": "भन्दा", "vanda": "भन्दा"}
# Very common words: fixed spellings beat guessing.
COMMON = {"ho": "हो", "hau": "हौ", "hun": "हुन्", "cha": "छ", "chha": "छ", "chhan": "छन्", "chan": "छन्",
          "ke": "के", "kaha": "कहाँ", "kahaa": "कहाँ", "kati": "कति", "kasari": "कसरी", "kun": "कुन",
          "kina": "किन", "kahile": "कहिले", "ko": "को", "timi": "तिमी", "tapai": "तपाईं", "tapain": "तपाईं",
          "ma": "म", "hamro": "हाम्रो", "mero": "मेरो", "ra": "र", "pani": "पनि", "yo": "यो", "tyo": "त्यो",
          "nepal": "नेपाल", "nepali": "नेपाली", "namaste": "नमस्ते", "namaskar": "नमस्कार",
          "bhannus": "भन्नुहोस्", "bataunus": "बताउनुहोस्",
          "bataunuhos": "बताउनुहोस्", "bataunuhosh": "बताउनुहोस्", "dinuhos": "दिनुहोस्", "garne": "गर्ने",
          "kathmandu": "काठमाडौँ", "pokhara": "पोखरा", "lumbini": "लुम्बिनी", "sagarmatha": "सगरमाथा",
          "everest": "सगरमाथा", "cricket": "क्रिकेट", "football": "फुटबल", "trekking": "ट्रेकिङ",
          "rog": "रोग", "lakshan": "लक्षण", "upachar": "उपचार", "doctor": "डाक्टर", "aspatal": "अस्पताल",
          "samachar": "समाचार", "khabar": "खबर", "rajniti": "राजनीति", "sarkar": "सरकार",
          "pradhanmantri": "प्रधानमन्त्री", "paryatan": "पर्यटन", "swasthya": "स्वास्थ्य",
          "dashain": "दसैँ", "dasain": "दसैँ", "tihar": "तिहार", "team": "टिम", "durbar": "दरबार", "square": "स्क्वायर",
          "news": "समाचार", "world": "विश्व", "cup": "कप", "hospital": "अस्पताल", "school": "विद्यालय",
          # chat-style spellings
          "k": "के", "kk": "के के", "xa": "छ", "xha": "छ", "xan": "छन्", "xu": "छु", "chu": "छु", "chhu": "छु",
          "thaxa": "थाहा छ", "thacha": "थाहा छ", "thaha": "थाहा", "nam": "नाम", "naam": "नाम", "ni": "नि", "hai": "है",
          "hajur": "हजुर", "ramro": "राम्रो", "malai": "मलाई", "timilai": "तिमीलाई", "tapailai": "तपाईंलाई", "man": "मन",
          "parcha": "पर्छ",
          # places
          "america": "अमेरिका", "amerika": "अमेरिका", "india": "भारत", "bharat": "भारत", "china": "चीन", "chin": "चीन",
          "japan": "जापान", "korea": "कोरिया", "qatar": "कतार", "dubai": "दुबई", "australia": "अस्ट्रेलिया", "uk": "बेलायत",
          "london": "लन्डन", "lalitpur": "ललितपुर", "bhaktapur": "भक्तपुर", "chitwan": "चितवन", "biratnagar": "विराटनगर",
          "birgunj": "वीरगञ्ज", "dharan": "धरान", "butwal": "बुटवल", "janakpur": "जनकपुर", "mustang": "मुस्ताङ",
          "annapurna": "अन्नपूर्ण"}
ENGLISH = set(("a an the is are was were am be do does did you your i me my we our they he she it this that "
               "what who where when why how which like love know tell about please can could would should will hello hi hey "
               "thanks thank of in on at for to from with and or not no yes good bad best price country capital").split())


def looks_english(text):
    w = re.findall(r"[a-z]+", text.lower())
    return len(w) >= 2 and sum(x in ENGLISH for x in w) / len(w) >= 0.5
NOT_AFTER_KO = {"ho", "hau", "hun", "hoo", "hou"}  # "timi ko hau" = who are you, keep separate


def _units(word):
    """Split a romanized word into ('C', key) / ('V', key) units, longest match first."""
    out, i = [], 0
    while i < len(word):
        for k in VOW:
            if word.startswith(k, i):
                out.append(("V", k)); i += len(k); break
        else:
            for k, _ in CONS:
                if word.startswith(k, i):
                    out.append(("C", k)); i += len(k); break
            else:
                i += 1  # unknown letter: skip
    return out


def _option_lists(word, alternates=True):
    cons = dict(CONS)
    units = _units(word)
    opts = []
    for j, (kind, key) in enumerate(units):
        nxt = units[j + 1] if j + 1 < len(units) else None
        if kind == "V":
            prev_c = j > 0 and units[j - 1][0] == "C"
            base = MATRA[key] if prev_c else INDEP[key]
            if not alternates:
                base = base[:1]
            if nxt is None:  # word-final vowel may carry a dropped nasal: kaha -> कहाँ
                base = base + [b + CHANDRA for b in base]
            opts.append(base)
        else:
            letters = cons[key] if alternates else cons[key][:1]
            if nxt is not None and nxt[0] == "V":
                opts.append(letters)                      # vowel sign follows
            elif nxt is not None:                         # consonant cluster
                choices = [l + HALANT for l in letters] + letters
                if key in ("n", "m"):
                    choices.append(ANUSVARA)              # dengu -> डेंगु
                if key == "n" and nxt[1] in ("c", "ch", "j", "jh"):
                    choices.append("ञ्")                  # nikunja -> निकुञ्ज
                opts.append(choices)
            else:                                         # word-final consonant
                fin = letters + [l + HALANT for l in letters]
                if key == "n" and j > 0 and units[j - 1][0] == "V":
                    fin += [ANUSVARA, CHANDRA]                # dashain -> दसैं
                opts.append(fin)
    return opts


def candidates(word):
    w = word.lower()
    opts = _option_lists(w)
    size = 1
    for o in opts:
        size *= len(o)
    if size > MAX_CANDIDATES:
        opts = _option_lists(w, alternates=False)
    return ["".join(p) for p in itertools.islice(itertools.product(*opts), MAX_CANDIDATES)]


class Transliterator:
    """freq (optional): array of 8*ln(count+1) per token from held-out news (token_freq.bin).
    With it, spellings are ranked by unigram log-probability; without it, by token count."""

    def __init__(self, tokenizer, freq=None):
        self.tok = tokenizer
        self.freq = freq
        self.cache = {}

    def score(self, ids):
        if self.freq is None:
            return len(ids) * 1000 + sum(ids) / 1e6
        return sum(14.1 - self.freq[t] / 8 for t in ids)

    def word(self, w):
        lw = w.lower()
        if lw in self.cache:
            return self.cache[lw]
        cands = candidates(lw)
        if not cands:
            return w
        encs = self.tok.encode_batch([" " + c for c in cands])
        best = min(range(len(cands)), key=lambda i: (self.score(encs[i].ids), i))
        self.cache[lw] = cands[best]
        return cands[best]

    def sentence(self, text):
        parts = re.findall(r"[A-Za-z]+|[^A-Za-z]+", text)
        res, last_joined = [], False
        for i, p in enumerate(parts):
            if not LATIN_WORD.fullmatch(p):
                res.append(p)
                continue
            lw = p.lower()
            nxt = next((parts[j].lower() for j in range(i + 1, len(parts)) if LATIN_WORD.fullmatch(parts[j])), None)
            prev_is_word = len(res) >= 2 and res[-1] == " " and DEV.search(res[-2] or "")
            if lw in POSTPOS and prev_is_word and not last_joined and not (lw == "ko" and nxt in NOT_AFTER_KO) \
                    and not (lw == "ma" and i == 0):
                res.pop()                       # drop the space: नेपाल + को
                res[-1] = res[-1] + POSTPOS[lw]
                last_joined = True
                continue
            last_joined = False
            if lw in COMMON:
                res.append(COMMON[lw])
            elif lw in POSTPOS:
                res.append(POSTPOS[lw])
            else:
                res.append(self.word(p))
        return re.sub(r"\.(\s|$)", r"।\1", "".join(res))


def needs_translit(text):
    return bool(LATIN_WORD.search(text)) and not DEV.search(text)
