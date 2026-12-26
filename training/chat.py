"""Talk to HimalGPT, or run the evaluation questions.

  python chat.py                      # interactive chat (GPU if available, else CPU)
  python chat.py --eval               # answer a fixed set of Nepal questions -> samples.md
  python chat.py --base --eval        # same, using the pretrained (non-chat) model as text completer
  python chat.py --dir path/to/release
"""
import argparse, os, sys

import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig
from curated import HEALTH_NOTE
from translit import Transliterator, needs_translit, looks_english

HEALTH_WORDS = ["रोग", "स्वास्थ्य", "लक्षण", "उपचार", "औषधि", "ज्वरो", "दुख", "बिरामी", "डाक्टर", "संक्रमण",
                "डेंगु", "हैजा", "टाइफाइड", "क्षयरोग", "मलेरिया", "मधुमेह", "प्रेसर", "छाला", "लुतो", "दाद", "जन्डिस"]

EVAL_QUESTIONS = [
    "नमस्ते",
    "तिमी को हौ?",
    "नेपालको राजधानी कहाँ हो?",
    "सगरमाथाको उचाइ कति हो?",
    "नेपालमा ट्रेकिङका लागि राम्रो ठाउँ कुन हो?",
    "पोखराबारे बताउनुहोस्।",
    "नेपालमा खेलकुद क्षेत्रमा के भइरहेको छ?",
    "नेपाली क्रिकेट टोलीबारे बताउनुहोस्।",
    "नेपालको राजनीति सम्बन्धी कुनै समाचार सुनाउनुहोस्।",
    "नेपालको पर्यटन बारे जानकारी दिनुहोस्।",
    "डेंगु के हो?",
    "लुतो लागेमा के गर्ने?",
    "नेपालमा मधुमेहको समस्या कस्तो छ?",
    "उचाइ लाग्ने रोगबाट कसरी बच्ने?",
    "दसैँ र तिहारबारे बताउनुहोस्।",
    "नेपालको अर्थतन्त्र कस्तो छ?",
]
BASE_PROMPTS = ["नेपालको राजधानी", "काठमाडौँ, असोज १५ ।", "नेपाली क्रिकेट टोलीले", "स्वास्थ्य मन्त्रालयका अनुसार", "पोखरा"]


def find_dir():
    for d in [os.environ.get("WORK", "/kaggle/working/himalgpt"), "release", "."]:
        if os.path.exists(os.path.join(d, "tokenizer.json")) or os.path.exists(os.path.join(d, "data", "tokenizer.json")):
            return d
    sys.exit("could not find tokenizer.json; pass --dir")


def load(d, base=False, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok_path = os.path.join(d, "tokenizer.json")
    if not os.path.exists(tok_path):
        tok_path = os.path.join(d, "data", "tokenizer.json")
    tok = Tokenizer.from_file(tok_path)
    name = "base_model.pt" if base else "chat_model.pt"
    for p in [os.path.join(d, name), os.path.join(d, "ckpt", name)]:
        if os.path.exists(p):
            ck = torch.load(p, map_location="cpu", weights_only=False)
            break
    else:
        sys.exit(f"{name} not found under {d}")
    model = GPT(GPTConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    if device == "cuda":
        model.half()
    return model, tok, device


def reply(model, tok, device, question, max_new_tokens=220, temperature=0.6):
    u, a, e = (tok.token_to_id(x) for x in ("<|user|>", "<|assistant|>", "<|endoftext|>"))
    ids = [u] + tok.encode(question.strip()).ids + [a]
    x = torch.tensor([ids], device=device)
    out = model.generate(x, max_new_tokens=max_new_tokens, temperature=temperature, stop_ids=(e, u))
    gen = [t for t in out[0, len(ids):].tolist() if t not in (e, u, a)]
    text = tok.decode(gen).strip()
    # safety net: health questions always carry the note, even if the model forgot it
    if any(w in question for w in HEALTH_WORDS) and "डाक्टर" not in text[-120:]:
        text += HEALTH_NOTE
    return text


def complete(model, tok, device, prompt, max_new_tokens=120):
    e = tok.token_to_id("<|endoftext|>")
    ids = tok.encode(prompt).ids
    out = model.generate(torch.tensor([ids], device=device), max_new_tokens=max_new_tokens,
                         temperature=0.8, stop_ids=(e,))
    return tok.decode(out[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d = args.dir or find_dir()
    model, tok, device = load(d, base=args.base)
    torch.manual_seed(0)

    if args.eval:
        lines = [f"# HimalGPT samples ({'base model' if args.base else 'chat model'})\n"]
        if args.base:
            for p in BASE_PROMPTS:
                lines.append(f"**Prompt:** {p}\n\n{complete(model, tok, device, p)}\n")
        else:
            for q in EVAL_QUESTIONS:
                lines.append(f"**प्रश्न:** {q}\n\n**उत्तर:** {reply(model, tok, device, q)}\n")
        text = "\n".join(lines)
        print(text)
        out = args.out or os.path.join(d, "samples_base.md" if args.base else "samples_chat.md")
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
        return

    fp = os.path.join(d, "token_freq.bin")
    freq = list(open(fp, "rb").read()) if os.path.exists(fp) else None
    tr = Transliterator(tok, freq)
    print("HimalGPT — type in Nepali (नेपाली) or romanized Nepali (nepal ko rajdhani kaha ho?). 'exit' to quit.")
    while True:
        try:
            q = input("\nतपाईं: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("exit", "quit"):
            break
        if q:
            if needs_translit(q) and looks_english(q):
                print("Junior: माफ गर्नुहोस्, म नेपाली मात्र बुझ्छु। (Sorry, I only understand Nepali.)")
                continue
            if needs_translit(q):
                q = tr.sentence(q)
                print(f"   ({q})")
            print("HimalGPT:", reply(model, tok, device, q))


if __name__ == "__main__":
    main()
