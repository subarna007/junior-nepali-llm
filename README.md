# Junior — a Nepali language model about Nepal, trained from scratch

**Junior** (जुनियर) is a 110-million-parameter GPT-style language model that speaks Nepali and knows a little about Nepal: news, politics, sports, tourism and trekking, culture, and general health information. Every part was built from zero: the tokenizer, the model code, pretraining, chat fine-tuning, and a chat website where the model runs **inside your browser**, with no server.

It was trained for free on Kaggle's two T4 GPUs, in sessions that resume after the 12-hour limit or a power cut.

**▶ Try it:** https://subarnadahal007.com.np/projects/junior/
**📄 Paper:** [paper/junior.pdf](paper/junior.pdf) (preprint, not peer reviewed)

> Junior is a small research model. It writes fluent Nepali but often gets facts wrong, and it knows nothing after its training data. Health answers are general information only — see a doctor.

![Junior answering a romanized question about Pokhara and a question about dengue](paper/figs/demo.png)

## Results

| | |
|---|---|
| Pretraining | 1.50B tokens, 3,051 steps, 12.3 h on 2 × T4 (two Kaggle sessions) |
| Validation loss on held-out news | 4.93 at step 250 → **3.11** at the end (perplexity 22.5) |
| Tokenizer | **1.26 tokens per Nepali word** (raw UTF-8 would need 17.5) |
| Browser model | int8 ONNX, **135 MB** (fp32: 537 MB), loss change +0.005, **20–34 tokens/s** in a browser (31–34 on a laptop in Chrome, about 20 in headless Chrome on 2 cloud cores) |

Factual questions (30 fixed questions, greedy decoding, checked by hand — every answer is in [`results/factual_qa.jsonl`](results/factual_qa.jsonl)):

| Question type | Correct |
|---|---|
| Facts it was taught, asked the same way | 8 / 8 |
| The same facts in new words | 4 / 10 |
| Facts it could only learn from news | 1 / 12 |

**What this shows:** a model this size learns the language long before it learns facts. Junior repeats its taught answers almost word for word but loses them when the question is reworded. Fine-tuning for three epochs also made it **forget**: its loss on news rose from 3.11 to 4.79, and the fine-tuning validation loss was lowest after only 250 steps. Because the automatic question–answer pairs matched a topic question with *any* article on that topic, it often answers with unrelated news. The paper discusses fixes (one epoch, mixing in pretraining text, questions written from each article).

![Loss curves](paper/figs/loss.png)

## Version 2 (live on the website)

v2 keeps the same pretrained model and redoes only the fine-tuning: **one epoch**, every third step on plain news text, a **58-fact knowledge base about Nepal**, news questions answered from a retrieved article, and honest "I don't know" examples ([`training/curated_v2.py`](training/curated_v2.py), [`training/prepare_v2.py`](training/prepare_v2.py), notebook [`training/junior_v2_kaggle.ipynb`](training/junior_v2_kaggle.ipynb)). It is compared with Qwen2.5-0.5B fine-tuned with LoRA on the same data.

| System (auto keyword scores) | Taught (8) | Reworded (10) | Never taught (12) | Should refuse (5) |
|---|---|---|---|---|
| Junior v1 | 8 | 5 | 1 | 1 |
| **Junior v2** (from memory, used on the website) | **8** | 8 | 2 | **5** |
| Junior v2 with retrieved passages | 6 | 7 | 2 | 3 |
| Qwen2.5-0.5B + LoRA, with passages | 7 | 9 | 3 | 3 |

- **No more forgetting:** loss on held-out news 3.06 (v1: 4.79; pretrained: 3.11).
- **More honest:** refuses all five out-of-scope questions ("I don't have current information...").
- **Retrieval:** a 110M model reads passages less reliably than it recalls facts, so the website answers from memory and shows matching facts from the hand-written knowledge base under each answer. News passages used in the experiments are not included here because they belong to their publishers. Qwen reads passages better but needs 6.3 tokens per Nepali word against Junior's 1.26.

All answers: [`results/v2/answers_v2.jsonl`](results/v2/answers_v2.jsonl); scores: [`results/v2/eval_v2.json`](results/v2/eval_v2.json).


## What is in this repository

| Folder | What it contains |
|---|---|
| `training/` | Everything that runs on Kaggle: data preparation and tokenizer (`prepare.py`), the model (`model.py`), pretraining and chat fine-tuning (`train.py`), the hand-written Nepal and health answers (`curated.py`), the one-command driver (`run_all.py`), chat in a terminal (`chat.py`), the romanized-Nepali converter (`translit.py`), the browser export (`export_onnx.py`), the paper's evaluation (`evaluate.py`) and the Kaggle notebook (`junior_kaggle.ipynb`). |
| `web/` | The chat website: tokenizer, converter and generation engine in JavaScript, a web worker running ONNX Runtime Web, and tests that check the JavaScript output against Python. |
| `paper/` | The paper (LaTeX source and PDF) and its figures. |
| `results/` | Training logs, evaluation numbers (`eval.json`) and every factual answer (`factual_qa.jsonl`). |

The weights are released separately (see *Weights* below) because they are too large for a normal git repository.

## How it was built

1. **Data** — 4.3 million deduplicated Nepali articles from 99 news websites ([Nepali Text Corpus](https://huggingface.co/datasets/mridul3301/nepali-text-corpus-64), MIT licence), 1.41 billion tokens.
2. **Tokenizer** — 32,000-token byte-level BPE trained on Nepali. Its pre-tokenizer keeps Devanagari vowel signs inside words, so most Nepali words are a single token.
3. **Model** — 12 layers, 768 wide, 12 heads, 1,024-token context; RoPE, RMSNorm, QK-norm, SwiGLU, tied embeddings. About 200 lines of PyTorch.
4. **Pretraining** — 3,051 steps × 491,520 tokens (1.5B tokens) in fp16 on 2 × T4 with DDP, split across two Kaggle sessions.
5. **Chat fine-tuning** — 156k question–answer pairs about Nepal built automatically from held-out news, plus hand-written answers on Nepal facts and 18 common diseases (each with a safety note).
6. **Browser** — exported to ONNX with a KV cache, quantized to int8, and run with ONNX Runtime Web in a web worker. You can type Nepali or romanized Nepali (`nepal ko rajdhani kaha ho?`).

## Train it yourself

1. Create a Kaggle notebook from `training/junior_kaggle.ipynb`, set **GPU T4 x2** and **Internet on**.
2. **Save Version → Save & Run All**. It downloads the data, trains the tokenizer and starts pretraining.
3. When the run stops, add the run's own output as an input (**Add Input → Your Work**) and run it again. It continues from the last checkpoint, then fine-tunes and writes `himalgpt/release/`.

Two runs of about 11 hours each are enough. (`himalgpt` is the project's working name inside the code.)

## Run it on your computer

```bash
pip install torch tokenizers
python training/chat.py --dir path/to/release
```

## Weights

- **Browser (ONNX, int8):** [`web/model/`](web/model/) — three parts of `junior_int8.onnx`; join them in order (the web page does this itself).
- **PyTorch checkpoint (fp16, 268 MB):** too large for git; it will be attached to a [GitHub release](https://github.com/subarna007/junior-nepali-llm/releases). Put it next to `tokenizer.json` and run `python training/chat.py --dir <folder>`.
- **Tokenizer:** [`web/tokenizer.json`](web/tokenizer.json) (Hugging Face `tokenizers` format).

The identity answers were trained under the project's working name, HimalGPT; the website shows the name Junior.

## Citation

```bibtex
@misc{dahal2026junior,
  title  = {Junior: Training a Nepali Language Model about Nepal from Scratch on Free GPUs and Running It in the Browser},
  author = {Dahal, Subarna},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/subarna007/junior-nepali-llm}
}
```

## Licence

Code: MIT. The training data comes from the Nepali Text Corpus (MIT); the news articles in it belong to their publishers.
