# LLMs from Scratch

Learning how large language models work by building one, layer by layer, in plain PyTorch, without the Hugging Face `transformers` library.

The path follows **Build a Large Language Model (From Scratch)** by Sebastian Raschka. Notebooks 01–04 implement the book's ideas one at a time on a tiny dataset. Notebook 05 combines them into a working system: ask a question, and it answers from four ML textbooks and cites the page.

## Project layout

```
llm-from-scratch/
├── notebooks/          # the learning path: run in numeric order
├── data/
│   ├── the-verdict.txt # 20 KB short story used by notebooks 01–04 (tracked)
│   └── books/          # source PDFs for notebook 05 (git-ignored, bring your own)
├── checkpoints/        # downloaded and trained model weights (git-ignored, regenerated)
└── requirements.txt
```

**Where things go:** reusable inputs go in `data/`. Anything a notebook *produces* (weights, mined datasets) goes in `checkpoints/`, so deleting that folder always means "start fresh" and never loses source material. Notebooks use paths relative to `notebooks/` (for example `../data/...`), which is the working directory Jupyter and VS Code use by default.

## The learning path

| # | Notebook | Book chapters | What it builds |
|---|---|---|---|
| 01 | `01_build_llm_from_scratch` | 2–3 | My hands-on practice of the book's code: regex and BPE tokenization, input–target pairs, `DataLoader`, embeddings, self-attention → causal → multi-head |
| 02 | `02_attention_mechanisms` | 2–3 | The same ground, slower and with more visuals: why divide by √d, dropout masks, multi-head attention with weight splits |
| 03 | `03_gpt_architecture` | 4 | LayerNorm, GELU, feed-forward, shortcut connections, transformer block, the full GPT model, text generation |
| 04 | `04_loss_and_evaluation` | 5 | Cross-entropy, perplexity, training and validation loss |
| 05 | `05_book_qa_system` | 5–7 + RAG | **Capstone:** a full question-answering system over your books (below) |

Notebooks 02–04 are cumulative: each starts with a copy of the previous one and adds a new part, so any of them runs top to bottom on its own. 01 is a separate, compact practice run through the book's chapter 2–3 code. 02 covers the same ground in more depth.

## The capstone: `05_book_qa_system`

```
PDFs → clean + chunk → GPT (written by hand) ← GPT-2 weights
     → Stage 1: continued pretraining on the books
     → BM25 retrieval + rerank
     → Stage 2: mine an Alpaca-style Q&A dataset from the books
     → Stage 3: instruction fine-tuning (loss on response tokens only)
     → ask("What is LoRA?")  → answer + book / page / section
```

**Why it starts from GPT-2 weights instead of random ones.** The books contain about 0.3M tokens of prose. A 124M-parameter model needs billions of tokens to learn English, so training from random weights only produces fluent-looking gibberish. (An earlier version did exactly that; its weights are kept in `checkpoints/legacy/` for comparison.) The *architecture* is ours. The *weights* start from OpenAI's GPT-2 and are then adapted. This is the same transfer-learning recipe that every production LLM uses.

Measured results on 60 held-out questions (answer token-F1, same retrieval for all):

| Model | F1 |
|---|---|
| GPT-2, no training | 0.14 |
| + Stage 1 (domain pretraining) | 0.15 |
| + Stage 3 (instruction fine-tuning) | **0.29** |

It handles "What is X?" questions well. "Why" and "how" questions are weaker, because a 124M model mostly extracts relevant sentences rather than reasoning. The notebook explains each failure mode and the next steps (LoRA on a larger model, hybrid search, LLM-generated training data).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Install PyTorch from [pytorch.org](https://pytorch.org) if you need a specific CUDA build. On Apple Silicon the default `pip install torch` uses the GPU (MPS) automatically.

Notebooks 01–04 need nothing else. **Notebook 05 needs the PDFs**, which are not in this repo because they're copyrighted. Put them in `data/books/`:

```
data/books/Hands-On Large Language Models.pdf
data/books/Introducing-MLOps.pdf
data/books/Applied-Machine-Learning-and-AI-for-Engineers.pdf
data/books/Build-a-large-language-models.pdf
```

To build the same system over different material, change `PDF_PATHS` in the notebook's first code cell.

## Running notebook 05

- **First run:** downloads the GPT-2 weights (548 MB, once) into `checkpoints/gpt2/` and trains both stages. Training takes about 10 minutes on an M4 Pro; the full notebook, including evaluation, takes about 25.
- **Later runs** load the trained models from `checkpoints/` and skip training. Set `RETRAIN_PRETRAIN` / `RETRAIN_SFT = True` to train again.
- Tested on a 24 GB Mac. If your machine is already swapping, close other apps first: fine-tuning slowed from 0.7 s to 15 s per step once it started paging to disk.
