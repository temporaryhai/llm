#!/usr/bin/env python3
"""
train_tinyllm_full.py

End-to-end tiny conversational LLM trainer:
- loads multiple dialogue datasets (if available)
- trains SentencePiece tokenizer
- trains a small GPT-style model from scratch
- saves checkpoints & tokenizer
- provides interactive chat mode

Run:
    python train_tinyllm_full.py --epochs 5 --batch_size 32 --device cuda
"""

import os
import math
import random
import argparse
import sys
from tqdm import trange, tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets import load_dataset

# SentencePiece (pip install sentencepiece)
import sentencepiece as spm

# -------------------------
# CLI arguments
# -------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--block_size", type=int, default=128)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--n_layer", type=int, default=4)
parser.add_argument("--n_head", type=int, default=4)
parser.add_argument("--n_embd", type=int, default=256)
parser.add_argument("--vocab_size", type=int, default=8000)
parser.add_argument("--save_dir", type=str, default="checkpoints")
parser.add_argument("--sample_len", type=int, default=80)
parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--resume", type=str, default=None, help="path to checkpoint to resume from")
args, unknown = parser.parse_known_args()

os.makedirs(args.save_dir, exist_ok=True)
torch.manual_seed(42)
random.seed(42)

# -------------------------
# Safe dataset loading
# -------------------------
print("📚 Loading datasets (attempting daily_dialog, empathetic_dialogues, blended_skill_talk)...")
dialogs = []

def add_dialogue(user, bot):
    if user and bot:
        dialogs.append(f"User: {user.strip()}\nBot: {bot.strip()}")

# daily_dialog
try:
    ds = load_dataset("daily_dialog", split="train")
    for ex in ds:
        dialog = ex.get("dialog") or ex.get("dialogue")
        if isinstance(dialog, list) and len(dialog) >= 2:
            for i in range(len(dialog)-1):
                add_dialogue(dialog[i], dialog[i+1])
    print(f"✅ daily_dialog loaded, dialogs so far: {len(dialogs)}")
except Exception as e:
    print(f"⚠️ daily_dialog not available: {e}")

# empathetic_dialogues
try:
    ds = load_dataset("empathetic_dialogues", split="train")
    for ex in ds:
        context = ex.get("context") or ex.get("contexts") or ""
        utterance = ex.get("utterance") or ""
        # swap if empty
        if context and utterance:
            add_dialogue(context, utterance)
        elif utterance:
            add_dialogue("", utterance)
    print(f"✅ empathetic_dialogues loaded, dialogs so far: {len(dialogs)}")
except Exception as e:
    print(f"⚠️ empathetic_dialogues not available: {e}")

# blended_skill_talk
try:
    ds = load_dataset("blended_skill_talk", split="train")
    for ex in ds:
        dialogue = ex.get("dialogue") or ex.get("utterances") or []
        # many entries use a list of dicts {"text": "..."}
        if isinstance(dialogue, list) and len(dialogue) >= 2:
            for i in range(len(dialogue)-1):
                left = dialogue[i]
                right = dialogue[i+1]
                if isinstance(left, dict) and isinstance(right, dict):
                    add_dialogue(left.get("text",""), right.get("text",""))
                else:
                    add_dialogue(str(left), str(right))
    print(f"✅ blended_skill_talk loaded, dialogs so far: {len(dialogs)}")
except Exception as e:
    print(f"⚠️ blended_skill_talk not available: {e}")

# Finalize texts and fallback if empty
texts = [t.replace("\n", " ").strip() for t in dialogs if t.strip()]
print(f"🔎 Total combined dialogues found: {len(texts)}")

if len(texts) == 0:
    print("⚠️ No datasets loaded — falling back to a small builtin dataset for testing.")
    texts = [
        "User: Hello! How are you? Bot: I'm good, thanks! How can I help you today?",
        "User: What is the capital of France? Bot: The capital of France is Paris.",
        "User: Tell me a short joke. Bot: Why did the scarecrow win an award? Because he was outstanding in his field.",
        "User: How do I boil an egg? Bot: Put the egg in boiling water for 6-10 minutes, depending on yolk firmness.",
    ]

# -------------------------
# Train SentencePiece tokenizer
# -------------------------
SP_MODEL_PREFIX = "spm_chat"
SP_MODEL_FILE = SP_MODEL_PREFIX + ".model"
TRAIN_TEXT_FILE = "train_texts_for_spm.txt"

print("🔤 Preparing tokenizer training data...")
with open(TRAIN_TEXT_FILE, "w", encoding="utf-8") as f:
    for t in texts:
        f.write(t + "\n")

vocab_target = max(200, min(args.vocab_size, max(200, len(" ".join(texts).split()) // 2)))
print(f"🧠 Training SentencePiece BPE tokenizer (vocab={vocab_target}) ...")

spm.SentencePieceTrainer.train(
    input=TRAIN_TEXT_FILE,
    model_prefix=SP_MODEL_PREFIX,
    vocab_size=vocab_target,
    model_type="bpe",
    character_coverage=1.0,
    bos_id=1, eos_id=2, unk_id=0, pad_id=3
)

sp = spm.SentencePieceProcessor(model_file=SP_MODEL_FILE)
vocab_size = sp.get_piece_size()
print("✅ Tokenizer ready. Vocab size:", vocab_size)

# -------------------------
# Prepare prompt→response pairs
# -------------------------
pairs = []
for t in texts:
    # split at "Bot:" (supports both "Bot:" and " Bot:")
    if "Bot:" in t:
        left, right = t.split("Bot:", 1)
        prompt = (left + "Bot:").strip()
        response = right.strip()
        if len(response) > 0 and len(prompt) > 0:
            pairs.append((prompt, response))
# fallback: treat entire line as a single example if no Bot marker
if not pairs:
    for t in texts:
        pairs.append(("User: " + t, ""))

print(f"🗂 Prepared {len(pairs)} prompt→response pairs.")

# Tokenize pairs into ids (prompt ids, response ids, concat seq)
examples = []
for p, r in pairs:
    p_ids = sp.encode(p)
    r_ids = sp.encode(r) if r else []
    seq = p_ids + r_ids
    if len(seq) > 0:
        examples.append((p_ids, r_ids, seq))
print("🔢 Examples tokenized:", len(examples))

if len(examples) == 0:
    raise SystemExit("No tokenized examples available. Aborting.")

# -------------------------
# Data loader: masked prompt->response batching
# -------------------------
PAD_ID = 3      # as set when training spm above
IGNORE_INDEX = -100

def get_prompt_response_batch(batch_size, block_size):
    # returns input_ids (B,T) and targets (B,T) with prompt positions set to IGNORE_INDEX
    input_ids = torch.full((batch_size, block_size), PAD_ID, dtype=torch.long)
    targets = torch.full((batch_size, block_size), IGNORE_INDEX, dtype=torch.long)
    for i in range(batch_size):
        p_ids, r_ids, seq = random.choice(examples)
        # ensure seq length fits
        if len(seq) > block_size:
            # attempt to preserve response by keeping the tail
            seq = seq[-block_size:]
            # if prompt got trimmed, we treat prompt_len accordingly:
            prompt_len = min(len(p_ids), len(seq))
        else:
            prompt_len = len(p_ids)
        L = len(seq)
        input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
        target_seq = seq[1:] + [PAD_ID]
        targets[i, :L] = torch.tensor(target_seq, dtype=torch.long)
        # mask prompt positions
        targets[i, :prompt_len] = IGNORE_INDEX
    return input_ids.to(args.device), targets.to(args.device)

# -------------------------
# Tiny GPT model (causal) from scratch
# -------------------------
class SelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)).unsqueeze(0).unsqueeze(0))

    def forward(self, x):
        B, T, C = x.size()
        k = self.key(x).view(B, T, self.n_head, C//self.n_head).transpose(1,2)
        q = self.query(x).view(B, T, self.n_head, C//self.n_head).transpose(1,2)
        v = self.value(x).view(B, T, self.n_head, C//self.n_head).transpose(1,2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
        mask = self.mask[:, :, :T, :T].to(att.device)
        att = att.masked_fill(mask == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        out = att @ v
        out = out.transpose(1,2).contiguous().view(B, T, C)
        return self.proj(out)

class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = SelfAttention(n_embd, n_head, block_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4*n_embd),
            nn.GELU(),
            nn.Linear(4*n_embd, n_embd)
        )
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class TinyGPT(nn.Module):
    def __init__(self, vocab_size, n_embd, n_layer, n_head, block_size):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Parameter(torch.zeros(1, block_size, n_embd))
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.block_size = block_size

    def forward(self, idx):
        B, T = idx.shape
        tok = self.tok_emb(idx)
        pos = self.pos_emb[:, :T, :].to(idx.device)
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits

# -------------------------
# Instantiate model & optimizer (or resume)
# -------------------------
model = TinyGPT(vocab_size=vocab_size, n_embd=args.n_embd, n_layer=args.n_layer, n_head=args.n_head, block_size=args.block_size).to(args.device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

if args.resume:
    print("🔁 Resuming from checkpoint:", args.resume)
    ck = torch.load(args.resume, map_location=args.device)
    if "model_state" in ck:
        model.load_state_dict(ck["model_state"])
    else:
        model.load_state_dict(ck)
    print("✅ Checkpoint loaded.")

# -------------------------
# Training loop (masked loss)
# -------------------------
print(f"🚀 Training on device={args.device}, epochs={args.epochs}, batch_size={args.batch_size}")
steps_per_epoch = max(1, min(2000, len(examples) // max(1, args.batch_size)))
for ep in range(args.epochs):
    model.train()
    pbar = trange(steps_per_epoch, desc=f"Epoch {ep+1}/{args.epochs}")
    running_loss = 0.0
    for _ in pbar:
        xb, yb = get_prompt_response_batch(args.batch_size, args.block_size)
        logits = model(xb)  # (B, T, V)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1), ignore_index=IGNORE_INDEX)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running_loss = 0.9 * running_loss + 0.1 * loss.item() if running_loss else loss.item()
        pbar.set_postfix(loss=f"{running_loss:.4f}")
    ckpt_path = os.path.join(args.save_dir, f"tinyllm_ep{ep+1}.pt")
    torch.save({
        "model_state": model.state_dict(),
        "vocab_size": vocab_size,
        "args": vars(args)
    }, ckpt_path)
    print("💾 Saved checkpoint:", ckpt_path)

# -------------------------
# Sampling / inference
# -------------------------
@torch.no_grad()
def sample_generate(prompt, max_new_tokens=80, temperature=0.8, top_k=50):
    model.eval()
    ids = sp.encode(prompt)
    if len(ids) == 0:
        ids = [PAD_ID]
    x = torch.tensor(ids, dtype=torch.long, device=args.device).unsqueeze(0)  # (1, L)
    for _ in range(max_new_tokens):
        x_cond = x[:, -args.block_size:]
        logits = model(x_cond)[:, -1, :] / max(1e-8, temperature)
        if top_k and top_k < logits.size(-1):
            vals, idx = torch.topk(logits, k=top_k)
            probs = F.softmax(vals, dim=-1)
            choice = torch.multinomial(probs[0], num_samples=1)[0]
            next_id = idx[0, choice]
        else:
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs[0], num_samples=1)[0]
        next_id = next_id.view(1,1)
        x = torch.cat([x, next_id], dim=1)
    gen_ids = x[0].tolist()[len(ids):]
    return sp.decode(gen_ids)

# -------------------------
# Chat loop
# -------------------------
print("\n💬 Chat mode — type /exit or /quit to stop")
try:
    while True:
        u = input("You: ").strip()
        if u.lower() in ("/exit", "/quit", "exit", "quit"):
            break
        prompt = f"User: {u}\nBot:"
        try:
            out = sample_generate(prompt, max_new_tokens=args.sample_len, temperature=0.9, top_k=60)
            # basic cleanup
            out_clean = "".join(ch for ch in out if ord(ch) >= 32 or ch == "\n")
            print("Bot:", out_clean.strip())
        except Exception as e:
            print("Generation error:", e)
            print("Bot: Sorry, I encountered an error while generating.")
except KeyboardInterrupt:
    print("\nExiting chat.")


'''second code'''

import kagglehub

# Download latest version
path = kagglehub.dataset_download("thedevastator/dailydialog-unlock-the-conversation-potential-in")

print("Path to dataset files:", path)
import os

for file in os.listdir(path):
    print(file)

import pandas as pd

data_path = "/kaggle/input/dailydialog-unlock-the-conversation-potential-in/train.csv"

df = pd.read_csv(data_path)
print(df.head())

import os

for root, dirs, files in os.walk("/root", topdown=True):
    for name in files:
        if name.endswith(".csv"):
            print(os.path.join(root, name))

!pip install -q kagglehub

import kagglehub

# Download DailyDialog dataset from Kaggle
path = kagglehub.dataset_download("thedevastator/dailydialog-unlock-the-conversation-potential-in")
print("✅ Dataset downloaded to:", path)

import os
print("📂 Files:", os.listdir(path))

!pip install -q transformers datasets torch accelerate

import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments

# ✅ Path to the dataset
DATA_DIR = "/root/.cache/kagglehub/datasets/thedevastator/dailydialog-unlock-the-conversation-potential-in/versions/2"

# --- Step 1: Load and combine datasets ---
def dialog_csv_to_pairs(csv_path):
    df = pd.read_csv(csv_path)
    # The dataset has 'dialogue' column (list of utterances as string)
    if 'dialog' in df.columns:
        df['dialog'] = df['dialog'].astype(str)
    return df

train_df = dialog_csv_to_pairs(f"{DATA_DIR}/train.csv")
valid_df = dialog_csv_to_pairs(f"{DATA_DIR}/validation.csv")

print(f"✅ Train rows: {len(train_df)} | Valid rows: {len(valid_df)}")

# --- Step 2: Convert to training-ready text format ---
def format_conversation(dialogue_text):
    turns = dialogue_text.split('__eou__')
    turns = [t.strip() for t in turns if t.strip()]
    formatted = ""
    for i, turn in enumerate(turns):
        speaker = "A" if i % 2 == 0 else "B"
        formatted += f"{speaker}: {turn}\n"
    return formatted.strip()

train_texts = [format_conversation(x) for x in train_df['dialog'].values[:2000]]  # use subset for speed
valid_texts = [format_conversation(x) for x in valid_df['dialog'].values[:500]]

train_dataset = Dataset.from_dict({"text": train_texts})
valid_dataset = Dataset.from_dict({"text": valid_texts})

# --- Step 3: Tokenizer & model ---
# Using a smaller model that is more likely to fit in Colab's free tier GPU memory
model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

def tokenize(batch):
    tokenized_inputs = tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128) # Reduced max_length
    tokenized_inputs["labels"] = tokenized_inputs["input_ids"].copy() # Add labels for training
    return tokenized_inputs

train_dataset = train_dataset.map(tokenize, batched=True)
valid_dataset = valid_dataset.map(tokenize, batched=True)

# --- Step 4: Load model ---
model = AutoModelForCausalLM.from_pretrained(model_name)

# --- Step 5: Training setup ---
training_args = TrainingArguments(
    output_dir="./tiny-dialmodel",
    eval_strategy="epoch",
    logging_dir="./logs",
    learning_rate=2e-5,
    per_device_train_batch_size=1, # Reduced batch size
    per_device_eval_batch_size=1,  # Reduced batch size
    gradient_accumulation_steps=2, # Added gradient accumulation
    num_train_epochs=1,   # can increase later
    save_total_limit=1,
    fp16=True,
    push_to_hub=False
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset,
)

# --- Step 6: Train ---
trainer.train()

# --- Step 7: Test generation ---
prompt = "A: Hello! How was your day?\nB:"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_length=100, do_sample=True, top_p=0.9, temperature=0.8)
print("\n🗣️ Model reply:\n", tokenizer.decode(outputs[0], skip_special_tokens=True))


while (True):
  # --- Step 8: Test generation ---
  prompt = input('A: ') # You can change this prompt
  inputs = tokenizer(prompt, return_tensors="pt").to(model.device) # Move inputs to the same device as the model

  # Generate text
  outputs = model.generate(
      **inputs,
      max_length=100,  # Adjust as needed
      num_return_sequences=1,
      no_repeat_ngram_size=2,
      # Removed do_sample, top_k, top_p, temperature to avoid TypeError
  )

  print("\n🗣️ Model reply:\n", tokenizer.decode(outputs[0], skip_special_tokens=True))
