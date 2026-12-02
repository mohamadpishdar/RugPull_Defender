#!/usr/bin/env python3
"""
Train CodeBERT (W1) on the whole TM-RugPull v2 training set and score the
external legitimate projects (the false-alarm check).

Everything is identical to codebert_fullcontract_cv.py (preprocessing,
windows, model, optimizer, early stopping on a stratified 10% split of the
training contracts), except that there is no cross-validation: one model per
seed is trained on all training contracts and applied to the external files,
in their original and renamed versions.

The library-block statistics (blocks that appear identically in at least five
files) are computed on the training contracts only, so the external files do
not influence the preprocessing.

Environment:
  RPD_DATA_DIR        folder with dataset.xlsx, flatten_source_code_noheader.zip and
                      obfuscated_contracts_noheader.zip (files 1-1000 and the external files)
  RPD_KEEP            JSON list of the training file numbers (the 954 v2 projects)
  RPD_EXTERNAL_FROM   first external file number (default 1001)
  RPD_SEEDS           e.g. 42,1,2,3,4
  RPD_OUT_DIR         output folder (external_probs.csv, training_log.csv); finished seeds are skipped
  RPD_MODEL_REVISION  Hugging Face commit of microsoft/codebert-base
  RPD_DETERMINISTIC   1 (default) for deterministic algorithms; set CUBLAS_WORKSPACE_CONFIG=:4096:8
"""
import hashlib
import json
import os
import random
import re
import time
import zipfile
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

MIN_DUP, WIN, STRIDE = 5, 512, 256
MAX_WIN_TRAIN, MAX_WIN_INFER = 16, 96
BATCH_SIZE, EPOCHS, PATIENCE, LR = 8, 8, 3, 2e-5
DATA_DIR = os.environ["RPD_DATA_DIR"]
KEEP = sorted(json.load(open(os.environ["RPD_KEEP"])))
EXT_FROM = int(os.environ.get("RPD_EXTERNAL_FROM", "1001"))
SEEDS = [int(s) for s in os.environ.get("RPD_SEEDS", "42").split(",")]
OUT_DIR = os.environ["RPD_OUT_DIR"]
MODEL_NAME = "microsoft/codebert-base"
MODEL_REV = os.environ.get("RPD_MODEL_REVISION") or None
os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda", "No GPU found."
if os.environ.get("RPD_DETERMINISTIC", "1") == "1":
    torch.use_deterministic_algorithms(True, warn_only=True)


def read_zip(path):
    z = zipfile.ZipFile(path)
    return {int(re.search(r"(\d+)\.txt$", n).group(1)): z.read(n).decode("utf8", "ignore")
            for n in z.namelist() if re.search(r"(\d+)\.txt$", n)}


SRC = {"clean": read_zip(f"{DATA_DIR}/flatten_source_code_noheader.zip"),
       "obfuscated": read_zip(f"{DATA_DIR}/obfuscated_contracts_noheader.zip")}
meta = pd.read_excel(f"{DATA_DIR}/dataset.xlsx")
Y = {n: int(str(meta["class"].iloc[n - 1]).strip().lower() == "scam") for n in KEEP}
TRAIN = [n for n in KEEP if n in SRC["clean"]]
EXT = sorted(n for n in SRC["clean"] if n >= EXT_FROM)
print(f"training contracts: {len(TRAIN)} ({sum(Y[n] for n in TRAIN)} rug pulls) | external: {len(EXT)}", flush=True)


def mask_comments_strings(code):
    out = list(code); i, n = 0, len(code)
    while i < n:
        c = code[i]; nx = code[i + 1] if i + 1 < n else ""
        if c == "/" and nx == "/":
            j = code.find("\n", i); j = n if j < 0 else j
            for k in range(i, j): out[k] = " "
            i = j
        elif c == "/" and nx == "*":
            j = code.find("*/", i + 2); j = n if j < 0 else j + 2
            for k in range(i, j):
                if code[k] != "\n": out[k] = " "
            i = j
        elif c in "\"'":
            q = c; j = i + 1
            while j < n and code[j] != q:
                j += 2 if code[j] == "\\" else 1
            j = min(j + 1, n)
            for k in range(i + 1, j - 1): out[k] = " "
            i = j
        else:
            i += 1
    return "".join(out)


DECL = re.compile(r"\b(?:abstract\s+)?(contract|library|interface)\s+([A-Za-z_$][\w$]*)")


def blocks(code):
    m = mask_comments_strings(code); res = []; pos = 0; depth = 0
    for mt in DECL.finditer(m):
        if mt.start() < pos: continue
        depth += m.count("{", pos, mt.start()) - m.count("}", pos, mt.start()); pos = mt.start()
        if depth != 0: continue
        ob = m.find("{", mt.end())
        if ob < 0: break
        d = 0; k = ob
        while k < len(m):
            if m[k] == "{": d += 1
            elif m[k] == "}":
                d -= 1
                if d == 0: break
            k += 1
        res.append((mt.group(1), mt.start(), k + 1)); pos = k + 1; depth = 0
    return res


def normalize(txt):
    return re.sub(r"\s+", " ", mask_comments_strings(txt)).strip()


ALL = TRAIN + EXT
blk = {cond: {n: blocks(SRC[cond][n]) for n in ALL} for cond in SRC}
norm_count = Counter()
for n in TRAIN:                                   # library statistics from the training contracts only
    seen = set()
    for kind, s, e in blk["clean"][n]:
        h = hashlib.sha1(normalize(SRC["clean"][n][s:e]).encode()).hexdigest()
        if h not in seen: norm_count[h] += 1; seen.add(h)
PRE = {"clean": {}, "obfuscated": {}}
for n in ALL:
    bc = blk["clean"][n]; drop = set()
    last_contract = max([i for i, (k, s, e) in enumerate(bc) if k == "contract"], default=len(bc) - 1)
    for i, (kind, s, e) in enumerate(bc):
        if i == last_contract: continue
        if kind == "interface": drop.add(i); continue
        if norm_count[hashlib.sha1(normalize(SRC["clean"][n][s:e]).encode()).hexdigest()] >= MIN_DUP: drop.add(i)
    for cond in ("clean", "obfuscated"):
        code = SRC[cond][n]; b = blk[cond][n]
        if cond == "obfuscated" and len(b) != len(bc):
            PRE[cond][n] = code; continue
        keep, last = [], 0
        for i, (kind, s, e) in enumerate(b):
            keep.append(code[last:s])
            if i not in drop: keep.append(code[s:e])
            last = e
        keep.append(code[last:]); PRE[cond][n] = "".join(keep)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REV)
CLS, SEP, PAD = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id
BODY = WIN - 2


def windows(text):
    ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
    starts = list(range(0, max(1, len(ids) - BODY + STRIDE), STRIDE)) if len(ids) > BODY else [0]
    out = []
    for s in starts:
        w = [CLS] + ids[s:s + BODY] + [SEP]
        out.append(w + [PAD] * (WIN - len(w)))
    return out


WINS = {cond: {n: windows(PRE[cond][n]) for n in (ALL if cond == "clean" else EXT)} for cond in PRE}
print("tokenized", flush=True)


def spaced(lst, k):
    if len(lst) <= k: return lst
    idx = np.linspace(0, len(lst) - 1, k).round().astype(int); return [lst[i] for i in idx]


class WinDS(Dataset):
    def __init__(self, numbers, cond, train):
        self.rows = []
        for n in numbers:
            ws = spaced(WINS[cond][n], MAX_WIN_TRAIN if train else MAX_WIN_INFER)
            for w in ws: self.rows.append((n, w, 1.0 / len(ws)))
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        n, w, wt = self.rows[i]; ids = torch.tensor(w)
        return dict(number=n, input_ids=ids, attention_mask=(ids != PAD).long(), weight=torch.tensor(wt, dtype=torch.float))


class CodeBERTClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL_NAME, revision=MODEL_REV)
        self.dropout = nn.Dropout(0.1); self.classifier = nn.Linear(self.encoder.config.hidden_size, 2)
    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).float(); pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.classifier(self.dropout(pooled))


@torch.no_grad()
def predict(model, numbers, cond):
    model.eval(); per = {}
    for b in DataLoader(WinDS(numbers, cond, train=False), batch_size=BATCH_SIZE * 2, shuffle=False):
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(b["input_ids"].to(device), b["attention_mask"].to(device))
        for n, pp in zip(b["number"].tolist(), torch.softmax(lg.float(), 1)[:, 1].cpu().numpy()):
            per.setdefault(n, []).append(float(pp))
    return {n: dict(p_max=max(ps), p_mean=float(np.mean(ps)), p_top3=float(np.mean(sorted(ps)[-3:])), n_windows=len(ps))
            for n, ps in per.items()}


pred_path, log_path = f"{OUT_DIR}/external_probs.csv", f"{OUT_DIR}/training_log.csv"
done = set(pd.read_csv(pred_path).seed) if os.path.exists(pred_path) else set()
if done: print("already finished seeds:", sorted(done), flush=True)
Yarr = np.array([Y[n] for n in TRAIN])
for seed in SEEDS:
    if seed in done: continue
    t0 = time.time()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    tr, va = train_test_split(np.array(TRAIN), test_size=0.10, stratify=Yarr, random_state=seed)
    model = CodeBERTClassifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.cuda.amp.GradScaler(); ce = nn.CrossEntropyLoss(reduction="none")
    dl = DataLoader(WinDS(tr, "clean", train=True), batch_size=BATCH_SIZE, shuffle=True)
    best, best_state, wait, logs = 1e9, None, PATIENCE, []
    for ep in range(1, EPOCHS + 1):
        model.train(); tot = 0.0
        for b in dl:
            y = torch.tensor([Y[n] for n in b["number"].tolist()], device=device)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(b["input_ids"].to(device), b["attention_mask"].to(device))
            w = b["weight"].to(device); loss = (ce(lg.float(), y) * w).sum() / w.sum()
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tot += loss.item()
        pv = predict(model, va, "clean"); yv = np.array([Y[n] for n in va])
        pm = np.clip(np.array([pv[n]["p_mean"] for n in va]), 1e-6, 1 - 1e-6)
        vloss = float(-(yv * np.log(pm) + (1 - yv) * np.log(1 - pm)).mean())
        logs.append(dict(seed=seed, epoch=ep, train_loss=tot / len(dl), val_logloss_mean=vloss))
        print(f"seed {seed} epoch {ep}: train {tot/len(dl):.4f} | val logloss {vloss:.4f}", flush=True)
        if vloss < best:
            best, wait = vloss, PATIENCE; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait -= 1
            if wait == 0: print("early stopping", flush=True); break
    model.load_state_dict(best_state)
    rows = []
    for cond in ("clean", "obfuscated"):
        P = predict(model, EXT, cond)
        rows += [dict(seed=seed, number=n, condition=cond, **P[n]) for n in EXT]
    R = pd.DataFrame(rows)
    R.to_csv(pred_path, mode="a", header=not os.path.exists(pred_path), index=False)
    pd.DataFrame(logs).to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)
    c = R[R.condition == "clean"]
    print(f"seed {seed} finished in {(time.time()-t0)/60:.1f} min | external flagged at 0.5: "
          f"{(c.p_mean >= 0.5).mean():.3f} (clean), {(R[R.condition=='obfuscated'].p_mean >= 0.5).mean():.3f} (renamed)", flush=True)
    del model, opt; torch.cuda.empty_cache()
print("done", flush=True)
