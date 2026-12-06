"""
p2_pipeline.py  --  Paper 2 experiments
=======================================
"A Two-Stage BERT Framework for Detecting and Categorising Web Application
 Attacks"  (Tiwari, Temurkar, Singh)

One script runs everything and writes every number, table and figure the
paper uses into OUT_DIR, then zips it (p2_results.zip).

Experiments
  E1  Main benchmark: 6-class test set, all models
        classical : TF-IDF(char 1-4) + LinearSVM / LogReg / MultinomialNB / RandomForest
        neural    : char-CNN, char-BiLSTM
        frozen    : BERT [CLS] features + logistic regression (no fine-tuning)
        fine-tuned: DistilBERT single-stage, BERT single-stage,
                    Two-stage BERT (proposed: detect -> categorise)
  E2  Robustness: six obfuscation transforms applied to test attacks
  E3  Leave-one-source-out (LOSO): train without HttpParamsDataset,
      test on HttpParamsDataset (different generators: sqlmap, XSSya, Vega)
  E4  Ablations: single vs two-stage, oracle routing for stage 2,
      inference-time canonicalisation, frozen vs fine-tuned encoder
  E5  Efficiency: parameters, latency (batch 1), throughput (batch 64)

Usage on Colab (T4 runtime):
    !python p2_pipeline.py
Environment overrides (optional):
    SEEDS="42,13,7"  EPOCHS=3  MAX_LEN=128  BATCH=32  RUN_LOSO=1  RUN_ROBUST=1
    DATA_DIR=/content  OUT_DIR=/content/drive/MyDrive/p2_outputs
The run is resumable: finished models are skipped on restart.
"""
import os, sys, re, json, time, math, random, html, copy, shutil, zipfile, warnings
from urllib.parse import quote, unquote
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ───────────────────────── configuration ─────────────────────────
def env(k, d):
    v = os.environ.get(k)
    return type(d)(v) if v is not None and not isinstance(d, (list, tuple)) else (v if v is not None else d)

HERE      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = env("DATA_DIR", "/content" if os.path.isdir("/content") else HERE)
OUT_DIR   = env("OUT_DIR", os.path.join(DATA_DIR, "p2_outputs"))
REPO_DIR  = env("REPO_DIR", os.path.join(DATA_DIR, "p2_repos"))
KAGGLE    = env("KAGGLE_CSV", os.path.join(DATA_DIR, "Modified_SQL_Dataset.csv"))
SQLI_CSV  = env("SQLI_CSV", os.path.join(DATA_DIR, "sqli.csv"))
SEEDS     = [int(s) for s in str(env("SEEDS", "42,13,7")).split(",") if s.strip()]
EPOCHS    = env("EPOCHS", 3)
MAX_LEN   = env("MAX_LEN", 128)
BATCH     = env("BATCH", 32)
LR        = env("LR", 2e-5)
CAP       = env("CAP_PER_CLASS", 15000)
BERT      = env("BERT_NAME", "bert-base-uncased")
DISTIL    = env("DISTIL_NAME", "distilbert-base-uncased")
RUN_LOSO  = env("RUN_LOSO", 1)
RUN_ROB   = env("RUN_ROBUST", 1)
QUICK     = env("QUICK", 0)          # smoke-test mode: tiny subsample
CHAR_EPOCHS = env("CHAR_EPOCHS", 8)
RUN_TF    = env("RUN_TF", 1)         # 0 = skip all transformer models (CPU-only run)
RUN_CHAR  = env("RUN_CHAR", 1)       # 0 = skip char-CNN / char-BiLSTM
RUN_LOSO_BERT = env("RUN_LOSO_BERT", 1)  # 0 = skip single-stage BERT in the LOSO test

sys.path.insert(0, HERE)
from build_dataset import build, CLASSES, normalise

for sub in ["results", "tables", "figures", "logs", "data"]:
    os.makedirs(os.path.join(OUT_DIR, sub), exist_ok=True)

LOG = open(os.path.join(OUT_DIR, "logs", "run.log"), "a", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
                             roc_auc_score, matthews_corrcoef, cohen_kappa_score, roc_curve,
                             precision_recall_curve, average_precision_score, f1_score)

def _pick_device():
    forced = os.environ.get("FORCE_DEVICE")
    if forced: return forced
    if torch.cuda.is_available(): return "cuda"                     # NVIDIA GPU (Colab T4)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"                                                  # Apple Silicon GPU
    return "cpu"
DEVICE = _pick_device()
AMP = DEVICE == "cuda"     # FP16 autocast only on CUDA; MPS and CPU run in FP32
def sync():
    if DEVICE == "cuda": torch.cuda.synchronize()
    elif DEVICE == "mps": torch.mps.synchronize()
def free_mem():
    import gc; gc.collect()
    if DEVICE == "cuda": torch.cuda.empty_cache()
    elif DEVICE == "mps": torch.mps.empty_cache()
NC = len(CLASSES)
ATTACKS = CLASSES[1:]

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def rpath(name): return os.path.join(OUT_DIR, "results", name + ".json")
def done(name):  return os.path.exists(rpath(name))
def save_json(obj, path):
    with open(path, "w") as f: json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
def load_json(path):
    with open(path) as f: return json.load(f)

log("=" * 70)
log(f"Paper-2 pipeline  {time.strftime('%Y-%m-%d %H:%M')}  device={DEVICE}  amp={AMP}")
if DEVICE == "cuda": log("GPU:", torch.cuda.get_device_name(0))
if DEVICE == "mps": log("GPU: Apple Silicon (MPS)")
log(f"SEEDS={SEEDS} EPOCHS={EPOCHS} MAX_LEN={MAX_LEN} BATCH={BATCH} LR={LR} QUICK={QUICK}")

# ───────────────────────── 1. data ─────────────────────────
split_csv = os.path.join(OUT_DIR, "data", "dataset_splits.csv")
if os.path.exists(split_csv):
    df = pd.read_csv(split_csv, keep_default_na=False)
    stats = load_json(os.path.join(OUT_DIR, "results", "dataset_stats.json"))
    log("Loaded existing split:", len(df), "rows")
else:
    log("[1] Building dataset ...")
    df, stats = build(REPO_DIR, KAGGLE, SQLI_CSV, cap_per_class=CAP, seed=42)
    if QUICK:
        df = pd.concat([g.sample(min(len(g), 150), random_state=0) for _, g in df.groupby("label")]).reset_index(drop=True)
    # group-aware stratified split: 20% test, then 1/8 of the rest (10% overall) validation
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, te_idx = next(sgk.split(df, df.label, df.group))
    df["split"] = "train"; df.loc[te_idx, "split"] = "test"
    rest = df[df.split == "train"]
    sgk2 = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=42)
    _, va_rel = next(sgk2.split(rest, rest.label, rest.group))
    df.loc[rest.index[va_rel], "split"] = "val"
    overlap = len(set(df[df.split == "train"].group) & set(df[df.split == "test"].group))
    stats["group_overlap_train_test"] = overlap
    stats["split_counts"] = df.groupby(["split", "label_name"]).size().unstack(fill_value=0).to_dict()
    df.to_csv(split_csv, index=False)
    save_json(stats, os.path.join(OUT_DIR, "results", "dataset_stats.json"))
log(df.groupby(["label_name", "split"]).size().unstack(fill_value=0).reindex(CLASSES).to_string())

if QUICK:   # smoke test on an existing split: keep a few samples per split and class
    df = pd.concat([g.sample(min(len(g), 60), random_state=0) for _, g in df.groupby(["split", "label"])]).reset_index(drop=True)
    log("QUICK mode: subsampled to", len(df), "rows")

TR = df[df.split == "train"].reset_index(drop=True)
VA = df[df.split == "val"].reset_index(drop=True)
TE = df[df.split == "test"].reset_index(drop=True)
y_tr, y_va, y_te = TR.label.values, VA.label.values, TE.label.values

# Near-duplicate audit (TF-IDF char 3-5, cosine >= 0.90): how close is each test
# payload to its nearest training payload after the group-aware split?
def nearest_sim(query_texts, ref_texts, chunk=512):
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
    vec.fit(list(ref_texts) + list(query_texts))
    R = vec.transform(ref_texts); Q = vec.transform(query_texts)
    out = np.zeros(Q.shape[0])
    for i in range(0, Q.shape[0], chunk):
        out[i:i + chunk] = (Q[i:i + chunk] @ R.T).max(axis=1).toarray().ravel()
    return out

if "near_dup" not in stats:
    log("[1b] Near-duplicate audit ...")
    rng = np.random.RandomState(0)
    samp = TE.sample(min(3000, len(TE)), random_state=rng)
    sims = nearest_sim(samp.text.values, TR.text.values)
    stats["near_dup"] = {"n_sampled": int(len(samp)),
                         "frac_ge_0.90": float((sims >= 0.90).mean()),
                         "frac_ge_0.95": float((sims >= 0.95).mean()),
                         "median_nearest_sim": float(np.median(sims)),
                         "per_class_frac_ge_0.90": samp.assign(s=sims >= 0.90).groupby("label_name").s.mean().to_dict()}
    np.save(os.path.join(OUT_DIR, "results", "near_dup_sims.npy"), sims)
    save_json(stats, os.path.join(OUT_DIR, "results", "dataset_stats.json"))
log("near-duplicate audit:", stats["near_dup"])

# class weights (inverse frequency, normalised to mean 1)
def class_weights(y, n):
    c = np.bincount(y, minlength=n).astype(float); w = c.sum() / (n * np.maximum(c, 1))
    return torch.tensor(w, dtype=torch.float)

# ───────────────────────── 2. metrics ─────────────────────────
def evaluate(y, pred, prob=None, labels=None):
    labels = list(range(NC)) if labels is None else labels
    names = [CLASSES[i] for i in labels]
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y, pred, labels=labels, average="macro", zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(y, pred, labels=labels, average="weighted", zero_division=0)
    yb, pb = (np.asarray(y) > 0).astype(int), (np.asarray(pred) > 0).astype(int)
    ben = yb == 0
    out = {
        "accuracy": accuracy_score(y, pred), "macro_precision": mp, "macro_recall": mr, "macro_f1": mf,
        "weighted_precision": wp, "weighted_recall": wr, "weighted_f1": wf,
        "mcc": matthews_corrcoef(y, pred), "kappa": cohen_kappa_score(y, pred),
        "per_class": {n: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i])} for i, n in enumerate(names)},
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        # binary (attack vs benign) view
        "benign_fpr": float(pb[ben].mean()) if ben.any() else None,
        "attack_detection_rate": float(pb[~ben].mean()) if (~ben).any() else None,
        "attack_fnr": float(1 - pb[~ben].mean()) if (~ben).any() else None,
        "binary_f1": f1_score(yb, pb, zero_division=0),
    }
    det = (~ben) & (pb == 1)
    out["type_accuracy_on_detected"] = float((np.asarray(pred)[det] == np.asarray(y)[det]).mean()) if det.any() else None
    if prob is not None:
        prob = np.asarray(prob)
        try:
            present = [i for i in labels if (np.asarray(y) == i).any()]
            if len(present) == NC:
                out["macro_auc_ovr"] = roc_auc_score(y, prob, multi_class="ovr", average="macro")
            pa = 1 - prob[:, 0]
            if len(np.unique(yb)) == 2:
                out["binary_auc"] = roc_auc_score(yb, pa)
                out["binary_ap"] = average_precision_score(yb, pa)
        except Exception as e:
            log("  AUC failed:", e)
    return out

def softmax_np(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def short(m):
    return (f"acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
            f"FPR={m['benign_fpr']:.4f} DR={m['attack_detection_rate']:.4f}")

# ───────────────────────── 3. obfuscation transforms ─────────────────────────
def t_url(s, rng):      return quote(s, safe="")
def t_dblurl(s, rng):   return quote(quote(s, safe=""), safe="")
def t_case(s, rng):     return "".join(c.upper() if c.isalpha() and rng.rand() < .5 else c.lower() for c in s)
def t_html(s, rng):     return "".join(f"&#x{ord(c):x};" if c in "<>\"'()=/;:" else c for c in s)
def t_ws(s, rng):       return re.sub(" ", lambda m: rng.choice(["%09", "%0a", "%0d", "+", "%20"]), s) if " " in s else s + "%09"
def t_comment(s, rng):  return s.replace(" ", "/**/") if " " in s else s
TRANSFORMS = {"URL-encode": t_url, "Double-URL": t_dblurl, "Case-mix": t_case,
              "HTML-entity": t_html, "Whitespace": t_ws, "Inline-comment": t_comment}

def canonicalise(s):
    """Inference-time canonicalisation used in ablation E4: iterative URL
    decoding (max 3 rounds), HTML-entity decoding, whitespace normalisation."""
    prev = None; t = s
    for _ in range(3):
        if t == prev: break
        prev, t = t, unquote(t)
    return normalise(html.unescape(t).replace("/**/", " "))

# ───────────────────────── 4. classical baselines ─────────────────────────
class Classical:
    def __init__(self, kind):
        self.kind = kind
        self.vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), max_features=100000,
                                   sublinear_tf=True, lowercase=True)
        self.clf = {"TFIDF-SVM": LinearSVC(C=1.0, class_weight="balanced"),
                    "TFIDF-LR": LogisticRegression(max_iter=2000, C=10, class_weight="balanced"),
                    "TFIDF-NB": MultinomialNB(alpha=0.1),
                    "TFIDF-RF": RandomForestClassifier(n_estimators=200, n_jobs=-1, class_weight="balanced",
                                                       random_state=42)}[kind]
    def fit(self, X, y):
        self.clf.fit(self.vec.fit_transform(X), y); return self
    def proba(self, X):
        Z = self.vec.transform(X)
        if hasattr(self.clf, "predict_proba"):
            p = self.clf.predict_proba(Z); full = np.zeros((len(X), NC)); full[:, self.clf.classes_] = p; return full
        d = self.clf.decision_function(Z); full = np.full((len(X), NC), -1e9); full[:, self.clf.classes_] = d
        return softmax_np(full)
    def n_params(self):
        c = self.clf
        if hasattr(c, "coef_"): return int(np.prod(c.coef_.shape))
        if hasattr(c, "feature_log_prob_"): return int(np.prod(c.feature_log_prob_.shape))
        if hasattr(c, "estimators_"): return int(sum(e.tree_.node_count for e in c.estimators_))
        return None

# ───────────────────────── 5. char-level neural baselines ─────────────────────────
CHAR_LEN = 256
class CharVocab:
    def __init__(self, texts):
        from collections import Counter
        c = Counter(ch for t in texts for ch in t)
        self.itos = ["<pad>", "<unk>"] + [ch for ch, n in c.items() if n >= 2]
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}
    def encode(self, t):
        ids = [self.stoi.get(ch, 1) for ch in t[:CHAR_LEN]]
        return ids + [0] * (CHAR_LEN - len(ids))

class CharCNN(nn.Module):
    def __init__(self, V, n=NC):
        super().__init__()
        self.emb = nn.Embedding(V, 64, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(64, 128, k, padding=k // 2) for k in (3, 5, 7)])
        self.drop = nn.Dropout(0.3); self.fc = nn.Linear(384, n)
    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        h = torch.cat([F.relu(c(e)).max(2).values for c in self.convs], 1)
        return self.fc(self.drop(h))

class CharBiLSTM(nn.Module):
    def __init__(self, V, n=NC):
        super().__init__()
        self.emb = nn.Embedding(V, 64, padding_idx=0)
        self.lstm = nn.LSTM(64, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.drop = nn.Dropout(0.3); self.fc = nn.Linear(512, n)
    def forward(self, x):
        mask = (x != 0).unsqueeze(-1).float()
        h, _ = self.lstm(self.emb(x))
        mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        mx = h.masked_fill(mask == 0, -1e4).max(1).values
        return self.fc(self.drop(torch.cat([mean, mx], 1)))

class TensorDS(Dataset):
    def __init__(self, X, y=None): self.X = torch.tensor(X, dtype=torch.long); self.y = None if y is None else torch.tensor(y)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return (self.X[i], self.y[i]) if self.y is not None else self.X[i]

def train_char(kind, Xtr, ytr, Xva, yva, seed, n=NC):
    set_seed(seed)
    vocab = CharVocab(Xtr)
    enc = lambda T: np.array([vocab.encode(t) for t in T])
    A, B = enc(Xtr), enc(Xva)
    model = (CharCNN if kind == "CharCNN" else CharBiLSTM)(len(vocab.itos), n).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss(weight=class_weights(ytr, n).to(DEVICE))
    dl = DataLoader(TensorDS(A, ytr), batch_size=128, shuffle=True)
    best, best_state, hist = -1, None, []
    for ep in range(CHAR_EPOCHS if not QUICK else 1):
        model.train(); tot = 0
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += loss.item() * len(xb)
        pv = char_proba(model, B).argmax(1)
        f = f1_score(yva, pv, average="macro"); hist.append({"epoch": ep + 1, "train_loss": tot / len(A), "val_macro_f1": f})
        if f > best: best, best_state = f, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, vocab, hist

@torch.no_grad()
def char_proba(model, X, bs=512):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        out.append(F.softmax(model(torch.tensor(X[i:i + bs], dtype=torch.long).to(DEVICE)).float(), 1).cpu().numpy())
    return np.concatenate(out)

# ───────────────────────── 6. transformers ─────────────────────────
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel, get_linear_schedule_with_warmup
_TOK = {}
def tok(name):
    if name not in _TOK: _TOK[name] = AutoTokenizer.from_pretrained(name)
    return _TOK[name]

class TokDS(Dataset):
    def __init__(self, ids, y=None): self.ids, self.y = ids, y
    def __len__(self): return len(self.ids)
    def __getitem__(self, i): return (self.ids[i], None if self.y is None else int(self.y[i]))

def make_collate(pad_id):
    def collate(batch):
        L = max(len(b[0]) for b in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long); att = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (x, _) in enumerate(batch):
            ids[i, :len(x)] = torch.tensor(x); att[i, :len(x)] = 1
        y = None if batch[0][1] is None else torch.tensor([b[1] for b in batch])
        return ids, att, y
    return collate

def encode(name, texts):
    return tok(name)(list(texts), truncation=True, max_length=MAX_LEN)["input_ids"]

def truncation_rate(name, texts):
    ids = tok(name)(list(texts), truncation=False)["input_ids"]
    return float(np.mean([len(x) > MAX_LEN for x in ids]))

@torch.no_grad()
def tf_proba(model, name, texts, bs=128):
    model.eval(); ids = encode(name, texts)
    order = np.argsort([len(x) for x in ids]); out = np.zeros((len(ids), model.config.num_labels), dtype=np.float32)
    dl = DataLoader(TokDS([ids[i] for i in order]), batch_size=bs, collate_fn=make_collate(tok(name).pad_token_id))
    k = 0
    for a, m, _ in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            lo = model(input_ids=a.to(DEVICE), attention_mask=m.to(DEVICE)).logits
        out[order[k:k + len(a)]] = F.softmax(lo.float(), 1).cpu().numpy(); k += len(a)
    return out

def train_tf(name, Xtr, ytr, Xva, yva, n, seed, tag):
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=n, ignore_mismatched_sizes=True).to(DEVICE)
    ids = encode(name, Xtr)
    dl = DataLoader(TokDS(ids, ytr), batch_size=BATCH, shuffle=True,
                    collate_fn=make_collate(tok(name).pad_token_id), num_workers=0)
    epochs = 1 if QUICK else EPOCHS
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = len(dl) * epochs
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=AMP)
    crit = nn.CrossEntropyLoss(weight=class_weights(ytr, n).to(DEVICE))
    best, best_state, hist = -1, None, []
    for ep in range(epochs):
        model.train(); tot, t0 = 0, time.time()
        for a, m, y in dl:
            a, m, y = a.to(DEVICE), m.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                loss = crit(model(input_ids=a, attention_mask=m).logits.float(), y)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step(); tot += loss.item() * len(y)
        pv = tf_proba(model, name, Xva)
        vl = float(F.nll_loss(torch.log(torch.tensor(pv) + 1e-9), torch.tensor(yva)).item())
        f = f1_score(yva, pv.argmax(1), average="macro")
        hist.append({"epoch": ep + 1, "train_loss": tot / len(ids), "val_loss": vl, "val_macro_f1": f, "sec": time.time() - t0})
        log(f"   [{tag}] epoch {ep + 1}/{epochs} train_loss={tot / len(ids):.4f} val_loss={vl:.4f} val_macroF1={f:.4f} ({time.time() - t0:.0f}s)")
        if f > best: best, best_state = f, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, hist

# Stage checkpoints live outside OUT_DIR so they are not zipped with the results.
CKPT_DIR = os.path.join(os.path.dirname(OUT_DIR.rstrip("/")), "p2_checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)

def _load_ckpt(name, n, path):
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=n, ignore_mismatched_sizes=True)
    model.load_state_dict(torch.load(path, map_location="cpu")); return model.to(DEVICE)

def train_or_load(name, Xtr, ytr, Xva, yva, n, seed, tag):
    """train_tf with an on-disk checkpoint, so a crash after this stage does not
    lose it and the stage can be unloaded from (unified) memory afterwards."""
    pt, hj = os.path.join(CKPT_DIR, f"{tag}_s{seed}.pt"), os.path.join(CKPT_DIR, f"{tag}_s{seed}.json")
    if os.path.exists(pt) and os.path.exists(hj):
        log(f"   [{tag}] loaded checkpoint {pt}"); return _load_ckpt(name, n, pt), load_json(hj)
    model, hist = train_tf(name, Xtr, ytr, Xva, yva, n, seed, tag)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, pt); save_json(hist, hj)
    return model, hist

class TwoStage:
    """Stage 1: benign vs attack.  Stage 2: attack type (5-way), trained on
    attack samples only.  P(benign)=1-p1 ; P(type k)=p1 * p2_k."""
    def __init__(self, name, tag=""): self.name = name; self.thr = 0.5; self.tag = tag
    def fit(self, Xtr, ytr, Xva, yva, seed):
        import gc
        s1, h1 = train_or_load(self.name, Xtr, (ytr > 0).astype(int), Xva, (yva > 0).astype(int), 2, seed, self.tag + "stage1")
        # unload stage 1 before training stage 2: both together exceed 16 GB of unified memory
        del s1; gc.collect(); free_mem()
        a_tr, a_va = ytr > 0, yva > 0
        self.s2, h2 = train_or_load(self.name, Xtr[a_tr], ytr[a_tr] - 1, Xva[a_va], yva[a_va] - 1, NC - 1, seed, self.tag + "stage2")
        gc.collect(); free_mem()
        self.s1 = _load_ckpt(self.name, 2, os.path.join(CKPT_DIR, f"{self.tag}stage1_s{seed}.pt"))
        self.hist = {"stage1": h1, "stage2": h2}; return self
    def proba(self, X):
        p1 = tf_proba(self.s1, self.name, X)[:, 1]
        p2 = tf_proba(self.s2, self.name, X)
        out = np.zeros((len(X), NC), dtype=np.float32); out[:, 0] = 1 - p1; out[:, 1:] = p1[:, None] * p2
        self._p1, self._p2 = p1, p2
        return out
    def predict_from(self, prob):
        pred = np.where(1 - prob[:, 0] >= self.thr, prob[:, 1:].argmax(1) + 1, 0); return pred

def n_params_torch(m): return int(sum(p.numel() for p in m.parameters()))

@torch.no_grad()
def latency(fn, texts, bs_list=(1, 64), n=200):
    res = {}
    texts = list(texts[:n])
    for bs in bs_list:
        fn(texts[:min(bs, len(texts))])  # warm-up
        sync()
        t0 = time.perf_counter(); k = 0
        for i in range(0, len(texts), bs):
            fn(texts[i:i + bs]); k += len(texts[i:i + bs])
        sync()
        dt = time.perf_counter() - t0
        res[f"bs{bs}_ms_per_sample"] = 1000 * dt / k; res[f"bs{bs}_samples_per_s"] = k / dt
    return res

# ───────────────────────── 7. run E1 (+ E2 robustness inside) ─────────────────────────
rob_rng_seed = 123
ATT_TE = TE[TE.label > 0].reset_index(drop=True)
def robustness_eval(predict_fn):
    """predict_fn(list[str]) -> pred labels.  Returns detection rate and exact
    type accuracy on every transformed copy of the test attacks."""
    out = {}
    for tname, fn in [("Clean", None)] + list(TRANSFORMS.items()):
        rng = np.random.RandomState(rob_rng_seed)
        X = ATT_TE.text.tolist() if fn is None else [normalise(fn(t, rng)) for t in ATT_TE.text]
        p = np.asarray(predict_fn(X)); y = ATT_TE.label.values
        out[tname] = {"detection_rate": float((p > 0).mean()), "type_accuracy": float((p == y).mean()),
                      "macro_f1_attacks": float(f1_score(y, p, labels=list(range(1, NC)), average="macro", zero_division=0))}
    return out

def record(name, seed, prob, pred, extra=None, X=None, store_preds=True):
    m = evaluate(y_te, pred, prob)
    m.update({"model": name, "seed": seed}); m.update(extra or {})
    if store_preds:
        np.save(os.path.join(OUT_DIR, "results", f"{name}__s{seed}__prob.npy"), prob.astype(np.float32))
    save_json(m, rpath(f"{name}__s{seed}"))
    log(f"  >> {name} seed={seed}: {short(m)}")
    return m

Xtr, Xva, Xte = TR.text.values, VA.text.values, TE.text.values

log("\n[2] Classical baselines")
for kind in ["TFIDF-SVM", "TFIDF-LR", "TFIDF-NB", "TFIDF-RF"]:
    if done(f"{kind}__s42"): continue
    t0 = time.time(); c = Classical(kind).fit(Xtr, y_tr); tt = time.time() - t0
    prob = c.proba(Xte); pred = prob.argmax(1)
    ex = {"train_sec": tt, "params": c.n_params(), "latency": latency(lambda T: c.proba(T), Xte)}
    if RUN_ROB: ex["robustness"] = robustness_eval(lambda T: c.proba(T).argmax(1))
    record(kind, 42, prob, pred, ex)

log("\n[3] Char-level neural baselines")
for kind in (["CharCNN", "CharBiLSTM"] if RUN_CHAR else []):
    for s in SEEDS:
        if done(f"{kind}__s{s}"): continue
        t0 = time.time(); model, vocab, hist = train_char(kind, Xtr, y_tr, Xva, y_va, s); tt = time.time() - t0
        encT = lambda T: np.array([vocab.encode(t) for t in T])
        prob = char_proba(model, encT(Xte)); pred = prob.argmax(1)
        ex = {"train_sec": tt, "params": n_params_torch(model), "history": hist,
              "latency": latency(lambda T: char_proba(model, encT(T)), Xte)}
        if RUN_ROB and s == SEEDS[0]: ex["robustness"] = robustness_eval(lambda T: char_proba(model, encT(T)).argmax(1))
        record(kind, s, prob, pred, ex)
        del model; free_mem()

log("\n[4] Frozen BERT features + logistic regression (ablation: no fine-tuning)")
if RUN_TF and not done("BERT-frozen-LR__s42"):
    enc_model = AutoModel.from_pretrained(BERT).to(DEVICE).eval()
    @torch.no_grad()
    def cls_feats(texts, bs=128):
        ids = encode(BERT, texts); order = np.argsort([len(x) for x in ids]); H = np.zeros((len(ids), enc_model.config.hidden_size), np.float32)
        dl = DataLoader(TokDS([ids[i] for i in order]), batch_size=bs, collate_fn=make_collate(tok(BERT).pad_token_id)); k = 0
        for a, m, _ in dl:
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                h = enc_model(input_ids=a.to(DEVICE), attention_mask=m.to(DEVICE)).last_hidden_state[:, 0]
            H[order[k:k + len(a)]] = h.float().cpu().numpy(); k += len(a)
        return H
    t0 = time.time()
    Htr, Hte = cls_feats(Xtr), cls_feats(Xte)
    lr = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(Htr, y_tr)
    prob = lr.predict_proba(Hte); full = np.zeros((len(Xte), NC)); full[:, lr.classes_] = prob
    record("BERT-frozen-LR", 42, full, full.argmax(1), {"train_sec": time.time() - t0, "params": n_params_torch(enc_model)})
    del enc_model; free_mem()

if RUN_TF:
    stats["bert_truncation_rate"] = truncation_rate(BERT, df.text.values)
    save_json(stats, os.path.join(OUT_DIR, "results", "dataset_stats.json"))
    log(f"BERT truncation rate at MAX_LEN={MAX_LEN}: {stats['bert_truncation_rate']:.4f}")

log("\n[5] Fine-tuned transformers")
EMB_DUMP = None
for s in (SEEDS if RUN_TF else []):
    for name, mname in [("DistilBERT-single", DISTIL), ("BERT-single", BERT)]:
        if done(f"{name}__s{s}"): continue
        t0 = time.time(); model, hist = train_tf(mname, Xtr, y_tr, Xva, y_va, NC, s, name); tt = time.time() - t0
        prob = tf_proba(model, mname, Xte); pred = prob.argmax(1)
        ex = {"train_sec": tt, "params": n_params_torch(model), "history": hist,
              "latency": latency(lambda T: tf_proba(model, mname, T), Xte)}
        if s == SEEDS[0]:
            if RUN_ROB:
                ex["robustness"] = robustness_eval(lambda T: tf_proba(model, mname, T).argmax(1))
                ex["robustness_canonicalised"] = robustness_eval(lambda T: tf_proba(model, mname, [canonicalise(t) for t in T]).argmax(1))
        record(name, s, prob, pred, ex)
        del model; free_mem()

    name = "TwoStage-BERT"
    if done(f"{name}__s{s}"): continue
    t0 = time.time(); ts = TwoStage(BERT).fit(Xtr, y_tr, Xva, y_va, s); tt = time.time() - t0
    prob = ts.proba(Xte); pred = ts.predict_from(prob)
    # stage-wise diagnostics
    p1 = ts._p1; yb = (y_te > 0).astype(int)
    att = y_te > 0
    oracle = ts._p2[att].argmax(1) + 1       # stage 2 with perfect routing
    ex = {"train_sec": tt, "params": n_params_torch(ts.s1) + n_params_torch(ts.s2), "history": ts.hist,
          "stage1": {"auc": roc_auc_score(yb, p1), "ap": average_precision_score(yb, p1),
                     "accuracy": accuracy_score(yb, (p1 >= .5).astype(int)),
                     "f1": f1_score(yb, (p1 >= .5).astype(int))},
          "stage2_oracle": {"accuracy": accuracy_score(y_te[att], oracle),
                            "macro_f1": f1_score(y_te[att], oracle, average="macro")},
          "latency": latency(lambda T: ts.predict_from(ts.proba(T)), Xte)}
    if s == SEEDS[0]:
        np.save(os.path.join(OUT_DIR, "results", "twostage_p1.npy"), p1)
        if RUN_ROB:
            ex["robustness"] = robustness_eval(lambda T: ts.predict_from(ts.proba(T)))
            ex["robustness_canonicalised"] = robustness_eval(lambda T: ts.predict_from(ts.proba([canonicalise(t) for t in T])))
        # clean-test effect of canonicalisation
        pc = ts.proba([canonicalise(t) for t in Xte]); ex["clean_canonicalised"] = evaluate(y_te, ts.predict_from(pc), pc)
        # embeddings of the stage-2 encoder ([CLS], last layer) for a t-SNE figure
        sub = pd.concat([g.sample(min(len(g), 400), random_state=0) for _, g in TE.groupby("label")]).reset_index(drop=True)
        with torch.no_grad():
            ids = encode(BERT, sub.text.values); embs = []
            for i in range(0, len(ids), 128):
                a, m, _ = make_collate(tok(BERT).pad_token_id)([(x, None) for x in ids[i:i + 128]])
                with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                    o = ts.s2.base_model(input_ids=a.to(DEVICE), attention_mask=m.to(DEVICE)).last_hidden_state[:, 0]
                embs.append(o.float().cpu().numpy())
        np.save(os.path.join(OUT_DIR, "results", "tsne_emb.npy"), np.concatenate(embs)); np.save(os.path.join(OUT_DIR, "results", "tsne_lab.npy"), sub.label.values)
        # error examples for the paper's error analysis
        wrong = TE.assign(pred=[CLASSES[i] for i in pred])[pred != y_te][["text", "label_name", "pred", "source"]]
        wrong.to_csv(os.path.join(OUT_DIR, "results", "twostage_errors.csv"), index=False)
    record(name, s, prob, pred, ex)
    del ts; free_mem()

# ───────────────────────── 8. E3 leave-one-source-out ─────────────────────────
if RUN_LOSO:
    log("\n[6] Leave-one-source-out: hold out HttpParamsDataset")
    HOLD = "HttpParamsDataset"
    loso_test = df[df.source == HOLD].reset_index(drop=True)
    pool = df[(df.source != HOLD) & (df.split != "test")]
    pool = pool[~pool.group.isin(set(loso_test.group))]             # same template group -> drop
    if not os.path.exists(os.path.join(OUT_DIR, "data", "loso_train.csv")):
        sims = nearest_sim(pool.text.values, loso_test.text.values)  # nearest held-out payload
        pool = pool.assign(nn_sim=sims)
        purged = int((pool.nn_sim >= 0.90).sum()); pool = pool[pool.nn_sim < 0.90]
        va_mask = pool.split == "val"
        pool.to_csv(os.path.join(OUT_DIR, "data", "loso_train.csv"), index=False)
        stats["loso"] = {"held_out_source": HOLD, "test_size": int(len(loso_test)),
                         "test_class_counts": loso_test.label_name.value_counts().to_dict(),
                         "train_size": int((~va_mask).sum()), "val_size": int(va_mask.sum()),
                         "purged_near_duplicates": purged,
                         "train_class_counts": pool[~va_mask].label_name.value_counts().to_dict()}
        save_json(stats, os.path.join(OUT_DIR, "results", "dataset_stats.json"))
    pool = pd.read_csv(os.path.join(OUT_DIR, "data", "loso_train.csv"), keep_default_na=False)
    ltr, lva = pool[pool.split != "val"], pool[pool.split == "val"]
    yL = loso_test.label.values; labs = sorted(np.unique(yL).tolist())
    def loso_record(name, pred, prob):
        m = evaluate(yL, pred, prob, labels=labs); m["model"] = name
        save_json(m, rpath(f"LOSO__{name}")); log(f"  >> LOSO {name}: {short(m)}"); return m
    s = SEEDS[0]
    if not done("LOSO__TFIDF-SVM"):
        c = Classical("TFIDF-SVM").fit(ltr.text.values, ltr.label.values); p = c.proba(loso_test.text.values); loso_record("TFIDF-SVM", p.argmax(1), p)
    if RUN_CHAR and not done("LOSO__CharCNN"):
        m_, v_, _ = train_char("CharCNN", ltr.text.values, ltr.label.values, lva.text.values, lva.label.values, s)
        p = char_proba(m_, np.array([v_.encode(t) for t in loso_test.text])); loso_record("CharCNN", p.argmax(1), p); del m_
    if RUN_TF and RUN_LOSO_BERT and not done("LOSO__BERT-single"):
        m_, _ = train_tf(BERT, ltr.text.values, ltr.label.values, lva.text.values, lva.label.values, NC, s, "LOSO-BERT")
        p = tf_proba(m_, BERT, loso_test.text.values); loso_record("BERT-single", p.argmax(1), p); del m_
        free_mem()
    if RUN_TF and not done("LOSO__TwoStage-BERT"):
        ts = TwoStage(BERT, tag="LOSO-").fit(ltr.text.values, ltr.label.values, lva.text.values, lva.label.values, s)
        p = ts.proba(loso_test.text.values); loso_record("TwoStage-BERT", ts.predict_from(p), p); del ts

# ───────────────────────── 9. tables ─────────────────────────
log("\n[7] Tables")
MODEL_ORDER = ["TFIDF-NB", "TFIDF-LR", "TFIDF-SVM", "TFIDF-RF", "CharCNN", "CharBiLSTM",
               "BERT-frozen-LR", "DistilBERT-single", "BERT-single", "TwoStage-BERT"]
PRETTY = {"TFIDF-NB": "TF-IDF + NB", "TFIDF-LR": "TF-IDF + LR", "TFIDF-SVM": "TF-IDF + SVM",
          "TFIDF-RF": "TF-IDF + RF", "CharCNN": "Char-CNN", "CharBiLSTM": "Char-BiLSTM",
          "BERT-frozen-LR": "Frozen BERT + LR", "DistilBERT-single": "DistilBERT (single-stage)",
          "BERT-single": "BERT (single-stage)", "TwoStage-BERT": "Two-stage BERT (proposed)"}
R = {}
for f in os.listdir(os.path.join(OUT_DIR, "results")):
    if f.endswith(".json") and "__s" in f and not f.startswith("LOSO"):
        r = load_json(os.path.join(OUT_DIR, "results", f)); R.setdefault(r["model"], []).append(r)

def ms(vals, pct=True):
    v = np.array([x for x in vals if x is not None], float)
    if len(v) == 0: return "--"
    k = 100 if pct else 1
    return f"{k * v.mean():.2f}" if len(v) == 1 else f"{k * v.mean():.2f} $\\pm$ {k * v.std(ddof=1):.2f}"

rows = []
for m in MODEL_ORDER:
    if m not in R: continue
    rs = R[m]
    rows.append({"Model": PRETTY[m], "n_seeds": len(rs),
                 "Accuracy": ms([r["accuracy"] for r in rs]), "Macro-P": ms([r["macro_precision"] for r in rs]),
                 "Macro-R": ms([r["macro_recall"] for r in rs]), "Macro-F1": ms([r["macro_f1"] for r in rs]),
                 "Weighted-F1": ms([r["weighted_f1"] for r in rs]), "MCC": ms([r["mcc"] for r in rs], pct=False),
                 "AUC": ms([r.get("macro_auc_ovr") for r in rs], pct=False),
                 "FPR": ms([r["benign_fpr"] for r in rs]), "DR": ms([r["attack_detection_rate"] for r in rs])})
main = pd.DataFrame(rows); main.to_csv(os.path.join(OUT_DIR, "tables", "T_main.csv"), index=False)
log(main.to_string(index=False))

def first(m):
    rs = sorted(R.get(m, []), key=lambda r: r["seed"] != SEEDS[0]); return rs[0] if rs else None

pc = []
for m in ["TFIDF-SVM", "CharCNN", "BERT-single", "TwoStage-BERT"]:
    if m not in R: continue
    for c in CLASSES:
        pc.append({"Model": PRETTY[m], "Class": c,
                   "Precision": ms([r["per_class"][c]["precision"] for r in R[m]]),
                   "Recall": ms([r["per_class"][c]["recall"] for r in R[m]]),
                   "F1": ms([r["per_class"][c]["f1"] for r in R[m]]),
                   "Support": R[m][0]["per_class"][c]["support"]})
pd.DataFrame(pc).to_csv(os.path.join(OUT_DIR, "tables", "T_per_class.csv"), index=False)

eff = []
for m in MODEL_ORDER:
    r = first(m)
    if r is None or "latency" not in r: continue
    eff.append({"Model": PRETTY[m], "Params": r.get("params"), "Train_min": r.get("train_sec", 0) / 60,
                "Latency_bs1_ms": r["latency"].get("bs1_ms_per_sample"), "Throughput_bs64": r["latency"].get("bs64_samples_per_s"),
                "Macro-F1": r["macro_f1"]})
pd.DataFrame(eff).to_csv(os.path.join(OUT_DIR, "tables", "T_efficiency.csv"), index=False)

rob = []
for m in MODEL_ORDER:
    r = first(m)
    if r is None or "robustness" not in r: continue
    for t, v in r["robustness"].items():
        rob.append({"Model": PRETTY[m], "Transform": t, **v})
    if "robustness_canonicalised" in r:
        for t, v in r["robustness_canonicalised"].items():
            rob.append({"Model": PRETTY[m] + " + canonicalisation", "Transform": t, **v})
pd.DataFrame(rob).to_csv(os.path.join(OUT_DIR, "tables", "T_robustness.csv"), index=False)

loso = []
for m in ["TFIDF-SVM", "CharCNN", "BERT-single", "TwoStage-BERT"]:
    if done(f"LOSO__{m}"):
        r = load_json(rpath(f"LOSO__{m}"))
        loso.append({"Model": PRETTY[m], "Accuracy": r["accuracy"], "Macro-F1": r["macro_f1"],
                     "FPR": r["benign_fpr"], "DR": r["attack_detection_rate"],
                     **{f"F1-{c}": v["f1"] for c, v in r["per_class"].items()}})
pd.DataFrame(loso).to_csv(os.path.join(OUT_DIR, "tables", "T_loso.csv"), index=False)

ts_r = R.get("TwoStage-BERT", [])
if ts_r:
    abl = {"stage1_auc": ms([r["stage1"]["auc"] for r in ts_r], False), "stage1_f1": ms([r["stage1"]["f1"] for r in ts_r]),
           "stage2_oracle_acc": ms([r["stage2_oracle"]["accuracy"] for r in ts_r]),
           "stage2_oracle_macroF1": ms([r["stage2_oracle"]["macro_f1"] for r in ts_r]),
           "end_to_end_macroF1": ms([r["macro_f1"] for r in ts_r])}
    r0 = first("TwoStage-BERT")
    if "clean_canonicalised" in r0:
        abl["clean_canonicalised_macroF1"] = ms([r0["clean_canonicalised"]["macro_f1"]])
    save_json(abl, os.path.join(OUT_DIR, "tables", "T_ablation.json"))
    log("ablation:", abl)

# ───────────────────────── 10. figures ─────────────────────────
log("\n[8] Figures")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E5E7EB", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.edgecolor": "#6B7280", "savefig.dpi": 300, "savefig.bbox": "tight"})
INK, MUTED = "#111827", "#6B7280"
# validated palettes (dataviz validator: all checks pass)
C_SVM, C_BERT, C_TS, C_CNN = "#E85D04", "#2563EB", "#16A34A", "#7C3AED"
CLS_COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TICK = ["Benign", "SQLi", "XSS", "CMDi", "Path\nTraversal", "Other\nInjection"]
FIG = lambda n: os.path.join(OUT_DIR, "figures", n)
def save(fig, n):
    fig.savefig(FIG(n + ".png")); fig.savefig(FIG(n + ".pdf")); plt.close(fig)

# Fig: class distribution by split (horizontal bars, one hue)
cnt = df.groupby(["label_name", "split"]).size().unstack(fill_value=0).reindex(CLASSES)[["train", "val", "test"]]
fig, ax = plt.subplots(figsize=(6.0, 2.6))
left = np.zeros(len(cnt))
for sp, col in zip(["train", "val", "test"], ["#1E3A8A", "#3B82F6", "#93C5FD"]):
    ax.barh(cnt.index, cnt[sp], left=left, color=col, edgecolor="white", linewidth=1, label=sp.capitalize()); left += cnt[sp].values
for i, v in enumerate(left): ax.text(v + left.max() * 0.01, i, f"{int(v):,}", va="center", fontsize=8, color=INK)
ax.invert_yaxis(); ax.set_xlabel("Samples"); ax.grid(axis="y", visible=False)
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax.set_xlim(0, left.max() * 1.15)
save(fig, "fig_class_distribution")

# Fig: payload length per class (box, log scale)
fig, ax = plt.subplots(figsize=(6.0, 2.6))
data = [df[df.label_name == c].text.str.len().values for c in CLASSES]
ax.boxplot(data, vert=False, showfliers=False, patch_artist=True,
           boxprops=dict(facecolor="#BFDBFE", edgecolor="#1E3A8A"), medianprops=dict(color="#1E3A8A"))
ax.set_yticks(range(1, NC + 1)); ax.set_yticklabels(CLASSES)
ax.set_xscale("log"); ax.set_xlabel("Payload length (characters, log scale)"); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
save(fig, "fig_length_distribution")

# Fig: training curves (seed 0)
curves = [(m, first(m)) for m in ["BERT-single", "DistilBERT-single"] if first(m)]
r_ts = first("TwoStage-BERT")
if r_ts: curves += [("Stage 1 (two-stage)", {"history": r_ts["history"]["stage1"]}), ("Stage 2 (two-stage)", {"history": r_ts["history"]["stage2"]})]
if curves:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    cols = [C_BERT, C_CNN, C_TS, C_SVM]
    for (n_, r), col in zip(curves, cols):
        h = pd.DataFrame(r["history"]); lab = PRETTY.get(n_, n_)
        axes[0].plot(h.epoch, h.train_loss, "-o", color=col, ms=4, lw=1.6, label=lab + " (train)")
        if "val_loss" in h: axes[0].plot(h.epoch, h.val_loss, "--s", color=col, ms=4, lw=1.2, label=lab + " (val)")
        axes[1].plot(h.epoch, 100 * h.val_macro_f1, "-o", color=col, ms=4, lw=1.6, label=lab)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss (solid: train, dashed: val)"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Validation macro-F1 (%)")
    for a in axes: a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    hs, ls = axes[1].get_legend_handles_labels()
    fig.legend(hs, ls, frameon=False, fontsize=7, ncol=len(ls), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig_training_curves")

# Fig: confusion matrices (row-normalised %, counts annotated)
def cm_plot(ax, cm, title):
    cm = np.array(cm); pct = 100 * cm / cm.sum(1, keepdims=True).clip(min=1)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]:.1f}%", ha="center", va="center", fontsize=6,
                    color="white" if pct[i, j] > 55 else INK)
    ax.set_xticks(range(NC)); ax.set_yticks(range(NC)); ax.set_xticklabels(CLASSES, rotation=35, ha="right", fontsize=7)
    ax.set_yticklabels(CLASSES, fontsize=7); ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=9); ax.grid(False)
for m in ["TwoStage-BERT", "BERT-single", "TFIDF-SVM", "CharCNN"]:
    r = first(m)
    if r:
        fig, ax = plt.subplots(figsize=(3.6, 3.3)); cm_plot(ax, r["confusion_matrix"], PRETTY[m]); save(fig, f"fig_cm_{m}")

# Fig: per-class F1 (grouped bars, 4 models)
sel = [(m, c) for m, c in [("TFIDF-SVM", C_SVM), ("CharCNN", C_CNN), ("BERT-single", C_BERT), ("TwoStage-BERT", C_TS)] if m in R]
if sel:
    fig, ax = plt.subplots(figsize=(7.0, 2.8)); w = 0.8 / len(sel); x = np.arange(NC)
    for k, (m, col) in enumerate(sel):
        v = [100 * np.mean([r["per_class"][c]["f1"] for r in R[m]]) for c in CLASSES]
        ax.bar(x + (k - (len(sel) - 1) / 2) * w, v, w * 0.92, color=col, label=PRETTY[m])
    ax.set_xticks(x); ax.set_xticklabels(TICK); ax.set_ylabel("F1-score (%)")
    lo = min(100 * min(r["per_class"][c]["f1"] for m, _ in sel for r in R[m] for c in CLASSES) - 5, 80)
    ax.set_ylim(max(lo, 0), 100.5); ax.legend(frameon=False, ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0)); ax.grid(axis="x", visible=False)
    save(fig, "fig_per_class_f1")

# Fig: attack-vs-benign ROC and PR (seed 0 probabilities)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8)); yb = (y_te > 0).astype(int)
for m, col in [("TFIDF-SVM", C_SVM), ("CharCNN", C_CNN), ("BERT-single", C_BERT), ("TwoStage-BERT", C_TS)]:
    f = os.path.join(OUT_DIR, "results", f"{m}__s{SEEDS[0]}__prob.npy")
    if not os.path.exists(f): continue
    pa = 1 - np.load(f)[:, 0]
    fpr, tpr, _ = roc_curve(yb, pa); pr, rc, _ = precision_recall_curve(yb, pa)
    axes[0].plot(fpr, tpr, color=col, lw=1.6, label=f"{PRETTY[m]} (AUC={roc_auc_score(yb, pa):.4f})")
    axes[1].plot(rc, pr, color=col, lw=1.6, label=f"{PRETTY[m]} (AP={average_precision_score(yb, pa):.4f})")
axes[0].set_xscale("log"); axes[0].set_xlim(1e-4, 1); axes[0].set_xlabel("False-positive rate (log scale)"); axes[0].set_ylabel("True-positive rate")
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_ylim(0.9, 1.002)
for a in axes: a.legend(frameon=False, fontsize=6, loc="lower right")
save(fig, "fig_roc_pr")

# Fig: robustness (detection rate per transform)
rb = pd.DataFrame(rob)
if len(rb):
    show = [("TF-IDF + SVM", C_SVM), ("Char-CNN", C_CNN), ("BERT (single-stage)", C_BERT), ("Two-stage BERT (proposed)", C_TS)]
    show = [(m, c) for m, c in show if m in set(rb.Model)]
    tnames = ["Clean"] + list(TRANSFORMS)
    for metric, lab, fn in [("detection_rate", "Attack detection rate (%)", "fig_robustness_detection"),
                            ("type_accuracy", "Attack-type accuracy (%)", "fig_robustness_type")]:
        fig, ax = plt.subplots(figsize=(7.0, 2.8)); w = 0.8 / len(show); x = np.arange(len(tnames))
        for k, (m, col) in enumerate(show):
            v = [100 * rb[(rb.Model == m) & (rb.Transform == t)][metric].values[0] for t in tnames]
            ax.bar(x + (k - (len(show) - 1) / 2) * w, v, w * 0.92, color=col, label=m)
        ax.set_xticks(x); ax.set_xticklabels([t.replace("-", "-\n") for t in tnames]); ax.set_ylabel(lab); ax.set_ylim(0, 105)
        ax.legend(frameon=False, ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0)); ax.grid(axis="x", visible=False)
        save(fig, fn)

# Fig: LOSO macro-F1 / detection / FPR
lo_df = pd.DataFrame(loso)
if len(lo_df):
    fig, ax = plt.subplots(figsize=(6.0, 2.6)); mets = ["Macro-F1", "DR", "FPR"]; x = np.arange(len(mets)); w = 0.8 / len(lo_df)
    colmap = {"TF-IDF + SVM": C_SVM, "Char-CNN": C_CNN, "BERT (single-stage)": C_BERT, "Two-stage BERT (proposed)": C_TS}
    for k, (_, r) in enumerate(lo_df.iterrows()):
        ax.bar(x + (k - (len(lo_df) - 1) / 2) * w, [100 * r[m_] for m_ in mets], w * 0.92, color=colmap[r.Model], label=r.Model)
    ax.set_xticks(x); ax.set_xticklabels(["Macro-F1", "Detection rate", "Benign FPR"]); ax.set_ylabel("%")
    ax.set_ylim(0, 105); ax.legend(frameon=False, ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0)); ax.grid(axis="x", visible=False)
    save(fig, "fig_loso")

# Fig: macro-F1 vs latency
ef = pd.DataFrame(eff)
if len(ef):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ef = ef.sort_values("Macro-F1").reset_index(drop=True)
    for k_, r in ef.iterrows():
        prop = "proposed" in r.Model
        ax.scatter(r.Latency_bs1_ms, 100 * r["Macro-F1"], s=48 if prop else 28, color=C_TS if prop else "#6B7280", zorder=3,
                   edgecolor="white", linewidth=1.5)
        ax.annotate(r.Model.replace(" (proposed)", "*"), (r.Latency_bs1_ms, 100 * r["Macro-F1"]), xytext=(5, 4 if k_ % 2 == 0 else -9), textcoords="offset points", fontsize=6.5, color=INK)
    ax.set_xscale("log"); ax.set_xlabel("Latency per request, batch size 1 (ms, log scale)"); ax.set_ylabel("Macro-F1 (%)")
    save(fig, "fig_f1_vs_latency")

# Fig: t-SNE of stage-2 [CLS] embeddings
ep = os.path.join(OUT_DIR, "results", "tsne_emb.npy")
if os.path.exists(ep):
    from sklearn.manifold import TSNE
    E = np.load(ep); L = np.load(os.path.join(OUT_DIR, "results", "tsne_lab.npy"))
    Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(E)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    for i, c in enumerate(CLASSES):
        z = Z[L == i]
        if len(z) == 0: continue
        ax.scatter(z[:, 0], z[:, 1], s=5, color=CLS_COL[i], alpha=0.7, linewidths=0, label=c)
        cx, cy = np.median(z, 0); ax.text(cx, cy, c, fontsize=7, color=INK, ha="center", weight="bold",
                                          bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); ax.legend(frameon=False, fontsize=6, markerscale=3, loc="best")
    save(fig, "fig_tsne")

# ───────────────────────── 11. summary + zip ─────────────────────────
with open(os.path.join(OUT_DIR, "SUMMARY.md"), "w") as f:
    f.write(f"# Paper 2 results ({time.strftime('%Y-%m-%d %H:%M')})\n\nDevice: {DEVICE}  Seeds: {SEEDS}\n\n")
    f.write("## Dataset\n```\n" + json.dumps({k: v for k, v in stats.items() if k != "raw_counts_by_source"}, indent=1, default=str) + "\n```\n")
    f.write("## Main results (test set)\n```\n" + main.to_string(index=False) + "\n```\n")
    if len(lo_df): f.write("\n## LOSO\n```\n" + lo_df.to_string(index=False) + "\n```\n")
zp = os.path.join(os.path.dirname(OUT_DIR.rstrip("/")), "p2_results.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(OUT_DIR):
        for fn in files:
            p = os.path.join(root, fn)
            if fn.endswith(".npy") and "prob" in fn and os.path.getsize(p) > 5e6: continue
            z.write(p, os.path.relpath(p, os.path.dirname(OUT_DIR.rstrip("/"))))
log(f"\nDONE. Download {zp} and upload it to the chat.")
