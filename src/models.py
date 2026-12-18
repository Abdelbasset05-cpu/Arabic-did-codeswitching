"""Training code for the four models compared in the paper.

- N-gram SVM: TF-IDF over character 1-5-grams (char_wb), LinearSVC, C chosen on dev.
- AraBERT v02 and CANINE-s: fine-tuned with Hugging Face Trainer.
- Char-TF: our transformer (char_transformer.py), trained from scratch, optionally
  with code-switching augmentation (augmentation.py).
"""
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, TensorDataset

from augmentation import augment
from char_transformer import CharTransformer, build_vocab, encode

# Settings used in the paper (Table "Training setup").
HF_MODELS = {
    "arabert": dict(name="aubmindlab/bert-base-arabertv02", max_len=64, epochs=3, lr=2e-5, batch=32),
    "canine": dict(name="google/canine-s", max_len=160, epochs=4, lr=5e-5, batch=32),
}
SEEDS = [42, 43, 44]


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_svm(train_texts, train_labels, dev_texts, dev_labels, Cs=(0.1, 0.3, 1.0)):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), sublinear_tf=True, min_df=2, max_features=400_000)
    X = vec.fit_transform(train_texts)
    best = None
    for C in Cs:
        clf = LinearSVC(C=C).fit(X, train_labels)
        f1 = f1_score(dev_labels, clf.predict(vec.transform(dev_texts)), average="macro")
        if best is None or f1 > best[0]:
            best = (f1, C, clf)
    _, C, clf = best
    return (lambda texts: list(clf.predict(vec.transform(list(texts))))), C


def train_chartf(train_texts, train_labels, dev_texts, dev_labels, labels, seed,
                 epochs=40, lr=1e-3, patience=5, batch=128, aug_words=None, device=None):
    """Train Char-TF. If aug_words=(fr, en) is given, training sentences are code-switched
    afresh at every epoch (experiment 03); the dev set used for early stopping stays clean."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_all_seeds(seed)
    rng = random.Random(seed)
    label2id = {l: i for i, l in enumerate(labels)}
    extra = "".join(aug_words[0] + aug_words[1]) if aug_words else ""
    itos, stoi = build_vocab(train_texts, extra)
    y = torch.tensor([label2id[l] for l in train_labels])
    X_clean = encode(list(train_texts), stoi)
    model = CharTransformer(len(itos), len(labels)).to(device)

    @torch.no_grad()
    def predict(texts):
        model.eval()
        out = [model(X.to(device)).argmax(-1).cpu() for (X,) in DataLoader(TensorDataset(encode(list(texts), stoi)), batch_size=512)]
        return [labels[i] for i in torch.cat(out).tolist()]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = epochs * math.ceil(len(train_texts) / batch)
    warm = int(0.05 * total)  # linear warm-up, then linear decay
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * max(0.0, (total - s) / max(1, total - warm)))
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, history = -1, None, 0, []
    for ep in range(1, epochs + 1):
        X = encode(augment(list(train_texts), rng, *aug_words), stoi) if aug_words else X_clean
        model.train()
        losses = []
        for xb, yb in DataLoader(TensorDataset(X, y), batch_size=batch, shuffle=True, generator=g):
            loss = F.cross_entropy(model(xb.to(device)), yb.to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        f1 = f1_score(dev_labels, predict(dev_texts), average="macro")
        history.append({"epoch": ep, "train_loss": float(np.mean(losses)), "dev_macro_f1": float(f1)})
        if f1 > best:
            best, bad, best_state = f1, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)  # best epoch on dev, never on test
    return predict, stoi, history


def finetune_hf(key, train_texts, train_labels, dev_texts, dev_labels, labels, seed, out_dir="/tmp/ckpt"):
    """Fine-tune AraBERT or CANINE: pretrained encoder + new 6-way classification layer."""
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    cfg = HF_MODELS[key]
    set_seed(seed)
    set_all_seeds(seed)
    label2id = {l: i for i, l in enumerate(labels)}
    tok = AutoTokenizer.from_pretrained(cfg["name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["name"], num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=label2id, ignore_mismatched_sizes=True)

    def to_ds(texts, labs=None):
        d = {"text": list(texts)}
        if labs is not None:
            d["label"] = [label2id[l] for l in labs]
        return Dataset.from_dict(d).map(lambda b: tok(b["text"], truncation=True, max_length=cfg["max_len"]),
                                        batched=True, remove_columns=["text"])

    def metrics(p):
        pr = np.argmax(p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions, -1)
        return {"macro_f1": f1_score(p.label_ids, pr, average="macro")}

    tr = to_ds(train_texts, train_labels)
    steps = math.ceil(len(tr) / cfg["batch"]) * cfg["epochs"]
    args = TrainingArguments(output_dir=f"{out_dir}_{key}_s{seed}", eval_strategy="epoch", save_strategy="epoch",
                             save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="macro_f1",
                             learning_rate=cfg["lr"], per_device_train_batch_size=cfg["batch"], per_device_eval_batch_size=128,
                             num_train_epochs=cfg["epochs"], weight_decay=0.01, warmup_steps=int(0.1 * steps),
                             fp16=torch.cuda.is_available(), report_to="none", seed=seed)
    trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=to_ds(dev_texts, dev_labels),
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
    trainer.train()

    def predict(texts):
        o = trainer.predict(to_ds(texts)).predictions
        o = o[0] if isinstance(o, tuple) else o
        return [labels[i] for i in np.argmax(o, -1)]

    return predict
