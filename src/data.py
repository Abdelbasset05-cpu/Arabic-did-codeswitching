"""Loading and light cleaning of MADAR Corpus-6 and of our code-switched test set.

Used by every experiment, so all models see exactly the same text.
"""
import glob
import os
import re
from collections import Counter

import pandas as pd

# Harakat, tanwin, shadda, sukun, maddah, dagger alef and Quranic marks.
TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670]")
TATWEEL = "\u0640"


def normalize(text, keep_tashkeel=False):
    """Remove tashkeel and tatweel, collapse spaces.

    Alef forms (أ إ آ ا), taa marbuta (ة) and alif maqsura (ى) are kept on purpose:
    spelling habits differ between dialects, so they can be dialect clues.
    """
    s = str(text)
    if not keep_tashkeel:
        s = TASHKEEL.sub("", s)
    s = s.replace(TATWEEL, "")
    return re.sub(r"\s+", " ", s).strip()


def load_madar(data_dir):
    """Read the MADAR v1.1 per-city TSV files and keep the Corpus-6 rows.

    Returns a DataFrame with columns raw, text, label, split (train/dev/test).
    """
    parts = []
    for f in glob.glob(os.path.join(data_dir, "**", "*.tsv"), recursive=True):
        d = pd.read_csv(f, sep="\t", quoting=3, dtype=str)
        cols = {c.lower(): c for c in d.columns}
        if not {"split", "sent", "lang"} <= set(cols):
            continue
        d = d[d[cols["split"]].str.lower().str.contains("corpus-6", na=False)]
        if len(d):
            parts.append(pd.DataFrame({
                "raw": d[cols["sent"]],
                "label": d[cols["lang"]].str.strip(),
                "split": d[cols["split"]].str.lower().str.extract(r"(train|dev|test)")[0],
            }))
    if not parts:
        raise FileNotFoundError(f"No MADAR Corpus-6 TSV files found under {data_dir}")
    df = pd.concat(parts, ignore_index=True).dropna(subset=["raw", "label", "split"])
    df["text"] = df["raw"].map(normalize)
    return df[df["text"].str.len() > 0].reset_index(drop=True)


def split_madar(df):
    return tuple(df[df.split == s].reset_index(drop=True) for s in ["train", "dev", "test"])


def load_codeswitched(path, train_texts=None):
    """Load the 230 Darija pairs (original vs. French/English code-switched).

    Any pair whose original sentence appears in the MADAR training split is removed,
    so no model has seen the test sentences.
    """
    cs = pd.read_csv(path)
    cs.columns = [c.strip().lower() for c in cs.columns]
    cs["cs_lang"] = cs["cs_lang"].astype(str).str.strip().str.upper().map(lambda v: "FR" if v.startswith("F") else "EN")
    cs["original"] = cs["original"].map(normalize)
    cs["codeswitched"] = cs["codeswitched"].map(normalize)
    if train_texts is not None:
        before = len(cs)
        cs = cs[~cs["original"].isin(set(train_texts))].reset_index(drop=True)
        print(f"Leakage check: removed {before - len(cs)} pairs seen in training, {len(cs)} kept")
    print("Pairs by language:", dict(Counter(cs["cs_lang"])))
    return cs
