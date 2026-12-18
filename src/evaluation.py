"""Metrics shared by all experiments: macro-F1 on clean text, paired Darija recall
before/after code-switching, and the exact McNemar test."""
from collections import Counter

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

DARIJA = "RAB"


def clean_metrics(gold, pred, labels):
    return {
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_f1": float(f1_score(gold, pred, average="macro")),
        "per_class_f1": dict(zip(labels, f1_score(gold, pred, labels=labels, average=None).round(4).tolist())),
        "confusion_row_pct": (100 * confusion_matrix(gold, pred, labels=labels, normalize="true")).round(1).tolist(),
    }


def mcnemar_exact(ok_before, ok_after):
    """Exact (binomial) McNemar test on paired correct/incorrect outcomes.

    broke = right before, wrong after; fixed = wrong before, right after.
    Under H0 (switching has no effect) each changed pair is a fair coin flip, so
    p = 2 * P(X <= min(broke, fixed)) with X ~ Binomial(broke + fixed, 0.5), capped at 1.
    """
    ok_before, ok_after = np.asarray(ok_before, bool), np.asarray(ok_after, bool)
    b = int((ok_before & ~ok_after).sum())
    c = int((~ok_before & ok_after).sum())
    p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
    return b, c, p


def codeswitch_eval(pred_original, pred_codeswitched, langs, darija=DARIJA):
    """Darija recall on the original and on the code-switched version of the same sentences."""
    po, pc, langs = np.asarray(pred_original), np.asarray(pred_codeswitched), np.asarray(langs)
    out = {}
    for lang in ["ALL", "FR", "EN"]:
        m = np.ones(len(langs), bool) if lang == "ALL" else langs == lang
        ok_o, ok_c = po[m] == darija, pc[m] == darija
        b, c, p = mcnemar_exact(ok_o, ok_c)
        out[lang] = {
            "n": int(m.sum()),
            "recall_original": float(ok_o.mean()),
            "recall_codeswitched": float(ok_c.mean()),
            "drop_points": float(100 * (ok_o.mean() - ok_c.mean())),
            "broke": b, "fixed": c, "mcnemar_p": p,
            "wrong_cs_predicted_as": {k: int(v) for k, v in Counter(pc[m][~ok_c]).items()},
        }
    return out


def mean_std(values, digits=1):
    v = np.asarray(values, float)
    return f"{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}" if len(v) > 1 else f"{v.mean():.{digits}f}"
