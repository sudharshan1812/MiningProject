import numpy as np


def roc_auc(y, p):
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    y_s = y[order]
    rank_sum = float(np.sum(np.arange(1, len(y_s) + 1)[y_s == 1]))
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def pr_auc(y, p):
    order = np.argsort(-p, kind="mergesort")
    y_s = y[order]
    tp = np.cumsum(y_s)
    fp = np.cumsum(1 - y_s)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(tp[-1], 1)
    ap = 0.0
    prev = 0.0
    for r, prec in zip(recall, precision):
        ap += (r - prev) * prec
        prev = r
    return ap


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def confusion(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}


def report_metrics(y, p, threshold):
    c = confusion(y, p, threshold)
    prec = c["TP"] / (c["TP"] + c["FP"]) if c["TP"] + c["FP"] else 0.0
    rec = c["TP"] / (c["TP"] + c["FN"]) if c["TP"] + c["FN"] else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (c["TP"] + c["TN"]) / len(y)
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc(y, p), 4),
        "pr_auc": round(pr_auc(y, p), 4),
        "confusion_matrix": c,
    }


def fit_platt(p, y, iters=100):
    logit = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    a, b = 0.0, 0.0
    for _ in range(iters):
        z = a * logit + b
        mu = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        w = mu * (1.0 - mu)
        h = np.array([
            [np.sum(w * logit * logit), np.sum(w * logit)],
            [np.sum(w * logit), np.sum(w)],
        ]) + 1e-9 * np.eye(2)
        g = np.array([np.sum((mu - y) * logit), np.sum(mu - y)])
        d = -np.linalg.solve(h, g)
        a += d[0]
        b += d[1]
        if np.linalg.norm(d) < 1e-6:
            break
    return a, b


def apply_platt(p, a, b):
    logit = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    return 1.0 / (1.0 + np.exp(-np.clip(a * logit + b, -30, 30)))
