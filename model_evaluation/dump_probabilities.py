#!/usr/bin/env python3
"""Dump held-out-test probabilities + true labels for a lithology model.

Writes model_evaluation/probs_<model>.npz (probs, y, codes, names, model)
consumed by plot_confusion_roc.py. Run each model with the project venv:

  .venv/bin/python model_evaluation/dump_probabilities.py xgb
  .venv/bin/python model_evaluation/dump_probabilities.py rf
  .venv/bin/python model_evaluation/dump_probabilities.py lstm
  .venv/bin/python model_evaluation/dump_probabilities.py lgbm
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_lithology_models import OUT_DIR, RUNNERS, build_args  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=list(RUNNERS))
    args = ap.parse_args()

    ns = build_args(args.model)
    name, codes, names, y, probs = RUNNERS[args.model](ns)
    out = os.path.join(OUT_DIR, f"probs_{args.model}.npz")
    np.savez(out, probs=np.asarray(probs, dtype=np.float64),
             y=np.asarray(y, dtype=int), codes=np.asarray(codes, dtype=int),
             names=np.asarray(names), model=name)
    print(f"wrote {out}: probs {probs.shape}  n={len(y)}  classes={len(codes)}")


if __name__ == "__main__":
    main()
