
import sys

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def main(truth_path: str, pred_path: str, target: str) -> None:
    truth = pd.read_csv(truth_path)[["smiles", target]]
    preds = pd.read_csv(pred_path)

    pred_col = next(c for c in preds.columns if c != "smiles")
    merged = truth.merge(preds[["smiles", pred_col]], on="smiles", suffixes=("_true", "_pred"))

    y = merged[f"{target}_true" if f"{target}_true" in merged else target].to_numpy()
    s = merged[pred_col if pred_col in merged else f"{target}_pred"].to_numpy()

    print(f"n         = {len(merged)}")
    print(f"pos rate  = {y.mean():.4f}")
    print(f"AUROC     = {roc_auc_score(y, s):.4f}")
    print(f"AUPRC     = {average_precision_score(y, s):.4f}")
    print(f"pred range= [{s.min():.4f}, {s.max():.4f}]")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
