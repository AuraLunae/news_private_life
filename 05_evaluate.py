"""人手ラベルとモデル出力を突き合わせて性能を評価し、閾値を決める（out/threshold.json）。
ラベル標本は層化抽出なので、指標は重み w=N_h/n_h で母集団に合わせて計算する。
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import DATA, LABELS, SCORES, THRESHOLD_JSON, read_jsonl


def confusion(y, f, w):
    tp = (w * ((y == 1) & (f == 1))).sum()
    fp = (w * ((y == 0) & (f == 1))).sum()
    fn = (w * ((y == 1) & (f == 0))).sum()
    tn = (w * ((y == 0) & (f == 0))).sum()
    return tp, fp, fn, tn


def metrics(y, p, w, t):
    f = (p >= t).astype(int)
    tp, fp, fn, tn = confusion(y, f, w)
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else np.nan
    return dict(t=t, precision=prec, recall=rec, specificity=spec, f1=f1, youden=rec + spec - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--criterion", choices=["f1", "youden"], default="f1")
    ap.add_argument("--threshold", type=float, default=None, help="手動で閾値を指定する場合")
    a = ap.parse_args()

    ls = pd.read_parquet(DATA / "label_sample.parquet")
    lab = pd.read_csv(LABELS).dropna(subset=["label"])
    sc = pd.DataFrame(read_jsonl(SCORES))[["id", "p"]].drop_duplicates("id")
    df = ls.merge(lab, on="id").merge(sc, on="id")
    y, p, w = df.label.astype(int).to_numpy(), df.p.to_numpy(), df.w.to_numpy()
    print(f"評価対象 {len(df)} 件 / 陽性 {y.sum()} 件（重み付き有病率 {np.average(y, weights=w):.3f}）")
    if y.sum() < 20:
        print("警告: 陽性が20件未満です。閾値と補正が不安定になります。ラベルを増やしてください。")

    print(f"\n重み付きAUROC（全体）: {roc_auc_score(y, p, sample_weight=w):.3f}")
    for src, g in df.groupby("source"):
        if g.label.nunique() == 2:
            print(f"  {src}: {roc_auc_score(g.label, g.p, sample_weight=g.w):.3f}（n={len(g)}）")
    df["era"] = (df.yr // 5) * 5
    print("  5年区分別（年代で精度が変わらないか）:")
    for (src, era), g in df.groupby(["source", "era"]):
        if g.label.nunique() == 2 and len(g) >= 10:
            print(f"    {src} {era}-: AUROC {roc_auc_score(g.label, g.p, sample_weight=g.w):.3f}（n={len(g)}）")

    grid = pd.DataFrame([metrics(y, p, w, t) for t in np.round(np.arange(0.05, 0.96, 0.05), 2)])
    print("\n閾値ごとの性能（重み付き）:\n" + grid.round(3).to_string(index=False))
    t = a.threshold if a.threshold is not None else float(grid.loc[grid[a.criterion].idxmax(), "t"])
    THRESHOLD_JSON.write_text(json.dumps({"threshold": t, "criterion": a.criterion if a.threshold is None else "manual"}))
    print(f"\n採用する閾値: {t} → {THRESHOLD_JSON}")
    print("注: PPI補正が閾値による偏りを打ち消すので、閾値は厳密な最適でなくても構いません。")


if __name__ == "__main__":
    main()
