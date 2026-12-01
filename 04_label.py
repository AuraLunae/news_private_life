"""人手ラベル付け（ターミナル）。モデルのスコアは見せない（ブラインド）。
y=私生活ニュース / n=違う / ?=判断不能（評価から除外）/ q=終了。何度でも再開できる。
"""
import csv

import pandas as pd

from common import DATA, DEFINITION, LABELS, SEED


def main():
    df = pd.read_parquet(DATA / "label_sample.parquet").sample(frac=1, random_state=SEED)
    done = set()
    if LABELS.exists():
        done = set(pd.read_csv(LABELS).id)
    todo = df[~df.id.isin(done)]
    print(DEFINITION)
    print(f"\n残り {len(todo)} 件 / 済み {len(done)} 件\n" + "-" * 60)
    new = not LABELS.exists()
    with open(LABELS, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["id", "label"])
        for i, r in enumerate(todo.itertuples(), 1):
            print(f"\n[{i}/{len(todo)}] {r.title}\n{r.text}\n")
            while True:
                k = input("y / n / ? / q > ").strip().lower()
                if k in ("y", "n", "?", "q"):
                    break
            if k == "q":
                break
            w.writerow([r.id, {"y": 1, "n": 0, "?": ""}[k]])
            f.flush()


if __name__ == "__main__":
    main()
