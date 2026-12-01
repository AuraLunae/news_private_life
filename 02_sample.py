"""層化抽出。
  (a) ラベル用: 媒体×年で層化（媒体間は均等配分、媒体内は年の規模に比例＋下限）
  (b) 判定用  : 媒体×月ごとに最大 n 件を単純無作為抽出（ラベル用に選んだ記事は除く）
どちらも「全記事（重複除去後）」が母集団で、キーワードによる事前絞り込みはしない。
"""
import argparse

import duckdb
import numpy as np
import pandas as pd

from common import DATA, DB, MIN_STRATUM, SEED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-month", type=int, default=200)
    ap.add_argument("--n-label", type=int, default=400, help="人手ラベル用の合計件数")
    ap.add_argument("--min-per-year", type=int, default=5)
    a = ap.parse_args()

    con = duckdb.connect(str(DB), read_only=True)
    meta = con.execute("SELECT id, source, ym, yr FROM articles").df()
    meta["ym"] = pd.to_datetime(meta["ym"])

    # 母集団 = 件数が十分ある媒体×月
    N = meta.groupby(["source", "ym"]).size().rename("N").reset_index()
    ok = N[N.N >= MIN_STRATUM]
    dropped = N[N.N < MIN_STRATUM]
    if len(dropped):
        print(f"件数が{MIN_STRATUM}未満で除外した媒体×月: {len(dropped)}（例: {dropped.head(3).values.tolist()}）")
    pop = meta.merge(ok[["source", "ym"]], on=["source", "ym"])
    rng = np.random.default_rng(SEED)
    pop = pop.sample(frac=1, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)

    # --- (a) ラベル用 ---
    media = sorted(pop.source.unique())
    per_media = a.n_label // len(media)
    Ny = pop.groupby(["source", "yr"]).size().rename("N_h").reset_index()
    Ny["n_h"] = 0
    for m in media:
        s = Ny.source == m
        share = Ny.loc[s, "N_h"] / Ny.loc[s, "N_h"].sum()
        Ny.loc[s, "n_h"] = np.maximum(a.min_per_year, np.round(per_media * share)).astype(int)
    Ny["n_h"] = np.minimum(Ny.n_h, Ny.N_h)
    pop = pop.merge(Ny, on=["source", "yr"])
    pop["rank_y"] = pop.groupby(["source", "yr"]).cumcount()
    label = pop[pop.rank_y < pop.n_h].copy()
    label["w"] = label.N_h / label.n_h

    # --- (b) 判定用（ラベル用を除く）---
    rest = pop[~pop.id.isin(label.id)].copy()
    rest["rank_m"] = rest.groupby(["source", "ym"]).cumcount()
    judge = rest[rest.rank_m < a.n_per_month].copy()
    judge["n_before"] = 0
    strata = ok.merge(judge.groupby(["source", "ym"]).size().rename("n").reset_index(), on=["source", "ym"], how="left")
    strata["n"] = strata.n.fillna(0).astype(int)

    # --- 本文を取り出して保存 ---
    ids = pd.DataFrame({"id": pd.concat([label.id, judge.id]).unique()})
    con.register("sel", ids)
    full = con.execute(
        "SELECT a.id, a.source, a.ym, a.yr, a.title, a.text, a.section, a.keywords FROM articles a JOIN sel USING (id)"
    ).df()
    full["ym"] = pd.to_datetime(full["ym"])

    lab_out = label[["id", "N_h", "n_h", "w"]].merge(full, on="id")
    jud_out = judge[["id"]].merge(full, on="id")
    lab_out.to_parquet(DATA / "label_sample.parquet", index=False)
    jud_out.to_parquet(DATA / "judge_sample.parquet", index=False)
    strata.to_parquet(DATA / "strata.parquet", index=False)
    full[["id", "title", "text"]].to_parquet(DATA / "to_classify.parquet", index=False)

    print(f"母集団（対象月のみ）: {len(pop):,} 件 / 媒体×月 {len(ok)} 層")
    print(f"判定用: {len(jud_out):,} 件, ラベル用: {len(lab_out):,} 件, 判定する合計: {len(full):,} 件")
    print(lab_out.groupby("source").size().rename("label_n").to_string())


if __name__ == "__main__":
    main()
