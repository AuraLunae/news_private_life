"""NYTの件名キーワード（独立情報）で、LLMベースの推移を検証する。
  1) NYT全記事での「キーワード付与率」の年次推移を DuckDB で数える（全件・安価）
  2) PPI年次推定との相関を見る
  3) 判定標本内で、キーワード有無とモデル判定のクロス集計を見る
キーワードはNYTの付与方針の変化に影響されるため「完全な正解」ではなく整合性チェック。
"""
import argparse
import json

import duckdb
import pandas as pd

from common import DATA, DB, OUT, SCORES, THRESHOLD_JSON, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default=r"celebrit|divorce|paparazzi|adultery|pregnan",
                    help="keywords列（小文字化）に対する正規表現")
    a = ap.parse_args()

    con = duckdb.connect(str(DB), read_only=True)
    tag = con.execute(
        """SELECT yr, count(*) AS n, avg(CASE WHEN regexp_matches(lower(coalesce(keywords, '')), ?) THEN 1.0 ELSE 0 END) AS tag_share
           FROM articles WHERE source = 'nyt' GROUP BY yr ORDER BY yr""", [a.pattern]).df()
    ann = pd.read_csv(OUT / "annual.csv")
    ann = ann[ann.source == "nyt"][["yr", "ppi", "naive"]]
    m = tag.merge(ann, on="yr")
    print("年次の比較（NYT）:\n", m.round(4).to_string(index=False))
    print(f"\nPearson  tag vs PPI: {m.tag_share.corr(m.ppi):.3f}")
    print(f"Spearman tag vs PPI: {m.tag_share.corr(m.ppi, method='spearman'):.3f}")

    thr = json.loads(THRESHOLD_JSON.read_text())["threshold"]
    sc = pd.DataFrame(read_jsonl(SCORES))[["id", "p"]].drop_duplicates("id")
    j = pd.read_parquet(DATA / "judge_sample.parquet")
    j = j[j.source == "nyt"].merge(sc, on="id")
    j["tag"] = j.keywords.fillna("").str.lower().str.contains(a.pattern, regex=True)
    j["model_pos"] = j.p >= thr
    print("\n判定標本内のクロス集計（行=キーワード有無, 列=モデル陽性）:")
    print(pd.crosstab(j.tag, j.model_pos, margins=True))
    print("\n※ キーワードなし かつ モデル陽性 は誤判定または、タグが付かない私生活記事。数件を目視で確認すると良い。")


if __name__ == "__main__":
    main()
