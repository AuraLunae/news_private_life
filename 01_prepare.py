"""NYT(CSV)とBBC(Parquet)を読み、重複除去済みの共通テーブル `articles` をDuckDBに作る。

分母の規則（ここで固定する）:
  - NYT: news_desk=Classified と type_of_material=Paid Death Notice を除外
  - タイトルが空の行、日付が解釈できない行、ID が無い行を除外
  - 同一IDは本文が最長の行を1件だけ残す
  - 通常の訃報記事は分母に残す（モデルが「私生活ではない」と判定する想定）
"""
import argparse
import glob
import sys

import duckdb

from common import DB, TEXT_MAX_CHARS

# NYTのheadline列は '{"main": "...", ...}' 形式の文字列のことが多い
_PAT = r"""["']main["']\s*:\s*(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)')""".replace("'", "''")


BBC_COLS = ["link", "title", "published_date", "description", "content", "section"]


def rx(col, g):
    return f"regexp_extract({col}, '{_PAT}', {g})"


def colset(con, table):
    return {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}


def build_nyt(con, csv_path):
    p = csv_path.replace("'", "''")
    con.execute(
        f"CREATE OR REPLACE TABLE nyt_raw AS SELECT * FROM read_csv('{p}', "
        "all_varchar=true, header=true, ignore_errors=true, parallel=false)"
    )
    c = colset(con, "nyt_raw")
    idcol = next((x for x in ("_id", "uri", "id", "web_url") if x in c), None)
    if idcol is None or "pub_date" not in c:
        sys.exit(f"NYTの列が想定と違います。実際の列: {sorted(c)}")

    def C(n):
        return f'"{n}"' if n in c else "NULL"

    parts = []
    if "headline" in c:
        parts += [f"nullif(trim({rx('headline', 1)}), '')", f"nullif(trim({rx('headline', 2)}), '')"]
    for n in ("abstract", "snippet", "lead_paragraph"):
        if n in c:
            parts.append(f"nullif(trim({C(n)}), '')")
    title = "coalesce(" + ", ".join(parts) + ")"
    text = (
        "left(concat_ws(' ', nullif(trim({a}), ''), "
        "CASE WHEN trim({s}) IS DISTINCT FROM trim({a}) THEN nullif(trim({s}), '') END, "
        "nullif(trim({l}), '')), {m})"
    ).format(a=C("abstract"), s=C("snippet"), l=C("lead_paragraph"), m=TEXT_MAX_CHARS)
    section = f"coalesce(nullif({C('section_name')}, ''), nullif({C('news_desk')}, ''))"
    where = (
        f"coalesce({C('news_desk')}, '') <> 'Classified' "
        f"AND coalesce({C('type_of_material')}, '') <> 'Paid Death Notice'"
    )
    con.execute(
        f"""CREATE OR REPLACE TABLE nyt_std AS
        SELECT 'nyt:' || {C(idcol)} AS id, 'nyt' AS source,
               try_cast(substr({C('pub_date')}, 1, 10) AS DATE) AS pub_date,
               {title} AS title, {text} AS text, {section} AS section, {C('keywords')} AS keywords
        FROM nyt_raw WHERE {where}"""
    )


def build_bbc(con, bbc_dir):
    if bbc_dir is None:
        from huggingface_hub import snapshot_download
        bbc_dir = snapshot_download(
            repo_id="RealTimeData/bbc_news_alltime", repo_type="dataset", allow_patterns=["*.parquet"]
        )
    files = glob.glob(f"{bbc_dir}/**/*.parquet", recursive=True)
    if not files:
        sys.exit(f"BBCのParquetが見つかりません: {bbc_dir}")
    # 月ごとにスキーマが違う列（authors 等）があるため、必要な列だけ文字列で読み込む
    con.execute(
        "CREATE OR REPLACE TABLE bbc_raw (link VARCHAR, title VARCHAR, published_date VARCHAR, "
        "description VARCHAR, content VARCHAR, section VARCHAR)"
    )
    for f in sorted(files):
        fe = f.replace("'", "''")
        have = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{fe}')").fetchall()}
        sel = ", ".join(f'CAST("{c}" AS VARCHAR)' if c in have else "NULL" for c in BBC_COLS)
        con.execute(f"INSERT INTO bbc_raw SELECT {sel} FROM read_parquet('{fe}')")
    print(f"BBC: {len(files)} ファイル, {con.execute('SELECT count(*) FROM bbc_raw').fetchone()[0]:,} 行を読み込み")
    c = colset(con, "bbc_raw")

    def C(n):
        return f'"{n}"' if n in c else "NULL"

    con.execute(
        f"""CREATE OR REPLACE TABLE bbc_std AS
        SELECT 'bbc:' || nullif(trim({C('link')}), '') AS id, 'bbc' AS source,
               try_cast(substr(cast({C('published_date')} AS VARCHAR), 1, 10) AS DATE) AS pub_date,
               nullif(trim({C('title')}), '') AS title,
               left(concat_ws(' ', nullif(trim({C('description')}), ''), nullif(trim({C('content')}), '')), {TEXT_MAX_CHARS}) AS text,
               nullif({C('section')}, '') AS section, NULL AS keywords
        FROM bbc_raw"""
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nyt-csv", default=None, help="nyt-metadata.csv のパス")
    ap.add_argument("--skip-nyt", action="store_true", help="作成済みの nyt_std を再利用（NYTの再読込を省く）")
    ap.add_argument("--bbc-dir", default=None, help="BBCのParquetがあるフォルダ（省略時はHugging Faceから取得）")
    a = ap.parse_args()

    con = duckdb.connect(str(DB))
    if not a.skip_nyt:
        if not a.nyt_csv:
            ap.error("--nyt-csv が必要です（作成済みなら --skip-nyt）")
        build_nyt(con, a.nyt_csv)
    build_bbc(con, a.bbc_dir)

    con.execute(
        """CREATE OR REPLACE TABLE articles AS
        SELECT * EXCLUDE (rn), CAST(date_trunc('month', pub_date) AS DATE) AS ym, year(pub_date) AS yr
        FROM (
          SELECT *, row_number() OVER (PARTITION BY id ORDER BY length(coalesce(text, '')) DESC, pub_date DESC) AS rn
          FROM (SELECT * FROM nyt_std UNION ALL SELECT * FROM bbc_std)
          WHERE id IS NOT NULL AND pub_date IS NOT NULL AND title IS NOT NULL
        ) WHERE rn = 1"""
    )

    print("== 件数（フィルタ後の行 / 重複除去後のユニーク記事）==")
    for src, tbl in (("nyt", "nyt_std"), ("bbc", "bbc_std")):
        raw = con.execute(
            f"SELECT count(*) FROM {tbl} WHERE id IS NOT NULL AND pub_date IS NOT NULL AND title IS NOT NULL"
        ).fetchone()[0]
        uni = con.execute("SELECT count(*) FROM articles WHERE source = ?", [src]).fetchone()[0]
        print(f"{src}: {raw:,} -> {uni:,}（重複 {raw - uni:,}）")
    print("\n== 年別の本文欠損率 ==")
    print(
        con.execute(
            """SELECT source, yr, count(*) AS n, round(100.0 * avg(CASE WHEN coalesce(text, '') = '' THEN 1 ELSE 0 END), 1) AS empty_text_pct
               FROM articles GROUP BY 1, 2 ORDER BY 1, 2"""
        ).df().to_string(index=False)
    )


if __name__ == "__main__":
    main()