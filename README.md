# 有名人の私生活ニュース割合（NYT・BBC）— 層化サンプリング＋PPI補正版

全件判定をやめ、**媒体×月の層化無作為抽出 → LLM判定 → 人手ラベルで補正（PPI）** で割合と信頼区間を出します。

## 手順

```bash
uv sync   # 依存関係を .venv に入れる（pyproject.toml）

# 0) llama.cpp を並列で起動（-c は全スロット合計。1スロット4096トークン想定）
#    llama-server -m Kev-4B-Q4_K_M.gguf -ngl 99 -c 16384 -np 4 --port 9931

uv run 01_prepare.py --nyt-csv /path/nyt-metadata.csv [--bbc-dir /path/bbc_parquet]  # 重複除去・分母の固定
uv run 02_sample.py --n-per-month 200 --n-label 400      # 層化抽出
uv run 03_classify.py --limit 100                        # 試運転（接続とスコアを確認）
uv run 03_classify.py                                    # 本番（中断しても同じコマンドで再開）
uv run 04_label.py                                       # 人手ラベル付け（ブラインド）。03の後でも前でも可
uv run 05_evaluate.py                                    # AUROC・閾値決定（out/threshold.json）
uv run 06_estimate.py                                    # 月次・年次の推定 → out/monthly.csv, annual.csv, monthly_share.png
uv run 07_validate_keywords.py                           # NYTキーワードによる独立検証
```

## 設計の要点

| 論点 | 対応 |
|---|---|
| 記事ID重複 | `01` で同一IDを1件に（本文最長の行を残す）。件数を前後で表示 |
| 分母の規則 | `01` の docstring に固定（Classified・有料訃報を除外、通常の訃報は残す）。ラベル付け前に変えること |
| キーワード取りこぼし | 事前絞り込みを廃止。全記事から抽出するので再現率の問題が出ない |
| ラベル標本の層化 | 媒体間は均等、媒体内は年の規模に比例（各年の下限あり）。重み `w=N_h/n_h` で評価 |
| 閾値・モデルの誤り | `06` が PPI で補正。誤差は判定標本の抽出誤差＋ラベル由来の δ の誤差を合算 |
| 順序バイアス | 推定に使う private は選択肢なしの noul 確率なので順序の影響を受けない（topic/figure のみ `--reverse-options` あり） |
| 欠けた月 | 件数 `MIN_STRATUM`（100）未満の媒体×月は除外（月途中の端など）。`02` が表示 |

## 必ず確認してほしい点

1. `03_classify.py` は共有いただいた `/v1/systemone` 形式に合わせてあります（3問を1リクエスト、推定には private の noul 確率 `p` を使用）。まず `--limit 100` で動作確認を。
2. `01_prepare.py` のNYT列名（`_id`, `headline`, `abstract`, `snippet`, `lead_paragraph`, `news_desk`, `type_of_material`, `section_name`, `keywords`）は想定です。違えば列一覧を出して止まります。
3. **有病率が低い（数%〜十数%）ので、陽性ラベルが少なくなります。** `05` が陽性20件未満で警告します。`06` の信頼区間が広ければ `--n-label` を増やしてください（1媒体あたり 200件 → 400件など）。
4. rectifier δ は「モデルの誤り方が媒体内で時間的に一定」という仮定です。`05` の5年区分別AUROCが大きくばらつくなら、`06_estimate.py --rect-bin-years 5` を使います。
5. 閾値は同じラベルで決めて同じラベルで δ を出すので、ごくわずかに楽観的です（PPIが偏りを打ち消すため実害は小さい）。

## 所要時間の目安

判定対象は約 `媒体×月の層数 × 200` 件。NYT約300か月＋BBC約100か月なら約8万件。1.78件/秒なら約12時間、`-np 4` の並列で数時間になるはずです（要実測）。