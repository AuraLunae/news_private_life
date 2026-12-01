"""記事を llama.cpp の /v1/systemone (Kev-4B) で判定し、out/scores.jsonl へ逐次保存する。

1リクエストに3問（private / topic / figure）をまとめて送る。
推定に使うのは private の noul 確率（出力では "p"）。topic / figure はセクション構成の
調整などの補助分析用に保存する。再開可能（記事IDで判定済みを飛ばす）。
注: 選択肢の順序が効くのは topic / figure のみ（--reverse-options）。private は選択肢なし。
"""
import argparse
import asyncio
import json
import os
import time

import duckdb
import httpx

from common import DATA, SCORES, TEXT_MAX_CHARS

PRIVATE_Q = (
    "Is this article mainly about the private personal life of a named public figure "
    "(celebrity, athlete, politician, royal, business leader), such as romance, marriage, "
    "divorce, children, pregnancy, family, personal health or a personal scandal? "
    "Answer no for obituaries, for their professional work, for policy or statistics, "
    "and for ordinary private individuals."
)

TOPIC = {
    "private_life": "personal life of a named public figure: romance, marriage, divorce, children, pregnancy, family, personal health, personal scandal",
    "professional": "work, performances, sports results, business or political activity of a named person or organisation",
    "policy_social": "government policy, laws, statistics, or social issues",
    "obituary": "the death or funeral of a person",
    "other": "anything else",
}

FIGURE = {
    "entertainer": "actor, singer, TV personality, influencer",
    "athlete": "sportsperson",
    "politician": "politician or government official",
    "royal": "member of a royal family",
    "business": "business leader",
    "none": "no named public figure; ordinary people or no person",
}


def build_questions(reverse: bool) -> dict:
    topic = dict(reversed(list(TOPIC.items()))) if reverse else TOPIC
    figure = dict(reversed(list(FIGURE.items()))) if reverse else FIGURE
    return {
        "private": {"type": "noul", "instructions": PRIVATE_Q},
        "topic": {"type": "choice", "instructions": "What is the main subject of this article?", "criteria": topic},
        "figure": {"type": "choice", "instructions": "What kind of public figure is the article mainly about?", "criteria": figure},
    }


def make_state(title, text, max_chars: int) -> str:
    return f"Title: {title or ''}\n\n{(text or '')[:max_chars]}"


async def classify(client, url, state, questions, retries=3):
    for attempt in range(retries):
        try:
            response = await client.post(url, json={"state": state, "questions": questions})
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError):
            if attempt == retries - 1:
                raise
            await asyncio.sleep(2**attempt)


def to_record(art_id, response, reverse):
    answers = response["answers"]
    p = answers["private"]["noul"]
    return {
        "id": art_id,
        "p": p,  # 05/06/07 が読む列（= private_p）
        "private_p": p,
        "topic": answers["topic"]["choice"],
        "topic_conf": answers["topic"].get("confidence"),
        "topic_probs": answers["topic"]["probabilities"],
        "figure": answers["figure"]["choice"],
        "figure_probs": answers["figure"]["probabilities"],
        "tokens": response.get("usage", {}).get("input_tokens"),
        "reverse": reverse,
    }


def load_rows(args):
    reader = "read_parquet" if args.input.endswith(".parquet") else "read_csv_auto"
    query = (
        f'SELECT CAST("{args.id_col}" AS VARCHAR), "{args.title_col}", "{args.text_col}" '
        f"FROM {reader}(?)"
    )
    return duckdb.connect().execute(query, [args.input]).fetchall()


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DATA / "to_classify.parquet"))
    parser.add_argument("--output", default=str(SCORES))
    parser.add_argument("--url", default="http://localhost:9931/v1/systemone")
    parser.add_argument("--id-col", default="id")
    parser.add_argument("--title-col", default="title")
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--max-chars", type=int, default=TEXT_MAX_CHARS)
    parser.add_argument("--concurrency", type=int, default=4, help="llama-server の -np と合わせる")
    parser.add_argument("--limit", type=int, default=0, help="先頭からN件だけ(試運転・速度測定用)")
    parser.add_argument("--reverse-options", action="store_true")
    args = parser.parse_args()

    done = set()
    if os.path.exists(args.output):
        with open(args.output, encoding="utf-8") as handle:
            for line in handle:
                try:
                    done.add(json.loads(line)["id"])
                except (ValueError, KeyError):
                    pass

    seen, rows = set(done), []
    for row in load_rows(args):  # 入力内のID重複も除く
        if row[0] not in seen:
            seen.add(row[0])
            rows.append(row)
    if args.limit:
        rows = rows[: args.limit]
    print(f"対象 {len(rows)} 件(判定済み {len(done)} 件は除外)")

    questions = build_questions(args.reverse_options)
    semaphore = asyncio.Semaphore(args.concurrency)
    ok = err = 0
    start = time.perf_counter()

    async with httpx.AsyncClient(timeout=120) as client:
        with open(args.output, "a", encoding="utf-8") as output, open(
            args.output + ".errors", "a", encoding="utf-8"
        ) as error_file:

            async def run(row):
                nonlocal ok, err
                art_id, title, text = row
                async with semaphore:
                    try:
                        response = await classify(client, args.url, make_state(title, text, args.max_chars), questions)
                        output.write(json.dumps(to_record(art_id, response, args.reverse_options), ensure_ascii=False) + "\n")
                        ok += 1
                    except Exception as exc:
                        error_file.write(json.dumps({"id": art_id, "error": repr(exc)}, ensure_ascii=False) + "\n")
                        err += 1

            for index in range(0, len(rows), 500):
                await asyncio.gather(*(run(row) for row in rows[index : index + 500]))
                output.flush()
                error_file.flush()
                elapsed = time.perf_counter() - start
                completed = ok + err
                print(f"{completed}/{len(rows)} 件  成功 {ok} / 失敗 {err}  {completed / elapsed:.1f} 件/秒")

    elapsed = time.perf_counter() - start
    print(f"完了: {ok} 件を {elapsed:.1f} 秒で処理({ok / max(elapsed, 1e-9):.2f} 件/秒)")


if __name__ == "__main__":
    asyncio.run(main())