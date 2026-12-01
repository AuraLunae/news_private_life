"""共通設定とヘルパー。"""
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("NEWS_ROOT", Path(__file__).resolve().parent))
DATA = ROOT / "data"
OUT = ROOT / "out"
for _d in (DATA, OUT):
    _d.mkdir(parents=True, exist_ok=True)

DB = DATA / "news.duckdb"
SCORES = OUT / "scores.jsonl"
LABELS = DATA / "labels.csv"
THRESHOLD_JSON = OUT / "threshold.json"

TEXT_MAX_CHARS = 700   # 判定に渡す本文の最大文字数
SEED = 20261201        # 抽出の乱数シード（再現用）
MIN_STRATUM = 100      # これ未満の媒体×月は分析から外す（月途中の端など）

# 操作的定義。ラベル付けとモデルへの指示の両方で同じ文面を使う。
DEFINITION = (
    'A "private-life news article" is an article whose MAIN subject is the private life of a '
    "celebrity or public figure (entertainers, athletes, politicians, royals, business leaders, etc.): "
    "romance, dating, marriage, divorce, children, pregnancy, family, personal health, or personal scandal.\n"
    "NOT private-life news: obituaries and funerals; professional activities (films, matches, speeches, deals); "
    "policy or statistics; weddings, engagements or family news of private individuals."
)


def read_jsonl(path):
    rows = []
    p = Path(path)
    if not p.exists():
        return rows
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # 途中で切れた最終行は無視
    return rows
