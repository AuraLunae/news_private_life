"""月次・年次の私生活ニュース割合を推定する。

推定量（予測支援推論, PPI）:
    割合 = 判定標本での「モデルが陽性とした割合」 + δ
    δ    = 人手ラベル標本での平均(人手ラベル − モデル判定)    ※ rectifier
信頼区間は、判定標本の抽出誤差（有限母集団補正つき）と δ の誤差を合算して出す。
年次は、月の記事数 N を重みにした合算（δの誤差が共有される分も正しく扱う）。

仮定: 「モデルの誤り方」は rectifier のグループ内で時間的に一定。
      --rect-bin-years 5 にすると5年ごとに別の δ を使う（ラベルが十分あるとき）。
"""
import argparse
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import DATA, OUT, SCORES, THRESHOLD_JSON, read_jsonl  # noqa: E402

Z = 1.96


def gkey(source, yr, by):
    if by == 0:
        return source
    return source + "_" + ((yr // by) * by).astype(str)


def compute_deltas(lab, by):
    lab = lab.copy()
    lab["g"] = gkey(lab.source, lab.yr, by)
    lab["d"] = lab.y - lab.f
    rows = []
    for (g, src, yr), h in lab.groupby(["g", "source", "yr"]):
        rows.append(dict(g=g, N=h.N_h.iloc[0], n=len(h), dbar=h.d.mean(),
                         s2=h.d.var(ddof=1) if len(h) > 1 else 0.0))
    st = pd.DataFrame(rows)
    out = {}
    for g, s in st.groupby("g"):
        W = s.N.sum()
        out[g] = ((s.N * s.dbar).sum() / W, ((s.N ** 2) * s.s2 / s.n).sum() / W ** 2)
    return out


def combine(df, deltas):
    """df: 列 g, w, mean_f, var_mean を持つ層の集合 → 推定値と標準誤差。"""
    w = df.w.to_numpy(float)
    W = w.sum()
    base = (w * df.mean_f).sum() / W
    var_s = (w ** 2 * df.var_mean).sum() / W ** 2
    corr = var_d = 0.0
    for g, s in df.groupby("g"):
        if g not in deltas:
            raise KeyError(f"グループ {g} に人手ラベルがありません（--rect-bin-years を見直すかラベルを追加）")
        share = s.w.sum() / W
        d, v = deltas[g]
        corr += share * d
        var_d += share ** 2 * v
    return dict(naive=base, ppi=base + corr, se=np.sqrt(var_s + var_d), se_naive=np.sqrt(var_s))


def finish(res):
    res["ci_lo"] = res["ppi"] - Z * res["se"]
    res["ci_hi"] = res["ppi"] + Z * res["se"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--rect-bin-years", type=int, default=0)
    a = ap.parse_args()
    thr = a.threshold if a.threshold is not None else json.loads(THRESHOLD_JSON.read_text())["threshold"]

    sc = pd.DataFrame(read_jsonl(SCORES))[["id", "p"]].drop_duplicates("id")
    strata = pd.read_parquet(DATA / "strata.parquet")
    judge = pd.read_parquet(DATA / "judge_sample.parquet")[["id", "source", "ym", "yr"]]
    ls = pd.read_parquet(DATA / "label_sample.parquet")[["id", "source", "yr", "N_h"]]
    lab = pd.read_csv(DATA / "labels.csv").dropna(subset=["label"]).rename(columns={"label": "y"})

    j = judge.merge(sc, on="id", how="left")
    miss = j.p.isna().mean()
    if miss > 0:
        print(f"警告: 判定標本の {miss:.2%} にスコアがありません（除外して計算）。")
    j = j.dropna(subset=["p"])
    j["f"] = (j.p >= thr).astype(int)

    lab = ls.merge(lab, on="id").merge(sc, on="id")
    lab["f"] = (lab.p >= thr).astype(int)
    deltas = compute_deltas(lab, a.rect_bin_years)
    print(f"閾値 {thr} / ラベル {len(lab)} 件 / rectifier: " +
          ", ".join(f"{g}: δ={d:+.4f} (se {np.sqrt(v):.4f})" for g, (d, v) in deltas.items()))

    # 判定標本の層（媒体×月）統計
    g = j.groupby(["source", "ym"]).f.agg(n="size", mean_f="mean", s2=lambda x: x.var(ddof=1)).reset_index()
    g["s2"] = g.s2.fillna(0.0)
    g = g.merge(strata[["source", "ym", "N"]], on=["source", "ym"])
    g["var_mean"] = g.s2 / g.n * (1 - g.n / g.N)
    g["yr"] = g.ym.dt.year
    g["g"] = gkey(g.source, g.yr, a.rect_bin_years)

    # 月次（各層で w=1）
    mrows = []
    for r in g.itertuples():
        one = pd.DataFrame([dict(g=r.g, w=1.0, mean_f=r.mean_f, var_mean=r.var_mean)])
        mrows.append(dict(source=r.source, ym=r.ym, N=r.N, n=r.n, **finish(combine(one, deltas))))
    monthly = pd.DataFrame(mrows)

    # 年次（月の記事数Nで重み付け）
    yrows = []
    for (src, yr), s in g.groupby(["source", "yr"]):
        d = s.assign(w=s.N.astype(float))
        yrows.append(dict(source=src, yr=yr, months=len(s), N=int(s.N.sum()), n=int(s.n.sum()),
                          **finish(combine(d, deltas))))
    annual = pd.DataFrame(yrows)

    for df in (monthly, annual):
        for c in ("ppi", "ci_lo", "ci_hi"):
            df[c + "_clip"] = df[c].clip(0, 1)
    monthly.to_csv(OUT / "monthly.csv", index=False)
    annual.to_csv(OUT / "annual.csv", index=False)
    print("\n年次（%）:")
    show = annual.assign(**{c: annual[c] * 100 for c in ("naive", "ppi", "ci_lo", "ci_hi")})
    print(show[["source", "yr", "months", "n", "naive", "ppi", "ci_lo", "ci_hi"]].round(2).to_string(index=False))

    # 図
    srcs = sorted(monthly.source.unique())
    fig, axes = plt.subplots(len(srcs), 1, figsize=(10, 3.6 * len(srcs)), squeeze=False)
    for ax, src in zip(axes[:, 0], srcs):
        m = monthly[monthly.source == src].sort_values("ym")
        ax.fill_between(m.ym, m.ci_lo_clip * 100, m.ci_hi_clip * 100, alpha=0.25, label="95% CI (PPI)")
        ax.plot(m.ym, m.ppi_clip * 100, lw=0.8, label="PPI estimate")
        ax.plot(m.ym, m.ppi_clip.rolling(12, center=True, min_periods=6).mean() * 100, lw=2, label="12-mo moving avg")
        ax.plot(m.ym, m.naive * 100, ls="--", lw=0.8, color="gray", label="uncorrected model rate")
        ax.set_title(f"{src.upper()}: share of private-life news (%)")
        ax.set_ylabel("%")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "monthly_share.png", dpi=150)
    print(f"\n保存: {OUT/'monthly.csv'}, {OUT/'annual.csv'}, {OUT/'monthly_share.png'}")


if __name__ == "__main__":
    main()
