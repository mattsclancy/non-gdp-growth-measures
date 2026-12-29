"""Does the GDP-proxy relationship change with income level?

For each band of GDP per capita (PWT cgdpo/pop, 2021 PPP $, measured at the start of the period) estimate:
  - cross-country level elasticity: slope of log X on log GDP pc, pooling 1990-2019, year-demeaned
  - within-country level elasticity: same slope after demeaning by country x band (over time, within a country)
  - 10-year growth slope / correlation: 10-yr CAGR of X on 10-yr CAGR of GDP pc (windows starting every 5 years)
  - annual growth slope / correlation: growth winsorised at +/-30%
95% intervals from a country-cluster bootstrap. PWT price-level outliers are dropped.

Outputs: output/fig7_nonlinearity.png, output/nonlinearity.csv
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_data import build_panel

OUT = Path(__file__).resolve().parent / "output"
BLUE, ORANGE, RED, SLATE = "#2c7bb6", "#e08214", "#d7191c", "#3d3d3d"
SERIES = [("energy_pc", "Primary energy"), ("elec_pc", "Electricity consumption"),
          ("industry_pc", "Industry value added")]
BANDS = [0, 2500, 5000, 10000, 20000, 40000, np.inf]
BAND_LABELS = ["<2.5k", "2.5–5k", "5–10k", "10–20k", "20–40k", ">40k"]
N_BOOT = 300
RNG = np.random.default_rng(0)


def slope_corr(x, y):
    if len(x) < 15:
        return np.nan, np.nan
    x, y = x - x.mean(), y - y.mean()
    return (x * y).sum() / (x * x).sum(), np.corrcoef(x, y)[0, 1]


def prep(p, col):
    """Return dict of datasets (one row per obs, with iso3 and band) for each measure."""
    d = p[["iso3", "year", "gdp_pc", "gdp_lvl", col, "i_outlier"]].copy()
    d = d[(d.i_outlier != "Outlier") & (d[col] > 0) & (d.gdp_lvl > 0)]
    d["band"] = pd.cut(d.gdp_lvl, BANDS, labels=BAND_LABELS)
    out = {}

    lv = d[d.year.between(1990, 2019)].dropna(subset=[col, "gdp_lvl"]).copy()
    lv["x"], lv["y"] = np.log(lv.gdp_lvl), np.log(lv[col])
    lv[["x", "y"]] -= lv.groupby(["band", "year"], observed=True)[["x", "y"]].transform("mean")
    out["Levels, across countries"] = lv

    wi = d.dropna(subset=[col, "gdp_pc"]).copy()
    wi["x"], wi["y"] = np.log(wi.gdp_pc), np.log(wi[col])   # constant-price GDP for over-time variation
    wi[["x", "y"]] -= wi.groupby(["iso3", "band"], observed=True)[["x", "y"]].transform("mean")
    wi = wi[wi.groupby(["iso3", "band"], observed=True).year.transform("size") >= 5]
    out["Levels, within country over time"] = wi

    idx = d.set_index(["iso3", "year"])
    nxt = idx.reindex(pd.MultiIndex.from_arrays([d.iso3, d.year + 10]))
    w = d.assign(x=((nxt.gdp_pc.to_numpy() / d.gdp_pc) ** 0.1 - 1) * 100,
                 y=((nxt[col].to_numpy() / d[col]) ** 0.1 - 1) * 100)
    out["10-year growth"] = w[(w.year % 5 == 0)].dropna(subset=["x", "y"])

    prv = idx.reindex(pd.MultiIndex.from_arrays([d.iso3, d.year - 1]))
    a = d.assign(x=(d.gdp_pc / prv.gdp_pc.to_numpy() - 1) * 100,
                 y=(d[col] / prv[col].to_numpy() - 1) * 100,
                 band=pd.cut(prv.gdp_lvl.to_numpy(), BANDS, labels=BAND_LABELS))  # band at start of year
    a = a.dropna(subset=["x", "y", "band"])
    a[["x", "y"]] = a[["x", "y"]].clip(-30, 30)
    out["Annual growth"] = a
    return out


def estimate(df):
    rows = []
    for band, g in df.groupby("band", observed=True):
        b, r = slope_corr(g.x.to_numpy(), g.y.to_numpy())
        groups = {k: v[["x", "y"]].to_numpy() for k, v in g.groupby("iso3")}
        keys = list(groups)
        boots = []
        for _ in range(N_BOOT):
            draw = np.concatenate([groups[k] for k in RNG.choice(keys, len(keys))])
            boots.append(slope_corr(draw[:, 0], draw[:, 1]))
        boots = np.array(boots)
        rows.append(dict(band=band, slope=b, slope_lo=np.nanpercentile(boots[:, 0], 2.5),
                         slope_hi=np.nanpercentile(boots[:, 0], 97.5), corr=r,
                         corr_lo=np.nanpercentile(boots[:, 1], 2.5), corr_hi=np.nanpercentile(boots[:, 1], 97.5),
                         n=len(g), countries=len(keys)))
    return pd.DataFrame(rows)


def main():
    p = build_panel()
    p = p[p.year <= 2024]
    res = []
    for col, label in SERIES:
        for measure, df in prep(p, col).items():
            res.append(estimate(df).assign(series=label, measure=measure))
    res = pd.concat(res)
    res.to_csv(OUT / "nonlinearity.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 220)
    print(res[["series", "measure", "band", "slope", "slope_lo", "slope_hi", "corr", "n", "countries"]]
          .round(2).to_string(index=False))

    measures = [("Levels, across countries", SLATE), ("Levels, within country over time", BLUE),
                ("10-year growth", ORANGE), ("Annual growth", RED)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True)
    xs = np.arange(len(BAND_LABELS))
    for j, (_, label) in enumerate(SERIES):
        for row, (stat, ylab) in enumerate([("slope", "Elasticity / slope on GDP"),
                                            ("corr", "Correlation with GDP")]):
            ax = axes[row, j]
            for k, (m, color) in enumerate(measures):
                d = res[(res.series == label) & (res.measure == m)].set_index("band").reindex(BAND_LABELS)
                off = (k - 1.5) * 0.12
                ax.errorbar(xs + off, d[stat], yerr=[d[stat] - d[f"{stat}_lo"], d[f"{stat}_hi"] - d[stat]],
                            color=color, lw=2.2, marker="o", ms=4, capsize=2, elinewidth=1,
                            label=m if (row == 0 and j == 0) else None)
            ax.axhline(1 if stat == "slope" else 0, color="grey", lw=1.2, ls="--", alpha=0.6)
            if stat == "slope":
                ax.set_ylim(-0.6, 2.6)
                ax.set_title(label, fontsize=13, fontweight="bold")
            else:
                ax.set_ylim(-0.2, 1.0)
            ax.set_xticks(xs, BAND_LABELS)
            if j == 0:
                ax.set_ylabel(ylab, fontsize=12)
            if row == 1:
                ax.set_xlabel("GDP per capita band (2021 PPP $)", fontsize=12)
            ax.grid(axis="y", ls="--", alpha=0.4)
    axes[0, 0].legend(fontsize=9.5, framealpha=0.9, loc="upper left")
    fig.suptitle("How tightly each measure tracks GDP, by income level (95% country-cluster bootstrap intervals)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig7_nonlinearity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
