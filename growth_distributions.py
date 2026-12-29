"""Distributions of per capita growth in GDP, primary energy, electricity and industrial value added,
for all country-years and for countries far from the frontier.

"Far from the frontier" follows the catch-up-growth-rates project: GDP per capita (PWT cgdpo/pop) below
1/1.02^100 = 13.8% of the US in the year a growth period starts, i.e. at least 100 years behind at
2.0%/yr frontier growth. The cutoff is always defined on GDP, for every series.

Outputs (output/):
  fig4_annual_hist.png       annual growth histograms, all vs far-from-frontier
  fig5_decade_hist.png       10-year CAGR histograms, all vs far-from-frontier
  fig6_exceedance.png        share of country-years / windows above each growth rate (log scale)
  percentiles.csv            percentiles and tail shares by series, sample and horizon
  top_annual.csv             fastest country-years for each series
  top_decade.csv             fastest 10-year window per country, for each series
"""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from load_data import CUTOFF, FRONTIER_G, YEARS_BEHIND, build_panel

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, RED, SLATE = "#2c7bb6", "#e08214", "#d7191c", "#3d3d3d"
SERIES = [  # column, label, colour in the multi-series chart
    ("gdp_pc", "GDP", SLATE),
    ("energy_pc", "Primary energy", ORANGE),
    ("elec_pc", "Electricity consumption", BLUE),
    ("industry_pc", "Industry value added", RED),
]
PCTS = [50, 75, 90, 95, 99]
FAST_ANNUAL = 0.30
CENTURY_IN_DECADE = (1 + FRONTIER_G) ** (YEARS_BEHIND / 10) - 1   # 21.9%: a century of frontier growth in 10 years
H = 10


def annual(p, col):
    d = p[["iso3", "country", "year", col, "rel_us_lag"]].copy()
    g = d.groupby("iso3")
    prev, gap = g[col].shift(), d.year - g.year.shift()
    d["g"] = (d[col] / prev.where(prev > 0) - 1).where(gap == 1)
    prior_max = g[col].transform(lambda s: s.cummax().shift())
    d["new_high"] = prev >= prior_max * 0.999
    d["far"] = d.rel_us_lag < CUTOFF
    return d.dropna(subset=["g"])


def windows(p, col, h=H):
    d = p[["iso3", "country", "year", col, "rel_us"]].dropna(subset=[col]).copy()
    d = d[d[col] > 0]
    end = d.set_index(["iso3", "year"])[col]
    key = pd.MultiIndex.from_arrays([d.iso3, d.year + h])
    d["end_val"] = end.reindex(key).to_numpy()
    d["cagr"] = (d.end_val / d[col]) ** (1 / h) - 1
    d["far"] = d.rel_us < CUTOFF
    return d.dropna(subset=["cagr"]).rename(columns={"year": "start"})


def summarise(s, threshold):
    q = s.quantile([p / 100 for p in PCTS])
    return {**{f"p{p}": v for p, v in zip(PCTS, q)},
            "share_above_threshold": (s >= threshold).mean(), "n_above_threshold": int((s >= threshold).sum()),
            "max": s.max(), "n": len(s)}


def hist_grid(data, value, lo, hi, step, xlabel, title, fname, threshold, thr_label):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    bins = np.arange(lo, hi + step / 2, step)
    for ax, (col, label, _) in zip(axes.flat, SERIES):
        d = data[col]
        for sub, color, kind, name in [(d, BLUE, "bar", "All countries"),
                                       (d[d.far], ORANGE, "step", f"≥{YEARS_BEHIND} years behind US")]:
            v = sub[value].clip(lo, hi - 1e-9)
            ax.hist(v, bins=bins, density=True, histtype="stepfilled" if kind == "bar" else "step",
                    color=color, alpha=0.55 if kind == "bar" else 1, lw=2.2,
                    label=f"{name} (n={len(sub):,}; p99={sub[value].quantile(.99):.1%}; "
                          f"≥{threshold:.0%}: {(sub[value] >= threshold).mean():.1%})")
        ax.axvline(threshold, color=SLATE, lw=1.2, ls="--", alpha=0.7)
        ax.text(threshold, ax.get_ylim()[1] * 0.6, f"{thr_label} ", fontsize=9, color=SLATE, ha="right")
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1, decimals=0))
        ax.set_title(label, fontsize=13, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.legend(fontsize=9.5, framealpha=0.9, loc="upper left")
        ax.grid(axis="y", ls="--", alpha=0.4)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = build_panel()
    p = p[(p.iso3 != "USA") & (p.year <= 2024)]

    ann = {col: annual(p, col) for col, *_ in SERIES}
    win = {col: windows(p, col) for col, *_ in SERIES}

    # common sample: country-years / windows where all four series exist
    def common(dct, keys):
        idx = None
        for d in dct.values():
            k = pd.MultiIndex.from_frame(d[keys])
            idx = k if idx is None else idx.intersection(k)
        return {c: d[pd.MultiIndex.from_frame(d[keys]).isin(idx)] for c, d in dct.items()}
    ann_c, win_c = common(ann, ["iso3", "year"]), common(win, ["iso3", "start"])

    # ---- percentile table ----
    rows = []
    for horizon, dct, dct_c, val, thr in [("annual", ann, ann_c, "g", FAST_ANNUAL),
                                          ("10yr_cagr", win, win_c, "cagr", CENTURY_IN_DECADE)]:
        for col, label, _ in SERIES:
            samples = {"all": dct[col], "far": dct[col][dct[col].far],
                       "common_all": dct_c[col], "common_far": dct_c[col][dct_c[col].far]}
            if horizon == "annual":
                samples["far_new_highs"] = dct[col][dct[col].far & dct[col].new_high]
            for sname, d in samples.items():
                rows.append({"series": label, "horizon": horizon, "sample": sname,
                             "threshold": thr, "countries": d.iso3.nunique(),
                             "years": f"{int((d.year if 'year' in d else d.start).min())}–"
                                      f"{int((d.year if 'year' in d else d.start).max())}",
                             **summarise(d[val], thr)})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "percentiles.csv", index=False, float_format="%.4f")
    show = tab.copy()
    for c in [f"p{q}" for q in PCTS] + ["share_above_threshold", "max"]:
        show[c] = (show[c] * 100).round(1)
    pd.set_option("display.width", 250)
    print(show.drop(columns=["threshold"]).to_string(index=False))

    # ---- top episodes ----
    tops = []
    for col, label, _ in SERIES:
        d = ann[col].nlargest(15, "g").assign(series=label)
        tops.append(d[["series", "country", "year", "g", "far", "new_high"]])
    top_a = pd.concat(tops)
    top_a.to_csv(OUT / "top_annual.csv", index=False, float_format="%.4f")
    tops = []
    for col, label, _ in SERIES:
        d = win[col].sort_values("cagr", ascending=False).drop_duplicates("iso3").head(12)
        d = d.assign(series=label, end=d.start + H, rel_us_start=d.rel_us)
        tops.append(d[["series", "country", "start", "end", "cagr", "rel_us_start", "far"]])
    top_d = pd.concat(tops)
    top_d.to_csv(OUT / "top_decade.csv", index=False, float_format="%.4f")
    print("\nTop annual:\n", top_a.groupby("series").head(8).round(3).to_string(index=False))
    print("\nTop 10-yr (best window per country):\n", top_d.groupby("series").head(8).round(3).to_string(index=False))

    # ---- histograms ----
    hist_grid(ann, "g", -0.30, 0.50, 0.02, "Annual growth per capita (tails pooled at −30% and +50%)",
              "Annual per capita growth: all country-years vs. countries far from the frontier",
              "fig4_annual_hist.png", FAST_ANNUAL, "30%")
    hist_grid(win, "cagr", -0.10, 0.25, 0.01, "10-year compound annual growth per capita (tails pooled)",
              "10-year per capita growth (overlapping windows): all vs. far from the frontier",
              "fig5_decade_hist.png", CENTURY_IN_DECADE, "century in a decade (21.9%)")

    # ---- exceedance curves ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, dct, val, xs, thr, xl, tl in [
        (axes[0], ann, "g", np.linspace(0, 0.6, 121), FAST_ANNUAL, "Annual growth per capita", "Annual"),
        (axes[1], win, "cagr", np.linspace(0, 0.3, 121), CENTURY_IN_DECADE, "10-year CAGR per capita",
         "10-year windows")]:
        for col, label, color in SERIES:
            for sub, ls, suffix in [(dct[col], "-", ""), (dct[col][dct[col].far], "--", "")]:
                v = np.sort(sub[val].to_numpy())
                share = 1 - np.searchsorted(v, xs, side="left") / len(v)
                share[share == 0] = np.nan
                ax.plot(xs, share, color=color, lw=2.2, ls=ls,
                        label=label if ls == "-" else None)
        ax.plot([], [], color="#999999", ls="-", lw=2.2, label="Solid: all countries")
        ax.plot([], [], color="#999999", ls="--", lw=2.2, label=f"Dashed: ≥{YEARS_BEHIND} years behind US")
        ax.axvline(thr, color="grey", lw=1.4, ls=":", alpha=0.8)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _: f"{y * 100:g}%"))
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1, decimals=0))
        ax.set_xlabel(xl, fontsize=12)
        ax.set_ylabel("Share at or above this growth rate (log scale)", fontsize=12)
        ax.set_title(tl, fontsize=13, fontweight="bold")
        ax.grid(axis="y", ls="--", alpha=0.4, which="both")
        ax.legend(fontsize=9.5, framealpha=0.9, loc="upper right")
    fig.suptitle("How often does per capita growth exceed a given rate?", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_exceedance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
