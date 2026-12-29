"""How well do GDP, energy, electricity and industrial output (all per capita, logged) track wellbeing?

Wellbeing measures (data/wellbeing/, Our World in Data grapher exports):
  life satisfaction   World Happiness Report Cantril ladder, 0-10 (2011-)
  literacy            adult literacy rate, % (OWID cross-country series, sparse years; mostly missing for rich countries)
  hours worked        average annual hours per worker (OWID compilation of PWT / Huberman-Minns / ILO)
  life expectancy     at birth, UN WPP

Statistics:
  level r             cross-country correlation with log X around 2019 (outcome window noted in WINDOWS)
  partial r | GDP     same, after partialling out log GDP per capita from both sides (non-GDP measures only)
  within r            correlation after removing country and year means (do changes move together?)
  within partial | GDP  same, also partialling out log GDP

Outputs: output/fig8_wellbeing_levels.png, output/wellbeing_correlations.csv
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_data import DATA, build_panel

OUT = Path(__file__).resolve().parent / "output"
BLUE, ORANGE, RED, SLATE = "#2c7bb6", "#e08214", "#d7191c", "#3d3d3d"

PROXIES = [("gdp", "GDP per capita\n(2021 PPP $)", SLATE),
           ("energy_pc", "Primary energy per capita\n(kWh)", ORANGE),
           ("elec_pc", "Electricity consumption\nper capita (kWh)", BLUE),
           ("industry_pc", "Industry value added per capita\n(2015 US$)", RED)]
OUTCOMES = [  # file, column, label, cross-section window (outcome averaged; proxies use 2019),
               # long-difference start and end windows (outcome and proxies averaged within each)
    ("happiness-cantril-ladder", "cantril_ladder_score", "Life satisfaction (0–10)", (2017, 2019),
     (2011, 2013), (2021, 2023)),
    ("cross-country-literacy-rates", "literacy_rate", "Adult literacy rate (%)", (2010, 2022),
     (2000, 2006), (2015, 2022)),
    ("annual-working-hours-per-worker", "working_hours_omm", "Annual hours per worker", (2015, 2019),
     (2000, 2004), (2015, 2019)),
    # averaged over 2017-19: UN WPP has the Central African Republic at 52 (2018), 32 (2019), 19 (2022)
    ("life-expectancy", "life_expectancy_0", "Life expectancy at birth (years)", (2017, 2019),
     (2000, 2004), (2015, 2019)),
]
LEVEL_YEAR = 2019


def load_outcomes():
    frames = []
    for f, col, *_ in OUTCOMES:
        d = pd.read_csv(DATA / "wellbeing" / f"{f}.csv")
        d = d[d.code.str.len() == 3].rename(columns={"code": "iso3"})
        frames.append(d[["iso3", "year", col]].set_index(["iso3", "year"]))
    return pd.concat(frames, axis=1).reset_index()


def resid(y, X):
    X = np.column_stack([np.ones(len(y))] + ([X] if X is not None else []))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def demean2(df, cols):
    """Remove country and year means (iterated, for unbalanced panels)."""
    d = df[cols].copy()
    for _ in range(20):
        d -= d.groupby(df.iso3).transform("mean")
        d -= d.groupby(df.year).transform("mean")
    return d


def long_diff(p, ocol, xcol, start, end):
    """Per country: change in outcome and in log proxy / log GDP between window means."""
    def win(a, b):
        w = p[p.year.between(a, b)]
        return w.groupby("iso3")[list(dict.fromkeys([ocol, xcol, "l_gdp_w"]))].mean()  # NaNs skipped
    s, e = win(*start), win(*end)
    d = (e - s).dropna()
    d["y"], d["x"], d["g"] = d[ocol], d[xcol], d["l_gdp_w"]
    return d


def main():
    p = build_panel()
    p = p.merge(load_outcomes(), on=["iso3", "year"], how="left")
    p = p[p.i_outlier.ne("Outlier") | p.i_outlier.isna()]
    p["l_gdp"] = np.log(p.gdp_lvl)          # levels: PPP
    p["l_gdp_w"] = np.log(p.gdp_pc)         # within-country: constant national prices
    for c, *_ in PROXIES[1:]:
        p[f"l_{c}"] = np.log(p[c].where(p[c] > 0))

    cs = p[p.year == LEVEL_YEAR].set_index("iso3")
    rows = []
    fig, axes = plt.subplots(len(OUTCOMES), len(PROXIES), figsize=(16, 15))
    for i, (_, ocol, olab, (y0, y1), start, end) in enumerate(OUTCOMES):
        outcome = p[p.year.between(y0, y1)].groupby("iso3")[ocol].mean()
        for j, (pc, plab, color) in enumerate(PROXIES):
            xcol = "l_gdp" if pc == "gdp" else f"l_{pc}"
            d = pd.DataFrame({"x": cs[xcol], "g": cs.l_gdp, "y": outcome}).dropna()
            r = np.corrcoef(d.x, d.y)[0, 1]
            pr = np.corrcoef(resid(d.x.values, d.g.values), resid(d.y.values, d.g.values))[0, 1] \
                if pc != "gdp" else np.nan

            # within-country: country + year fixed effects
            w = p[["iso3", "year", ocol, "l_gdp_w"] + ([] if pc == "gdp" else [xcol])].dropna()
            w = w[w.groupby("iso3").year.transform("size") >= 3]
            wx = "l_gdp_w" if pc == "gdp" else xcol
            dm = demean2(w, [ocol, wx] + ([] if pc == "gdp" else ["l_gdp_w"]))
            wr = np.corrcoef(dm[wx], dm[ocol])[0, 1]
            wpr = np.corrcoef(resid(dm[wx].values, dm.l_gdp_w.values),
                              resid(dm[ocol].values, dm.l_gdp_w.values))[0, 1] if pc != "gdp" else np.nan
            ld = long_diff(p, ocol, wx, start, end)
            lr = np.corrcoef(ld.x, ld.y)[0, 1]
            lpr = np.corrcoef(resid(ld.x.values, ld.g.values), resid(ld.y.values, ld.g.values))[0, 1] \
                if pc != "gdp" else np.nan
            rows.append(dict(outcome=olab, proxy=plab.replace("\n", " "), level_r=r, level_partial_r_given_gdp=pr,
                             level_n=len(d), longdiff_r=lr, longdiff_partial_r_given_gdp=lpr, longdiff_n=len(ld),
                             longdiff_windows=f"{start[0]}–{start[1]} to {end[0]}–{end[1]}",
                             within_r=wr, within_partial_r_given_gdp=wpr,
                             within_n=len(w), within_countries=w.iso3.nunique(),
                             within_years=f"{int(w.year.min())}–{int(w.year.max())}"))

            ax = axes[i, j]
            ax.scatter(d.x, d.y, s=14, color=color, alpha=0.7, edgecolor="none")
            lo, hi = d.x.min(), d.x.max()
            xs = np.linspace(lo, hi, 50)
            b = np.polyfit(d.x, d.y, 2)          # quadratic in logs to show curvature
            ax.plot(xs, np.polyval(b, xs), color=SLATE, lw=1.6, ls="--")
            txt = f"r = {r:.2f}" + ("" if pc == "gdp" else f"\npartial r | GDP = {pr:.2f}") + f"\nn = {len(d)}"
            ax.text(0.03 if i != 2 else 0.97, 0.97 if i != 2 else 0.97, txt, transform=ax.transAxes,
                    va="top", ha="left" if i != 2 else "right", fontsize=9.5,
                    bbox=dict(fc="white", ec="none", alpha=0.85))
            ticks = [t for t in [10, 100, 1e3, 1e4, 1e5, 1e6] if lo - 0.3 <= np.log(t) <= hi + 0.3]
            ax.set_xticks(np.log(ticks), [f"{t:,.0f}" if t < 1e3 else f"{t/1e3:,.0f}k" for t in ticks])
            ax.grid(axis="y", ls="--", alpha=0.4)
            if j == 0:
                ax.set_ylabel(olab, fontsize=12)
            if i == len(OUTCOMES) - 1:
                ax.set_xlabel(plab + " (log)", fontsize=12)
            if i == 0:
                ax.set_title(plab.split("\n")[0].replace(" per capita", ""), fontsize=13, fontweight="bold")
    fig.suptitle("Wellbeing vs. GDP and physical output measures across countries, c. 2019 "
                 "(dashed = quadratic fit in logs)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig8_wellbeing_levels.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "wellbeing_correlations.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 250)
    print(tab.round(2).to_string(index=False))


if __name__ == "__main__":
    main()


def summary_chart():
    """fig9: dot plot of correlations (levels and long differences, raw and partial on GDP)."""
    tab = pd.read_csv(OUT / "wellbeing_correlations.csv")
    outcomes = [o[2] for o in OUTCOMES]
    proxies = [(pl.replace("\n", " "), c, pl.split("\n")[0].replace(" per capita", "")) for _, pl, c in PROXIES]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
    panels = [("level_r", "Levels across countries, c. 2019"),
              ("level_partial_r_given_gdp", "Levels, partial r holding GDP fixed"),
              ("longdiff_r", "Long differences (changes, early 2000s to late 2010s)"),
              ("longdiff_partial_r_given_gdp", "Long differences, partial r holding GDP growth fixed")]
    ys = np.arange(len(outcomes))[::-1]
    for ax, (col, title) in zip(axes.flat, panels):
        for k, (pname, color, short) in enumerate(proxies):
            d = tab[tab.proxy == pname].set_index("outcome").reindex(outcomes)
            if d[col].isna().all():
                continue
            ax.scatter(d[col], ys + (1.5 - k) * 0.15, color=color, s=45, zorder=3, label=short)
        ax.axvline(0, color="grey", lw=1.2)
        ax.set_xlim(-0.5, 1.0)
        ax.set_yticks(ys, outcomes)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Correlation", fontsize=12)
        ax.grid(axis="x", ls="--", alpha=0.4)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=9.5, framealpha=0.9, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Correlation of wellbeing measures with GDP, energy, electricity and industrial output",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig9_wellbeing_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    summary_chart()
