"""Wellbeing vs GDP / energy / electricity / industry among rich countries only.

Rich = GDP per capita (PWT cgdpo/pop, 2021 PPP $) >= RICH_CUTOFF in 2019. Literacy is dropped (saturated).
Reported with and without Gulf oil exporters, whose energy use per capita is an outlier for their income,
and also without Ireland, Singapore and Hong Kong, where GDP per capita overstates residents' income.

Statistics (95% intervals from 2,000 country bootstrap draws):
  level r / partial r | log GDP           cross-section c. 2019
  long-diff r / partial r | GDP growth    change early 2000s -> late 2010s (life sat: 2011-13 -> 2021-23)
  long-diff partial r | GDP growth, starting outcome, starting log GDP   (controls for catch-up)
  long-run long-diff (energy, industry, GDP only; 1980-84 -> 2015-19) for hours and life expectancy

Outputs: output/fig10_rich_scatter.png, output/fig11_rich_summary.png (main sample: excl. Gulf, IRL, SGP, HKG),
         output/figA1_rich_summary_excl_gulf_only.png (appendix), output/rich_wellbeing.csv
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_data import build_panel
from wellbeing import PROXIES, load_outcomes, resid

OUT = Path(__file__).resolve().parent / "output"
BLUE, ORANGE, RED, SLATE = "#2c7bb6", "#e08214", "#d7191c", "#3d3d3d"
RICH_CUTOFF = 30000
SENSITIVITY = [25000, 40000]
GULF = {"QAT", "ARE", "KWT", "SAU", "BHR", "OMN", "BRN"}
# where GDP per capita is a poor guide to residents' income: Ireland (multinational profit-shifting),
# Singapore and Hong Kong (city-states; large gap between GDP and household income)
GDP_DISTORTED = GULF | {"IRL", "SGP", "HKG"}
N_BOOT = 2000
RNG = np.random.default_rng(1)

OUTCOMES = [  # column, label, cross-section window, long-diff start, end
    ("cantril_ladder_score", "Life satisfaction (0–10)", (2017, 2019), (2011, 2013), (2021, 2023)),
    ("working_hours_omm", "Annual hours per worker", (2015, 2019), (2000, 2004), (2015, 2019)),
    ("life_expectancy_0", "Life expectancy at birth (years)", (2017, 2019), (2000, 2004), (2015, 2019)),
]
LONG_RUN = ((1980, 1984), (2015, 2019))


def panel():
    p = build_panel().merge(load_outcomes(), on=["iso3", "year"], how="left")
    p = p[p.i_outlier.ne("Outlier") | p.i_outlier.isna()].copy()
    p["l_gdp"] = np.log(p.gdp_lvl)
    p["l_gdp_w"] = np.log(p.gdp_pc)
    for c, *_ in PROXIES[1:]:
        p[f"l_{c}"] = np.log(p[c].where(p[c] > 0))
    return p


def xcol(pc, within=False):
    return ("l_gdp_w" if within else "l_gdp") if pc == "gdp" else f"l_{pc}"


def partial_r(x, y, Z):
    if Z is None:
        return np.corrcoef(x, y)[0, 1]
    return np.corrcoef(resid(x, Z), resid(y, Z))[0, 1]


def boot_ci(df, fn):
    vals = df.to_numpy()
    est = fn(vals)
    draws = []
    for _ in range(N_BOOT):
        idx = RNG.integers(0, len(vals), len(vals))
        draws.append(fn(vals[idx]))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return est, lo, hi


def window_means(p, cols, a, b):
    return p[p.year.between(a, b)].groupby("iso3")[list(dict.fromkeys(cols))].mean()


def analyse(p, rich, label):
    rows = []
    for ocol, olab, (y0, y1), start, end in OUTCOMES:
        outcome = p[p.year.between(y0, y1)].groupby("iso3")[ocol].mean()
        cs = p[p.year == 2019].set_index("iso3")
        for pc, plab, _ in PROXIES:
            r = dict(sample=label, outcome=olab, proxy=plab.split("\n")[0].replace(" per capita", ""))
            # levels
            d = pd.DataFrame({"x": cs[xcol(pc)], "g": cs.l_gdp, "y": outcome})
            d = d[d.index.isin(rich)].dropna()
            r["n_level"] = len(d)
            r["level_r"], r["level_lo"], r["level_hi"] = boot_ci(d[["x", "y"]], lambda v: np.corrcoef(v[:, 0], v[:, 1])[0, 1])
            if pc != "gdp":
                r["level_pr"], r["level_pr_lo"], r["level_pr_hi"] = boot_ci(
                    d[["x", "y", "g"]], lambda v: partial_r(v[:, 0], v[:, 1], v[:, 2]))
            # long differences, with and without catch-up controls
            xc = xcol(pc, within=True)
            s = window_means(p, [ocol, xc, "l_gdp_w"], *start)
            e = window_means(p, [ocol, xc, "l_gdp_w"], *end)
            ld = (e - s).join(s.add_suffix("_0")).loc[lambda x: x.index.isin(rich)]
            ld = ld[[ocol, xc, "l_gdp_w", f"{ocol}_0", "l_gdp_w_0"]].dropna() if xc != "l_gdp_w" else \
                ld[[ocol, xc, f"{ocol}_0", "l_gdp_w_0"]].dropna()
            r["n_longdiff"] = len(ld)
            r["ld_r"], r["ld_lo"], r["ld_hi"] = boot_ci(ld[[xc, ocol]], lambda v: np.corrcoef(v[:, 0], v[:, 1])[0, 1])
            if pc != "gdp":
                r["ld_pr"], r["ld_pr_lo"], r["ld_pr_hi"] = boot_ci(
                    ld[[xc, ocol, "l_gdp_w"]], lambda v: partial_r(v[:, 0], v[:, 1], v[:, 2]))
                ctrl = ld[[xc, ocol, "l_gdp_w", f"{ocol}_0", "l_gdp_w_0"]]
            else:
                ctrl = ld[[xc, ocol, f"{ocol}_0", "l_gdp_w_0"]]
            r["ld_pr_ctrl"], r["ld_pr_ctrl_lo"], r["ld_pr_ctrl_hi"] = boot_ci(
                ctrl, lambda v: partial_r(v[:, 0], v[:, 1], v[:, 2:]))
            # long-run long difference (no electricity: demand series starts 2000)
            if pc != "elec_pc" and ocol != "cantril_ladder_score":
                s = window_means(p, [ocol, xc, "l_gdp_w"], *LONG_RUN[0])
                e = window_means(p, [ocol, xc, "l_gdp_w"], *LONG_RUN[1])
                lr = (e - s).loc[lambda x: x.index.isin(rich)].dropna()
                r["n_longrun"] = len(lr)
                r["lr_r"], r["lr_lo"], r["lr_hi"] = boot_ci(lr[[xc, ocol]], lambda v: np.corrcoef(v[:, 0], v[:, 1])[0, 1])
                if pc != "gdp":
                    r["lr_pr"], r["lr_pr_lo"], r["lr_pr_hi"] = boot_ci(
                        lr[[xc, ocol, "l_gdp_w"]], lambda v: partial_r(v[:, 0], v[:, 1], v[:, 2]))
            rows.append(r)
    return pd.DataFrame(rows)


def scatter(p, rich):
    fig, axes = plt.subplots(len(OUTCOMES), len(PROXIES), figsize=(16, 12))
    cs = p[p.year == 2019].set_index("iso3")
    for i, (ocol, olab, (y0, y1), *_) in enumerate(OUTCOMES):
        outcome = p[p.year.between(y0, y1)].groupby("iso3")[ocol].mean()
        for j, (pc, plab, color) in enumerate(PROXIES):
            ax = axes[i, j]
            d = pd.DataFrame({"x": cs[xcol(pc)], "y": outcome})
            d = d[d.index.isin(rich)].dropna()
            gulf = d.index.isin(GDP_DISTORTED)
            ax.scatter(d.x[~gulf], d.y[~gulf], s=22, color=color, alpha=0.8, edgecolor="none")
            ax.scatter(d.x[gulf], d.y[gulf], s=30, facecolor="none", edgecolor=color, lw=1.3)
            for iso, row in d.iterrows():
                ax.annotate(iso, (row.x, row.y), fontsize=7, color=SLATE, xytext=(2, 2), textcoords="offset points")
            r_all = np.corrcoef(d.x, d.y)[0, 1]
            r_ng = np.corrcoef(d.x[~gulf], d.y[~gulf])[0, 1]
            ax.text(0.03, 0.03, f"r = {r_ng:.2f} (n = {(~gulf).sum()})\nincl. hollow: r = {r_all:.2f} (n = {len(d)})", transform=ax.transAxes,
                    fontsize=9.5, va="bottom", bbox=dict(fc="white", ec="none", alpha=0.85))
            yr = d.y.max() - d.y.min()
            ax.set_ylim(d.y.min() - 0.25 * yr, d.y.max() + 0.08 * yr)   # room for the stats box
            lo, hi = d.x.min(), d.x.max()
            ticks = [t for t in [1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 2e5] if lo - 0.15 <= np.log(t) <= hi + 0.15]
            ax.set_xticks(np.log(ticks), [f"{t/1e3:g}k" for t in ticks])
            ax.grid(axis="y", ls="--", alpha=0.4)
            if j == 0:
                ax.set_ylabel(olab, fontsize=12)
            if i == len(OUTCOMES) - 1:
                ax.set_xlabel(plab + " (log)", fontsize=12)
            if i == 0:
                ax.set_title(plab.split("\n")[0].replace(" per capita", ""), fontsize=13, fontweight="bold")
    fig.suptitle(f"Rich countries only (GDP per capita ≥ ${RICH_CUTOFF/1e3:.0f}k in 2019), c. 2019 · "
                 "hollow = Gulf, Ireland, Singapore, Hong Kong", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig10_rich_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def summary_chart(tab, sample, desc, fname):
    t = tab[tab["sample"] == f"≥${RICH_CUTOFF/1e3:.0f}k {sample}"]
    panels = [("level", "Levels, c. 2019"), ("level_pr", "Levels, partial r | GDP"),
              ("ld", "Changes, early 2000s → late 2010s"),
              ("ld_pr_ctrl", "Changes, partial r | GDP growth\n+ starting outcome & GDP")]
    proxies = [(pl.split("\n")[0].replace(" per capita", ""), c) for _, pl, c in PROXIES]
    outcomes = [o[1] for o in OUTCOMES]
    ys = np.arange(len(outcomes))[::-1]
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.5), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        est = "level_r" if key == "level" else ("ld_r" if key == "ld" else key)
        for k, (name, color) in enumerate(proxies):
            d = t[t.proxy == name].set_index("outcome").reindex(outcomes)
            if est not in d or d[est].isna().all():
                continue
            y = ys + (1.5 - k) * 0.17
            ax.errorbar(d[est], y, xerr=[d[est] - d[f"{key}_lo"], d[f"{key}_hi"] - d[est]], fmt="o", color=color,
                        ms=6, lw=1.4, capsize=2, label=name)
        ax.axvline(0, color="grey", lw=1.2)
        ax.set_xlim(-1, 1)
        ax.set_yticks(ys, outcomes)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Correlation (95% bootstrap CI)", fontsize=12)
        ax.grid(axis="x", ls="--", alpha=0.4)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=9.5, framealpha=0.9, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Rich countries (≥${RICH_CUTOFF/1e3:.0f}k GDP per capita, {desc}): "
                 "how each measure tracks wellbeing", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = panel()
    g19 = p[p.year == 2019].set_index("iso3").gdp_lvl
    tabs = []
    for cut in [RICH_CUTOFF] + SENSITIVITY:
        rich = set(g19[g19 >= cut].index)
        tabs.append(analyse(p, rich, f"≥${cut/1e3:.0f}k"))
        tabs.append(analyse(p, rich - GULF, f"≥${cut/1e3:.0f}k excl. Gulf"))
        tabs.append(analyse(p, rich - GDP_DISTORTED, f"≥${cut/1e3:.0f}k excl. Gulf, IRL, SGP, HKG"))
        if cut == RICH_CUTOFF:
            print(f"Rich (≥{cut}): {len(rich)} countries:", sorted(rich))
            scatter(p, rich)
    tab = pd.concat(tabs)
    tab.to_csv(OUT / "rich_wellbeing.csv", index=False, float_format="%.3f")
    # main: drop countries where GDP per capita is a poor guide to residents' income
    summary_chart(tab, "excl. Gulf, IRL, SGP, HKG", "excl. Gulf, Ireland, Singapore, Hong Kong",
                  "fig11_rich_summary.png")
    # appendix: drop Gulf oil exporters only
    summary_chart(tab, "excl. Gulf", "excl. Gulf oil exporters only", "figA1_rich_summary_excl_gulf_only.png")
    pd.set_option("display.width", 250)
    cols = ["sample", "outcome", "proxy", "n_level", "level_r", "level_pr", "n_longdiff", "ld_r", "ld_pr", "ld_pr_ctrl",
            "n_longrun", "lr_r", "lr_pr"]
    print(tab[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
