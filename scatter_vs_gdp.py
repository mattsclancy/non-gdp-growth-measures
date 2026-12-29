"""Scatter plots and correlations: GDP per capita vs energy, electricity consumption and industrial output per capita.

GDP: Penn World Table 11.0 (levels: cgdpo/pop; growth: rgdpna/pop).

Outputs (output/):
  fig1_levels_2019.png        log levels, cross-section, 2019
  fig2_growth_annual.png      annual % change, pooled country-years
  fig3_growth_decade.png      annualised growth over non-overlapping 10-year windows
  correlations.csv            level / within-country / growth correlations for each indicator
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_data import build_panel

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, RED = "#2c7bb6", "#e08214", "#d7191c"
LEVEL_YEAR = 2019
GROWTH_CLIP = 30          # % — points beyond ±this are drawn at the edge of the panel

INDICATORS = [
    ("energy_pc", "Primary energy per capita (kWh)", "Primary energy (OWID)"),
    ("elec_pc", "Electricity consumption per capita (kWh)", "Electricity consumption (OWID)"),
    ("industry_pc", "Industry value added per capita\n(constant 2015 US$)", "Industry value added (WDI)"),
]
EXTRA = [("manuf_pc", "Manufacturing VA per capita")]


def pct_change(df, col, lag=1):
    g = df.groupby("iso3")[col]
    prev = g.shift(lag)
    yr_gap = df.year - df.groupby("iso3").year.shift(lag)
    out = (df[col] / prev.where(prev > 0) - 1) * 100   # zero/negative base -> NaN, not inf
    return out.where(yr_gap == lag)


def annualised(df, col, lag):
    g = df.groupby("iso3")[col]
    ratio = df[col] / g.shift(lag)
    yr_gap = df.year - df.groupby("iso3").year.shift(lag)
    return ((ratio ** (1 / lag) - 1) * 100).where(yr_gap == lag)


def corr_pair(x, y):
    ok = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 10:
        return np.nan, np.nan, len(x)
    return x.corr(y), x.corr(y, method="spearman"), len(x)


def style(ax):
    ax.grid(axis="y", ls="--", alpha=0.4)
    ax.tick_params(labelsize=10)


def fit_line(ax, x, y, color=RED):
    b, a = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, a + b * xs, color=color, lw=2.2)
    return b


def main():
    p = build_panel()
    p = p[(p.year >= 1950) & (p.year <= 2024)].copy()

    # ---- growth variables ----
    p["g_gdp"] = pct_change(p, "gdp_pc")
    p["g10_gdp"] = annualised(p, "gdp_pc", 10)
    for col, *_ in INDICATORS + [(c, l, "") for c, l in EXTRA]:
        p[f"g_{col}"] = pct_change(p, col)
        p[f"g10_{col}"] = annualised(p, col, 10)
    decade = p[p.year % 10 == 0]   # windows ending 1980, 1990, ..., 2020 (non-overlapping)

    # ---- Figure 1: levels ----
    lv = p[p.year == LEVEL_YEAR]
    lv = lv[lv.i_outlier != "Outlier"]   # PWT price-level outliers (e.g. Venezuela 2019) have unusable PPP levels
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    for ax, (col, label, src) in zip(axes, INDICATORS):
        d = lv[["gdp_lvl", col]].replace(0, np.nan).dropna()
        x, y = np.log10(d.gdp_lvl), np.log10(d[col])
        ax.scatter(x, y, s=18, color=BLUE, alpha=0.7, edgecolor="none")
        b = fit_line(ax, x, y)
        r = np.corrcoef(x, y)[0, 1]
        ax.text(0.04, 0.95, f"r (log–log) = {r:.2f}\nelasticity = {b:.2f}\nn = {len(d)}",
                transform=ax.transAxes, va="top", fontsize=10,
                bbox=dict(fc="white", ec="none", alpha=0.85))
        ax.set_xlabel("GDP per capita, 2021 PPP $ (log scale)", fontsize=12)
        ax.set_ylabel(label + " (log scale)", fontsize=12)
        ax.set_title(src, fontsize=13, fontweight="bold")
        ticks = [1e3, 1e4, 1e5]
        ax.set_xticks(np.log10(ticks), ["1k", "10k", "100k"])
        ylo, yhi = np.floor(y.min()), np.ceil(y.max())
        yt = np.arange(ylo, yhi + 1)
        ax.set_yticks(yt, [f"{10**v:,.0f}" if v >= 0 else f"{10**v:g}" for v in yt])
        style(ax)
    fig.suptitle(f"GDP per capita vs. energy, electricity and industrial output, {LEVEL_YEAR}",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_levels_2019.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Figures 2 & 3: growth ----
    for fname, prefix, data, lim, title in [
        ("fig2_growth_annual.png", "g_", p, GROWTH_CLIP, "Annual growth, per capita (pooled country-years)"),
        ("fig3_growth_decade.png", "g10_", decade, 15, "Annualised growth over 10-year windows, per capita"),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
        for ax, (col, label, src) in zip(axes, INDICATORS):
            d = data[[f"{prefix}gdp", f"{prefix}{col}"]].replace([np.inf, -np.inf], np.nan).dropna()
            x, y = d.iloc[:, 0], d.iloc[:, 1]
            r, rho, n = corr_pair(x, y)
            ax.scatter(x.clip(-lim, lim), y.clip(-lim, lim), s=8 if prefix == "g_" else 16,
                       color=BLUE, alpha=0.25 if prefix == "g_" else 0.55, edgecolor="none")
            ax.plot([-lim, lim], [-lim, lim], color="grey", lw=1.2, ls="--", alpha=0.7)
            inside = (x.abs() < lim) & (y.abs() < lim)
            b = fit_line(ax, x[inside], y[inside])
            n_out = (~inside).sum()
            ax.text(0.04, 0.95,
                    f"Pearson r = {r:.2f}\nSpearman ρ = {rho:.2f}\nslope = {b:.2f}\n"
                    f"n = {n:,} ({n_out} clipped)",
                    transform=ax.transAxes, va="top", fontsize=10,
                    bbox=dict(fc="white", ec="none", alpha=0.85))
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
            ax.axhline(0, color="black", lw=0.6); ax.axvline(0, color="black", lw=0.6)
            ax.set_xlabel("GDP per capita growth (%)", fontsize=12)
            ax.set_ylabel(label.split("\n")[0].replace(" (kWh)", "") + " growth (%)", fontsize=12)
            ax.set_title(src, fontsize=13, fontweight="bold")
            style(ax)
        fig.suptitle(title + "  ·  dashed = 45° line, red = OLS fit", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(OUT / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ---- correlation table ----
    rows = []
    for col, label, *_ in INDICATORS + [(c, l, "") for c, l in EXTRA]:
        name = label.split("\n")[0]
        d = lv[["gdp_lvl", col]].replace(0, np.nan).dropna()
        r_lvl = np.corrcoef(np.log(d.gdp_lvl), np.log(d[col]))[0, 1]
        # within-country: demean log levels by country (all years)
        w = p[["iso3", "gdp_pc", col]].replace(0, np.nan).dropna()
        lw_ = np.log(w[["gdp_pc", col]])
        lw_ = lw_ - lw_.groupby(w.iso3).transform("mean")
        r_within = lw_.corr().iloc[0, 1]
        r1, s1, n1 = corr_pair(p["g_gdp"], p[f"g_{col}"])
        r10, s10, n10 = corr_pair(decade["g10_gdp"], decade[f"g10_{col}"])
        rows.append(dict(indicator=name, level_r_log_2019=r_lvl, level_n=len(d),
                         within_country_r_log=r_within,
                         annual_growth_pearson=r1, annual_growth_spearman=s1, annual_n=n1,
                         decade_growth_pearson=r10, decade_growth_spearman=s10, decade_n=n10))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "correlations.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 200)
    print(tab.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
