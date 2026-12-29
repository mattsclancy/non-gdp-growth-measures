"""Supplementary numbers quoted in the blog post that the main scripts do not print.

  1. Year-to-year persistence (autocorrelation) of annual growth: GDP vs primary energy
  2. Rich countries: life satisfaction vs GDP at PPP and at market exchange rates; partial r of
     industry value added holding market-exchange-rate GDP fixed
  3. Slope of life satisfaction on log GDP per capita by sample (all / rich / rich excl. distorted GDP)
  4. Rich-country 10-year growth of energy, electricity and industry relative to GDP
  5. Sensitivity of rich-country long-difference results (life expectancy) to dropping South Korea
     and the former communist countries

Run: python3 robustness_checks.py   (prints to screen)
"""
import json

import numpy as np
import pandas as pd

from growth_distributions import windows
from load_data import DATA, build_panel
from rich_wellbeing import GDP_DISTORTED, GULF, panel, partial_r, window_means
from scatter_vs_gdp import pct_change

RNG = np.random.default_rng(0)
EX_COMMUNIST = {"RUS", "KAZ", "EST", "LVA", "LTU", "CZE", "HUN", "POL", "ROU", "HRV", "SVN", "SVK", "BGR"}


def autocorrelation():
    p = build_panel()
    p = p[p.year <= 2024].copy()
    print("1. Lag-1 autocorrelation of annual per capita growth")
    for c in ["gdp_pc", "energy_pc"]:
        p["g"] = pct_change(p, c)
        p["g_lag"] = p.groupby("iso3").g.shift()
        print(f"   {c:10s} {p[['g', 'g_lag']].corr().iloc[0, 1]:.2f}")


def exchange_rate_check(p):
    rows = json.loads((DATA / "wdi" / "NY.GDP.MKTP.KD.json").read_text())[1]
    mer = pd.DataFrame([(r["countryiso3code"], int(r["date"]), r["value"]) for r in rows],
                       columns=["iso3", "year", "gdp_mer"])
    p = p.merge(mer, on=["iso3", "year"], how="left")
    p["l_mer"] = np.log(p.gdp_mer / p["pop"])
    c = p[p.year == 2019].set_index("iso3")
    ls = p[p.year.between(2017, 2019)].groupby("iso3").cantril_ladder_score.mean()
    print("2. Rich countries excl. Gulf: life satisfaction vs GDP at PPP and market exchange rates (MER)")
    for cut in [30000, 40000]:
        d = pd.DataFrame({"ppp": c.l_gdp, "mer": c.l_mer, "ind": c.l_industry_pc, "ls": ls, "lvl": c.gdp_lvl})
        d = d[(d.lvl >= cut) & ~d.index.isin(GULF)].dropna()
        cc = d[["ppp", "mer", "ind", "ls"]].corr()
        print(f"   >=${cut/1e3:.0f}k n={len(d)}: r(LS, GDP PPP)={cc.ls.ppp:.2f}  r(LS, GDP MER)={cc.ls.mer:.2f}  "
              f"r(LS, industry)={cc.ls.ind:.2f}  partial r(LS, industry | GDP PPP)="
              f"{partial_r(d.ind.values, d.ls.values, d.ppp.values):.2f}  | GDP MER="
              f"{partial_r(d.ind.values, d.ls.values, d.mer.values):.2f}")


def ls_slopes(p):
    c = p[p.year == 2019].set_index("iso3")
    ls = p[p.year.between(2017, 2019)].groupby("iso3").cantril_ladder_score.mean()
    d = pd.DataFrame({"x": c.l_gdp, "lvl": c.gdp_lvl, "y": ls}).dropna()
    print("3. Slope of life satisfaction on log GDP per capita (2021 PPP), 95% bootstrap CI")
    for cut in [0, 30000, 40000]:
        for excl, name in [(set(), "all"), (GULF, "excl. Gulf"), (GDP_DISTORTED, "excl. Gulf, IRL, SGP, HKG")]:
            s = d[(d.lvl >= cut) & ~d.index.isin(excl)]
            X, Y = s.x.values, s.y.values
            b = np.polyfit(X, Y, 1)[0]
            boots = [np.polyfit(X[i], Y[i], 1)[0] for i in (RNG.integers(0, len(s), len(s)) for _ in range(2000))]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            print(f"   >=${cut/1e3:.0f}k {name:26s} n={len(s):3d} slope={b:.2f} [{lo:.2f}, {hi:.2f}] "
                  f"r={np.corrcoef(X, Y)[0, 1]:.2f}")


def rich_decade_gaps():
    p = build_panel()
    p = p[(p.year <= 2024) & (p.i_outlier.ne("Outlier") | p.i_outlier.isna())
          & ~p.iso3.isin(GDP_DISTORTED | {"GNQ"})]
    g = windows(p, "gdp_pc")[["iso3", "start", "cagr"]].rename(columns={"cagr": "g"})
    lvl = p[["iso3", "year", "gdp_lvl"]].rename(columns={"year": "start"})
    print("4. 10-year windows starting at GDP per capita >= $30k (excl. Gulf, IRL, SGP, HKG, GNQ)")
    for c in ["gdp_pc", "energy_pc", "elec_pc", "industry_pc"]:
        w = windows(p, c)[["iso3", "start", "cagr"]].merge(g, on=["iso3", "start"]).merge(lvl, on=["iso3", "start"])
        s = w[w.gdp_lvl >= 3e4]
        gap = s.cagr - s.g
        print(f"   {c:12s} n={len(s)} median CAGR={s.cagr.median():.1%}  share >2pp faster than GDP="
              f"{(gap > .02).mean():.1%}  >5pp={(gap > .05).mean():.1%}")


def leave_out_sensitivity(p):
    g19 = p[p.year == 2019].set_index("iso3").gdp_lvl
    oc = "life_expectancy_0"
    print("5. Long-difference partial r (life expectancy change on proxy change | GDP growth, starting levels)")
    for cut in [30000, 40000]:
        for drop, name in [(set(), "excl. Gulf"), (EX_COMMUNIST, "excl. Gulf & ex-communist")]:
            rich = set(g19[g19 >= cut].index) - GULF - drop
            for xc in ["l_energy_pc", "l_elec_pc"]:
                s = window_means(p, [oc, xc, "l_gdp_w"], 2000, 2004)
                e = window_means(p, [oc, xc, "l_gdp_w"], 2015, 2019)
                ld = (e - s).join(s.add_suffix("_0"))
                ld = ld[ld.index.isin(rich)][[xc, oc, "l_gdp_w", f"{oc}_0", "l_gdp_w_0"]].dropna()
                v = ld.values
                full = partial_r(v[:, 0], v[:, 1], v[:, 2:])
                loo = {iso: partial_r(np.delete(v, k, 0)[:, 0], np.delete(v, k, 0)[:, 1], np.delete(v, k, 0)[:, 2:])
                       for k, iso in enumerate(ld.index)}
                worst = min(loo, key=loo.get)
                print(f"   >=${cut/1e3:.0f}k {name:26s} {xc:12s} n={len(ld)} partial r={full:.2f}  "
                      f"lowest leave-one-out={loo[worst]:.2f} (drop {worst})")


if __name__ == "__main__":
    autocorrelation()
    p = panel()
    exchange_rate_check(p)
    ls_slopes(p)
    rich_decade_gaps()
    leave_out_sensitivity(p)
