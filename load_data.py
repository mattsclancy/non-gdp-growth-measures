"""Load and merge GDP, energy, electricity and industrial output into one country-year panel.

Sources (all in data/):
  data/pwt/pwt110_subset.csv        Penn World Table 11.0 (rgdpna, cgdpo, pop, i_outlier), 1950-2023
  data/owid/owid-energy-data.csv    Our World in Data energy dataset (primary energy, electricity demand)
  data/wdi/*.json                   World Bank WDI API downloads (industry & manufacturing VA, population)

GDP follows the catch-up-growth-rates project: growth uses rgdpna / pop (constant national prices);
levels and distance from the frontier use cgdpo / pop (current PPPs) relative to the US.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

FRONTIER_G = 0.020                               # US per capita growth 1950-2023 in PWT
YEARS_BEHIND = 100
CUTOFF = (1 + FRONTIER_G) ** -YEARS_BEHIND        # 0.138 of US GDP per capita
MIN_POP = 1e6

WDI_SERIES = {
    "NV.IND.TOTL.KD": "industry_va_usd2015",
    "NV.IND.MANF.KD": "manuf_va_usd2015",
    "SP.POP.TOTL": "pop",
}


def load_wdi():
    frames, names = [], {}
    for code, col in WDI_SERIES.items():
        rows = json.loads((DATA / "wdi" / f"{code}.json").read_text())[1]
        df = pd.DataFrame({"iso3": [r["countryiso3code"] for r in rows],
                           "year": [int(r["date"]) for r in rows],
                           col: [r["value"] for r in rows]})
        names.update({r["countryiso3code"]: r["country"]["value"] for r in rows})
        frames.append(df.set_index(["iso3", "year"]))
    wdi = pd.concat(frames, axis=1).reset_index()
    agg = set(json.loads((DATA / "wdi" / "aggregates.json").read_text()))
    return wdi[(wdi.iso3.str.len() == 3) & ~wdi.iso3.isin(agg)], names


def load_owid():
    e = pd.read_csv(DATA / "owid" / "owid-energy-data.csv",
                    usecols=["iso_code", "year", "primary_energy_consumption", "electricity_generation",
                             "electricity_demand"])
    e = e[e.iso_code.notna() & ~e.iso_code.str.startswith("OWID", na=False)]
    return e.rename(columns={"iso_code": "iso3", "primary_energy_consumption": "energy_twh",
                             "electricity_generation": "elec_gen_twh",
                             "electricity_demand": "elec_twh"})


def load_pwt():
    p = pd.read_csv(DATA / "pwt" / "pwt110_subset.csv").rename(
        columns={"countrycode": "iso3", "pop": "pwt_pop_m"})
    p["gdp_pc"] = p.rgdpna / p.pwt_pop_m                 # growth series
    p["gdp_lvl"] = p.cgdpo / p.pwt_pop_m                 # level series (2021 PPP $)
    us = p[p.iso3 == "USA"].set_index("year").gdp_lvl
    p["rel_us"] = p.gdp_lvl / p.year.map(us)
    p["years_behind"] = -np.log(p.rel_us) / np.log(1 + FRONTIER_G)
    return p[["iso3", "year", "gdp_pc", "gdp_lvl", "rel_us", "years_behind", "i_outlier", "pwt_pop_m"]]


def build_panel():
    wdi, names = load_wdi()
    p = (wdi.merge(load_owid(), on=["iso3", "year"], how="outer")
            .merge(load_pwt(), on=["iso3", "year"], how="outer"))
    # Taiwan (and a few others) are absent from WDI: fall back on PWT population
    p["pop"] = p["pop"].fillna(p.pwt_pop_m * 1e6)
    latest_pop = p.dropna(subset=["pop"]).sort_values("year").groupby("iso3")["pop"].last()
    p = p[p.iso3.isin(latest_pop[latest_pop >= MIN_POP].index)].copy()
    p["country"] = p.iso3.map(names).fillna(p.iso3.map({"TWN": "Taiwan"}))

    p["energy_pc"] = p.energy_twh * 1e9 / p["pop"]       # kWh per person
    # electricity = demand (generation + net imports), 2000+. Generation alone treats import
    # substitution as growth (e.g. Botswana 2013-14, Benin 2013-20) and is kept only for reference.
    p["elec_pc"] = p.elec_twh * 1e9 / p["pop"]           # kWh per person
    p["elec_gen_pc"] = p.elec_gen_twh * 1e9 / p["pop"]
    p["industry_pc"] = p.industry_va_usd2015 / p["pop"]
    p["manuf_pc"] = p.manuf_va_usd2015 / p["pop"]
    p = p.sort_values(["iso3", "year"]).reset_index(drop=True)
    # frontier status at the start of each growth period (previous year)
    p["rel_us_lag"] = p.groupby("iso3").rel_us.shift()
    return p


if __name__ == "__main__":
    panel = build_panel()
    print(panel.shape, panel.iso3.nunique(), "countries")
    print(panel.notna().groupby(panel.year).sum()[
        ["gdp_pc", "energy_pc", "elec_pc", "industry_pc"]].iloc[::5])
