# Should we track AI's impact with energy and industrial output instead of GDP?

Analysis and charts for the blog post [Should we track AI's impact with energy and industrial output instead of GDP?](https://mattsclancy.github.io/2026/12/29/non-gdp-growth-measures.html)

If AI-driven production becomes very cheap, its output may carry little weight in GDP even if it transforms the world. This project asks whether physical or industrial measures — primary energy use, electricity consumption and industrial value added, all per person — would be better things to track. It compares them with GDP per person on three questions:

1. How closely do they track wellbeing (life satisfaction, literacy, hours worked, life expectancy), across all countries and among rich countries?
2. How tightly do they move with GDP in levels and growth, and does that change with income?
3. How often do they grow fast — especially in countries far behind the frontier — compared with GDP?

## Data

| File | Source |
|------|--------|
| `data/pwt/pwt110_subset.csv` | [Penn World Table 11.0](https://www.rug.nl/ggdc/productivity/pwt/): `countrycode`, `year`, `pop`, `rgdpna`, `cgdpo`, `i_outlier` from sheet "Data" |
| `data/owid/owid-energy-data.csv` | [Our World in Data energy dataset](https://github.com/owid/energy-data): `primary_energy_consumption`, `electricity_demand`, `electricity_generation` |
| `data/wdi/NV.IND.TOTL.KD.json`, `NV.IND.MANF.KD.json`, `SP.POP.TOTL.json`, `NY.GDP.MKTP.KD.json` | [World Bank WDI API](https://api.worldbank.org/v2/): industry and manufacturing value added and GDP (constant 2015 US$), population |
| `data/wdi/aggregates.json` | WDI country metadata, used to drop regional and income-group aggregates |
| `data/wellbeing/*.csv` | Our World in Data grapher exports: `happiness-cantril-ladder` (World Happiness Report), `cross-country-literacy-rates`, `annual-working-hours-per-worker`, `life-expectancy` (UN WPP) |

Conventions:

- GDP growth uses `rgdpna / pop`; GDP levels and distance from the frontier use `cgdpo / pop` (2021 PPP $).
- "Far from the frontier" means GDP per person below 1/1.02^100 = 13.8% of the US in the year a growth period starts (at least 100 years behind at 2.0% a year), following [catch-up-growth-rates](https://github.com/mattsclancy/catch-up-growth-rates).
- Electricity is consumption (generation plus net imports, from 2000 for most countries). Generation counts import substitution as growth.
- Countries with fewer than 1 million people are excluded.
- The rich-country wellbeing analysis uses countries above $30,000 GDP per person in 2019. The main sample excludes the Gulf oil exporters, Ireland, Singapore and Hong Kong, where GDP per person is a poor guide to residents' income; results excluding only the Gulf are also reported.

Please cite the data as: Feenstra, Robert C., Robert Inklaar and Marcel P. Timmer (2015), "The Next Generation of the Penn World Table," *American Economic Review*, 105(10), 3150–3182; Our World in Data; World Bank, World Development Indicators.

## Reproducing the analysis

```
pip install pandas numpy matplotlib openpyxl
python3 scatter_vs_gdp.py        # fig1–3, correlations.csv
python3 growth_distributions.py  # fig4–6, percentiles.csv, top_annual.csv, top_decade.csv
python3 nonlinearity.py          # fig7, nonlinearity.csv
python3 wellbeing.py             # fig8–9, wellbeing_correlations.csv
python3 rich_wellbeing.py        # fig10–11, figA1, rich_wellbeing.csv
python3 robustness_checks.py     # prints supplementary numbers quoted in the post
```

Requires Python 3.9+. `load_data.py` builds the country-year panel used by every script. Outputs are saved to `output/`.

## Outputs

| File | Description |
|------|-------------|
| `output/fig1_levels_2019.png` | GDP per person vs energy, electricity and industry per person, 2019 (log–log) |
| `output/fig2_growth_annual.png` | Annual per capita growth of each measure vs GDP |
| `output/fig3_growth_decade.png` | 10-year per capita growth of each measure vs GDP |
| `output/fig4_annual_hist.png` | Annual growth distributions, all countries vs far from the frontier |
| `output/fig5_decade_hist.png` | 10-year growth distributions, all countries vs far from the frontier |
| `output/fig6_exceedance.png` | Share of years / decades exceeding each growth rate |
| `output/fig7_nonlinearity.png` | Slopes and correlations with GDP by income band |
| `output/fig8_wellbeing_levels.png` | Wellbeing indicators vs each measure, all countries, c. 2019 |
| `output/fig9_wellbeing_summary.png` | Correlations with wellbeing, levels and changes, all countries |
| `output/fig10_rich_scatter.png` | Wellbeing vs each measure, countries above $30k |
| `output/fig11_rich_summary.png` | Correlations with wellbeing, rich countries (main sample) |
| `output/figA1_rich_summary_excl_gulf_only.png` | As fig11, excluding only Gulf oil exporters |
| `output/*.csv` | Tables behind each figure |
