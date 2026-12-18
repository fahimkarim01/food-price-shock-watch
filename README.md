# Food Price Shock Watch

Back-tested early-warning analysis of staple food price spikes in Bangladesh (rice, wheat flour, lentils, palm oil), with a static web dashboard.

**Dashboard:** https://fahimkarim01.github.io/food-price-shock-watch/

![Dashboard preview](assets/preview.png)

## Overview

A price spike is defined as a rise of at least 10 % in the retail price within three months. The study separates two questions that are usually mixed together:

- **When** will a national price wave occur? This is a macro-level timing problem.
- **Where** will individual markets move faster or slower than the national average? This is a cross-sectional ranking problem.

Both are evaluated with a rolling-origin backtest (2014–2026) in which every model is trained only on information that was available at the start of the test year.

## Key results

| Question | Finding | Evidence |
|---|---|---|
| Structure of spikes | Spikes are mostly national waves | 75 % of market-level spikes fall in months when at least half of all markets spike together; month and commodity alone explain 66 % of the variance of the spike indicator |
| When (national timing) | No model beats simple momentum | Exchange rate: +0.027 average precision (95 % CI −0.025 to +0.078). World commodity prices: −0.045 (−0.117 to +0.024). About eight independent episodes in the test period |
| Where (market ranking) | Clear, stable signal | Mean within-month rank correlation 0.22; +0.07 (95 % CI 0.05–0.09) over a catch-up baseline |
| Robustness | Not an artefact of imputation or one-off price noise | On real WFP observations only (19 months, 2,522 market-months): 0.29. Excluding the starting month from the target: 0.25 to 0.22 |
| Spatial spillover | Neighbouring markets add almost nothing | +0.005 (95 % CI 0.001–0.007); geography adds nothing. Likely a property of gap-filled data |
| Out-of-sample check | Right direction, sample too small | After the dataset's last month (Aug 2026), WFP prices for 71 wheat-flour markets in Nov 2026: national +3.4 %, rank correlation 0.11 |

## Data

| Dataset | Source | Licence | Use |
|---|---|---|---|
| Real Time Food Prices, Bangladesh (110 markets, Jan 2007 – Aug 2026) | World Bank, via HDX | CC BY | Price panel |
| Real Time Currency Prices | World Bank, via HDX | CC BY | BDT/USD rate |
| Food prices, Bangladesh | WFP, via HDX | CC BY-IGO | Raw-observation check |
| Primary commodity prices (palm oil, wheat, rice, Brent, sugar) | IMF, via FRED | Public | Global drivers |
| Division boundaries (ADM1) | geoBoundaries | CC0 | Map outline |

The World Bank series combines WFP and FAO observations with machine-learning estimates for market-months without a survey. Observed prices are passed through unchanged (median difference to raw WFP prices: 0.0 %).

## Method

- **Label.** `y = 1` if `price[t+3] / price[t] - 1 >= 10 %`. Base rate is about 10 %.
- **Validation.** One model per test year (2014–2026), trained only on rows whose label was observable on 1 January of that year (purge gap). No random splits.
- **Features.** Own price changes (1, 3, 6, 12 months), deviation from the 12-month mean, volatility, seasonality, national and neighbour averages, cross-commodity pressure, and global drivers lagged by one month for publication delay.
- **Models.** Prior, seasonal rate, momentum, logistic regression and LightGBM with several feature sets; simple rules (catch-up, neighbours only) as baselines.
- **Uncertainty.** Paired moving-block bootstrap over months, because markets are not independent.
- **Leakage tests.** `tests/test_features.py` perturbs the future and asserts that features at month *t* are unchanged; it also checks the label definition and the national mean feature.

Model specifications were refined after inspecting earlier backtest runs (global drivers added; problem split into *when* and *where*), so reported numbers carry some selection risk. No timing improvement is claimed.

## Limitations

- Most market-months before 2024 are estimates, not surveys.
- National timing rests on about eight independent episodes.
- The backtest uses final, revised data; real-time performance would be somewhat worse.
- The ranking is relative. It does not forecast the size of a price change.
- The 10 % / three-month definition is a modelling choice.
- The dashboard is a snapshot (data through Aug 2026), not a live feed.

## Getting started

```bash
pip install -r requirements.txt
python scripts/run_all.py      # download data, run all analyses, write docs/data/
python -m pytest tests
```

Re-running fetches the sources as currently served, so figures can shift slightly when the World Bank revises its series. The dashboard in `docs/` is static and can be opened directly or served with GitHub Pages (branch `main`, folder `/docs`).

## Repository layout

```
src/fpsw/     data loading, features, backtest, when/where analyses, raw-data check
scripts/      numbered pipeline steps, download_data.py, run_all.py
tests/        leakage and label tests
results/      metrics (JSON/CSV) used by the dashboard
docs/         static dashboard (index.html, app.js, style.css, data/)
assets/       README preview
```

## Author

Md. Fahim Karim · fahimkarim.aiub@gmail.com · [@fahimkarim01](https://github.com/fahimkarim01)

## License

MIT. See [LICENSE](LICENSE).
