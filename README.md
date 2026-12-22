# Wholesale Customer Segmentation

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

K-Means segmentation of 440 wholesale customers by their annual spending in six product categories, with the number of clusters chosen by silhouette score, minimum cluster size and bootstrap stability, and segment descriptions computed only from the columns of the dataset.

## Key findings

Numbers about the current pipeline come from `reports/metrics.json` and `reports/cluster_profiles.csv`, written by `python -m src.segmentation`.

- Spending is strongly right-skewed (skewness up to 11.2). On the raw values, K-Means with k = 3 isolated outliers: the previous version of this project reported clusters of 45, 393 and **2** customers and built a "bulk buyer" strategy on those two. The pipeline now clusters `log1p`-transformed, standardised spending.
- The selected solution has **k = 2** segments of 252 and 188 customers (smallest cluster 42.7% of customers).
- The segments are reproducible under resampling: mean bootstrap ARI **0.896 ± 0.096** (100 resamples with replacement).
- The cluster structure is weak: silhouette score **0.290**. The segments summarise spending patterns; they are not well-separated groups.
- Segment membership is related to the sales channel, which was not used for clustering: ARI between segments and `Channel` is 0.514 (channel shares in the profile table below).

- **Segment 0: lower Milk, Grocery, Detergents_Paper; 97% Horeca** (252 customers)
- **Segment 1: higher Milk, Grocery, Detergents_Paper; lower Fresh; 71% Retail** (188 customers)

## Choosing k

K-Means (`n_init=10`, `random_state=42`) for k = 2 to 8 on `log1p` + `StandardScaler` features. Bootstrap ARI: each of 100 K-Means models fitted on a resample (rows drawn with replacement) labels all 440 customers, and its labeling is compared with the full-data clustering.

| k | Silhouette | Smallest cluster | Bootstrap ARI (mean ± std) |
| --- | --- | --- | --- |
| 2 | 0.290 | 42.7% | 0.896 ± 0.096 |
| 3 | 0.259 | 18.2% | 0.767 ± 0.217 |
| 4 | 0.188 | 13.9% | 0.626 ± 0.143 |
| 5 | 0.192 | 12.3% | 0.548 ± 0.157 |
| 6 | 0.201 | 4.5% | 0.564 ± 0.147 |
| 7 | 0.196 | 4.5% | 0.602 ± 0.108 |
| 8 | 0.185 | 3.0% | 0.544 ± 0.106 |

Rule: among the k whose smallest cluster holds at least 5% of the customers and whose mean bootstrap ARI is at least 0.75, take the highest silhouette score. Applied rule: min cluster share >= 0.05 and mean bootstrap ARI >= 0.75; selected k = 2. k = 2 also has the highest silhouette score of all k tested, so the size and stability criteria do not change the choice. With k = 3 the silhouette drops to 0.259 and the bootstrap ARI to 0.767 ± 0.217. Silhouette scores computed on raw and on log-transformed features are not comparable.

<p align="center">
  <img src="figures/03_elbow_silhouette_analysis.png" alt="Inertia, silhouette and bootstrap ARI by k" width="920"/>
</p>

## Segment profiles

Medians in monetary units (m.u.) per year; in brackets, the segment median divided by the median of all 440 customers. A segment is described as "higher" in a category at 1.5× or more and "lower" at 1/1.5× or less.

| | Segment 0 | Segment 1 |
| --- | --- | --- |
| Customers | 252 (57.3%) | 188 (42.7%) |
| Median `Fresh` (× overall median) | 10,348 (1.22×) | 5,406 (0.64×) |
| Median `Milk` (× overall median) | 1,871 (0.52×) | 7,690 (2.12×) |
| Median `Grocery` (× overall median) | 2,406 (0.51×) | 11,527 (2.42×) |
| Median `Frozen` (× overall median) | 2,225 (1.46×) | 1,062 (0.70×) |
| Median `Detergents_Paper` (× overall median) | 328 (0.40×) | 4,495 (5.51×) |
| Median `Delicassen` (× overall median) | 750 (0.78×) | 1,388 (1.44×) |
| Channel: Horeca | 96.8% | 28.7% |
| Channel: Retail | 3.2% | 71.3% |
| Region: Lisbon | 19.0% | 15.4% |
| Region: Oporto | 11.1% | 10.1% |
| Region: Other | 69.8% | 74.5% |

<p align="center">
  <img src="figures/05_cluster_spending_comparison.png" alt="Median spending per category and segment" width="860"/>
</p>
<p align="center">
  <img src="figures/04_pca_clusters_2d.png" alt="Segments in the first two principal components" width="760"/>
</p>

The first two principal components of the transformed features explain 44.1% and 27.2% of the variance.

<p align="center">
  <img src="figures/06_channel_region_breakdown.png" alt="Channel and region composition by segment" width="900"/>
</p>

## Data

UCI Machine Learning Repository, Wholesale customers data set: 440 clients of a wholesale distributor, 8 columns. Annual spending in m.u. on `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper` and `Delicassen`; `Channel` (1 = Horeca: hotel/restaurant/café, 2 = Retail) and `Region` (1 = Lisbon, 2 = Oporto, 3 = Other). Only the six spending columns are used for clustering.

Source: Cardoso, M. (2013). Wholesale customers [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5030X. The data set is distributed under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) licence. `data/Wholesale_customers_data.csv` is a byte-identical copy of the CSV that UCI serves at <https://archive.ics.uci.edu/static/public/292/data.csv> (checked in December 2026); if the file is missing, `src/segmentation.py` downloads it from there and checks its SHA-256. `data/segmented_customers.csv` is derived from it by this project and adds the `Cluster`, `PCA1` and `PCA2` columns.

| Column | Skewness (raw) | Skewness (`log1p`) |
| --- | --- | --- |
| `Fresh` | 2.56 | -1.58 |
| `Milk` | 4.05 | -0.22 |
| `Grocery` | 3.59 | -0.67 |
| `Frozen` | 5.91 | -0.35 |
| `Detergents_Paper` | 3.63 | -0.24 |
| `Delicassen` | 11.15 | -1.09 |

<p align="center">
  <img src="figures/01_spending_distributions.png" alt="Spending distributions" width="900"/>
</p>
<p align="center">
  <img src="figures/02_correlation_heatmap.png" alt="Correlation of log-transformed spending" width="560"/>
</p>

## Project structure

```text
wholesale-customer-segmentation/
├── customer_segmentation.ipynb      # original analysis notebook (superseded, see note inside)
├── data/
│   ├── Wholesale_customers_data.csv # UCI data
│   └── segmented_customers.csv      # output: data + Cluster, PCA1, PCA2
├── figures/                         # written by src/generate_visuals.py
├── reports/
│   ├── metrics.json                 # k selection, stability and segment metrics
│   └── cluster_profiles.csv         # per-segment means, medians and shares
├── src/
│   ├── segmentation.py              # pipeline and CLI
│   └── generate_visuals.py          # figures, built from segmentation.run()
├── tests/                           # unit, regression and contract tests
├── requirements.txt
└── requirements-dev.txt
```

## Quick start

```bash
git clone https://github.com/BehruzMaxmudov1203/wholesale-customer-segmentation.git
cd wholesale-customer-segmentation
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.segmentation         # segmented CSV + reports (or: python src/segmentation.py)
python -m src.generate_visuals     # figures
```

Options of `src.segmentation`: `--data`, `--output`, `--reports-dir`, `--clusters K` (override the automatic choice), `--max-k`, `--bootstrap`.

Tests and lint:

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest --cov
```

The contract tests recompute the evaluation table, the bootstrap ARI of the selected k and the segment profiles, and check that `reports/metrics.json`, `reports/cluster_profiles.csv`, `data/segmented_customers.csv` and the numbers quoted in this README agree.

## Limitations

- The dataset has only annual spending per category, `Channel` and `Region`. It says nothing about order frequency, contracts, margins or customer value over time, so the segments cannot support claims about those.
- The silhouette score of 0.290 indicates overlapping groups; K-Means assigns every customer to a segment even when it lies between them.
- `log1p` reduces the influence of very large spenders but makes very small values (a few m.u.) stand out; such customers are not treated separately.
- Ways to use the segments (for example, different assortments or delivery schedules) would have to be tested with business data that this dataset does not contain.

## License

The code is released under the MIT License, see [LICENSE](LICENSE). The data in `data/Wholesale_customers_data.csv` are not covered by it: they come from the UCI Machine Learning Repository and are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (citation in [Data](#data)). `data/segmented_customers.csv` contains the same data plus columns computed by this project, so the same attribution applies to it.

## Authorship and AI assistance

The December 2026 revision (log-transformed clustering, k selection with bootstrap stability, data-derived segment descriptions, removal of attributes that are not in the data, shared code for figures, CLI fix, tests and CI) was implemented with an AI coding assistant (Claude); the commits carry a `Co-Authored-By` trailer.
