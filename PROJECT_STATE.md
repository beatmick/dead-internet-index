# Dead Internet Index — Project State

**Last updated:** 2026-12-16  
**Milestone:** Phase 1 (arXiv 5-science proof & modular engine) complete and verified. Moving to Phase 2: multi-subreddit Reddit open-web transfer (`2019–2026`).

---

## 1. Core Thesis & Methodology
Quantify the minimum share of documents that have departed from pre-LLM (`2019–2020`) human writing norms across independent domains—without training on synthetic AI text (**$Q$-free**).

* **Shared pre-2022 vocabulary:** Keep only ordinary words appearing in $\ge 1\%$ of documents in *every* domain prior to 2022 (`min_token_len = 3`), blocking domain-specific topic jargon.
* **Leave-One-Field-Out (LOFO) scorecard:** For each held-out domain $d$ and quarter $t$, average Laplace-smoothed unigram probabilities across the *other* $\vert{}D\vert{}-1$ domains, compute log-odds weights $\log(p_t / p_{\text{base}})$, and score domain $d$ blind.
* **$Q$-free lower bound:** Choose threshold $\tau$ on training splits (`q_grid = 0.60..0.95`), then evaluate strictly out-of-sample on held-out `P_ev` (`2019–2020`) and `Q_ev` (quarter $t$):
  $$\hat{\alpha}_{\text{LB}} = \frac{q_{\text{obs}} - p_{\text{human}}}{1 - p_{\text{human}}}$$
  with 95% CIs via 1,000-draw Bernoulli bootstrap.
* **Interpretation:** Guaranteed floor on the fraction of documents no longer drawn from the `2019–2020` human style distribution (bundling full LLM drafting, LLM polishing/editing, and human stylistic convergence).
* **Placebo gatekeeper:** Valid cross-domain estimators must remain near `0%` throughout `2021–2022` (pre-ChatGPT).

---

## 2. Tech Stack & Repo Layout
* **Environment:** Python managed via `uv` (`uv run python ...`).
* **Core libraries:** `polars` (no `pandas`), `numpy`, `scipy.sparse`, `scipy.stats`, `matplotlib`.
* **Standard corpus schema** expected by `src/model/estimator.py`:
  * `domain` column (e.g., `field` on arXiv, `subreddit` on Reddit)
  * `year_month` (`YYYY-MM`; `year` and `quarter` are auto-derived by `clean_and_tokenize`)
  * `text` column (e.g., `abstract` on arXiv, `selftext` or `body` on Reddit)

```text
├── PROJECT_STATE.md
├── data/
│   └── raw/
│       └── arxiv_5fields.parquet      # 169,323 clean abstracts (2019–2026)
├── notebooks/
│   ├── 01_arxiv_eda.ipynb
│   └── 02_arxiv_estimator.ipynb       # Exploratory 5-field proof & figures
├── scripts/
│   └── verify_estimator.py            # Canonical parity check for estimator.py
└── src/
    ├── fetch/
    │   └── arxiv.py                   # Operational arXiv fetcher
    └── model/
        ├── __init__.py
        └── estimator.py               # Single-source-of-truth Q-free LOFO engine