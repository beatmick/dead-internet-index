"""
Dead Internet Index — Q-Free Cross-Domain Stylistic Shift Estimator.

Pure Polars / NumPy / SciPy implementation of:
  1. Text cleaning & tokenization (LaTeX/URL stripping, withdrawn filtering)
  2. Shared pre-baseline vocabulary construction
  3. Sparse count, normalized frequency, and fixed-K truncation matrices
  4. Equal-weight LOFO, Within-Domain, and Frozen-era log-odds scorecards
  5. Leakage-free Q-free lower bound + Bernoulli bootstrap 95% CIs
  6. Zero-shot transfer ROC-AUC matrix & length-variance stress test
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix, diags
from scipy.stats import rankdata

DEFAULT_Q_GRID = np.round(np.arange(0.60, 0.96, 0.05), 2)


@dataclass(frozen=True)
class EstimatorConfig:
    """Configuration for vocabulary, train/eval splits, and Q-free estimation."""

    baseline_years: tuple[int, int] = (2019, 2020)
    vocab_max_year: int = 2021
    min_doc_freq: float = 0.01
    min_token_len: int = 3
    min_words: int = 20
    laplace_alpha: float = 1.0
    train_frac: float = 0.50
    q_grid: tuple[float, ...] = tuple(DEFAULT_Q_GRID.tolist())
    n_boot: int = 1000
    seed: int = 42


# ---------------------------------------------------------------------------
# 1. Cleaning, Quarter Labeling & Tokenization
# ---------------------------------------------------------------------------


def clean_and_tokenize(
    df: pl.DataFrame,
    text_col: str = "abstract",
    min_words: int = 20,
    min_token_len: int = 3,
    strip_latex: bool = True,
    filter_withdrawn: bool = True,
) -> pl.DataFrame:
    """Clean raw abstracts, drop stubs/withdrawn notices, add `quarter`, `word_count`, `tokens`."""
    raw_str = pl.col(text_col).fill_null("").cast(pl.String)
    expr = raw_str

    if strip_latex:
        expr = (
            expr.str.replace_all(r"\$\$[\s\S]*?\$\$", " ")
            .str.replace_all(r"\\\[[\s\S]*?\\\]", " ")
            .str.replace_all(r"\\\([\s\S]*?\\\)", " ")
            .str.replace_all(r"\$[^$\n]+\$", " ")
            .str.replace_all(r"\\[a-zA-Z]+", " ")
        )

    expr = expr.str.replace_all(r"https?://\S+|www\.\S+", " ").str.to_lowercase()

    out = df.with_columns(
        expr.alias("_clean_text"),
        raw_str.str.extract_all(r"\S+").list.len().alias("word_count"),
    )

    if filter_withdrawn:
        out = out.filter(
            ~pl.col("_clean_text").str.contains(
                r"\b(?:this paper has been withdrawn|withdrawn by the author|paper withdrawn)\b"
            )
        )

    out = (
        out.filter(pl.col("word_count") >= min_words)
        .with_columns(
            pl.col("_clean_text")
            .str.extract_all(rf"[a-z]{{{min_token_len},}}")
            .alias("tokens")
        )
        .drop("_clean_text")
    )

    if "year_month" in out.columns:
        if "year" not in out.columns:
            out = out.with_columns(
                pl.col("year_month").str.slice(0, 4).cast(pl.Int32).alias("year")
            )
        if "quarter" not in out.columns:
            month_int = pl.col("year_month").str.slice(5, 2).cast(pl.Int32)
            quarter_num = ((month_int - 1) // 3 + 1).cast(pl.String)
            out = out.with_columns(
                (pl.col("year_month").str.slice(0, 4) + pl.lit("Q") + quarter_num).alias(
                    "quarter"
                )
            )

    return out


# ---------------------------------------------------------------------------
# 2. Shared Vocabulary & Sparse Matrices
# ---------------------------------------------------------------------------


def build_shared_vocab(
    df: pl.DataFrame,
    domain_col: str = "field",
    year_col: str = "year",
    tokens_col: str = "tokens",
    max_year: int = 2021,
    min_doc_freq: float = 0.01,
) -> list[str]:
    """Return sorted words appearing in >= `min_doc_freq` of docs in EVERY domain <= `max_year`."""
    pre = df.filter(pl.col(year_col) <= max_year)
    domains = sorted(pre[domain_col].unique().to_list())
    n_docs_per_domain = pre.group_by(domain_col).agg(pl.len().alias("n_docs"))

    doc_freq = (
        pre.select([domain_col, pl.col(tokens_col).list.unique().alias("_u")])
        .explode("_u")
        .drop_nulls("_u")
        .group_by([domain_col, "_u"])
        .agg(pl.len().alias("df_count"))
        .join(n_docs_per_domain, on=domain_col, how="left")
        .with_columns((pl.col("df_count") / pl.col("n_docs")).alias("doc_freq"))
        .filter(pl.col("doc_freq") >= min_doc_freq)
        .group_by("_u")
        .agg(pl.col(domain_col).n_unique().alias("n_domains"))
        .filter(pl.col("n_domains") == len(domains))
        .sort("_u")
    )

    return doc_freq["_u"].to_list()


def build_sparse_matrices(
    df: pl.DataFrame,
    vocab: list[str],
    tokens_col: str = "tokens",
) -> tuple[csr_matrix, csr_matrix, dict[str, int]]:
    """Build CSR raw-count matrix `X_counts` and row-normalized `X_freq` over `vocab`."""
    word_to_idx = {w: i for i, w in enumerate(vocab)}
    n_docs, v_size = df.height, len(vocab)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for r_idx, toks in enumerate(df[tokens_col].to_list()):
        if not toks:
            continue
        mapped = [word_to_idx[t] for t in toks if t in word_to_idx]
        if not mapped:
            continue
        for c_idx, cnt in Counter(mapped).items():
            rows.append(r_idx)
            cols.append(c_idx)
            vals.append(float(cnt))

    X_counts = csr_matrix((vals, (rows, cols)), shape=(n_docs, v_size), dtype=np.float64)
    row_sums = np.asarray(X_counts.sum(axis=1)).ravel()
    inv_sums = np.divide(
        1.0, row_sums, out=np.zeros_like(row_sums, dtype=np.float64), where=row_sums > 0
    )
    X_freq = (diags(inv_sums) @ X_counts).tocsr()
    return X_counts, X_freq, word_to_idx


def build_fixed_length_matrix(
    df: pl.DataFrame,
    word_to_idx: dict[str, int],
    k_fixed: int = 35,
    tokens_col: str = "tokens",
) -> tuple[csr_matrix, np.ndarray]:
    """Truncate each document to its exact first `k_fixed` shared-vocab tokens."""
    n_docs, v_size = df.height, len(word_to_idx)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    valid = np.zeros(n_docs, dtype=bool)

    for r_idx, toks in enumerate(df[tokens_col].to_list()):
        if not toks:
            continue
        shared = [word_to_idx[t] for t in toks if t in word_to_idx]
        if len(shared) >= k_fixed:
            valid[r_idx] = True
            for c_idx, cnt in Counter(shared[:k_fixed]).items():
                rows.append(r_idx)
                cols.append(c_idx)
                vals.append(cnt / float(k_fixed))

    X_fixed = csr_matrix((vals, (rows, cols)), shape=(n_docs, v_size), dtype=np.float64)
    return X_fixed, valid


# ---------------------------------------------------------------------------
# 3. Core Math: Log-Odds Weights, ROC-AUC, Q-Free Bound & Bootstrap
# ---------------------------------------------------------------------------


def corpus_token_probs(
    X_counts: csr_matrix, idx: np.ndarray, laplace_alpha: float = 1.0
) -> np.ndarray:
    """Laplace-smoothed unigram probability vector over indexed documents."""
    counts = np.asarray(X_counts[idx].sum(axis=0)).ravel() + laplace_alpha
    return counts / counts.sum()


def log_odds_weights(
    p0: np.ndarray, p1: np.ndarray, surging_only: bool = False
) -> np.ndarray:
    """Compute log(p1 / p0) scorecard; optionally zero out negative weights."""
    w = np.log(p1 / p0)
    if surging_only:
        w = np.maximum(w, 0.0)
    return w


def compute_roc_auc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    """Exact tie-aware ROC-AUC via Mann-Whitney U rank sum."""
    n0, n1 = len(neg_scores), len(pos_scores)
    if n0 == 0 or n1 == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([neg_scores, pos_scores]))
    r1 = float(ranks[n0:].sum())
    return (r1 - n1 * (n1 + 1) / 2.0) / (n0 * n1)


def select_best_quantile(
    scores_p_tr: np.ndarray,
    scores_q_tr: np.ndarray,
    q_grid: tuple[float, ...] | np.ndarray = DEFAULT_Q_GRID,
) -> tuple[float, float]:
    """Select threshold `tau` on training splits maximizing the Q-free lower bound."""
    best_q = float(q_grid[0])
    best_tau = float(np.quantile(scores_p_tr, best_q))
    best_lb = -np.inf

    for q in q_grid:
        tau = float(np.quantile(scores_p_tr, q))
        p_h = float(np.mean(scores_p_tr > tau))
        q_o = float(np.mean(scores_q_tr > tau))
        if p_h >= 0.99:
            continue
        lb = (q_o - p_h) / (1.0 - p_h)
        if lb > best_lb:
            best_lb, best_tau, best_q = lb, tau, float(q)

    return best_tau, best_q


def eval_qfree_bound(
    scores_p: np.ndarray,
    scores_q: np.ndarray,
    tau: float,
    n_boot: int = 1000,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float, float, float]:
    """Evaluate Q-free lower bound and 95% Bernoulli bootstrap CI.

    Returns:
        (lb, ci_lo, ci_hi, p_human, q_obs)
    """
    n_p, n_q = len(scores_p), len(scores_q)
    if n_p == 0 or n_q == 0:
        return (float("nan"),) * 5

    p_human = float(np.mean(scores_p > tau))
    q_obs = float(np.mean(scores_q > tau))
    if p_human >= 1.0 - 1e-9:
        return 0.0, 0.0, 0.0, p_human, q_obs

    lb = (q_obs - p_human) / (1.0 - p_human)

    if rng is None:
        rng = np.random.default_rng(42)

    p_b = rng.binomial(n_p, p_human, size=n_boot) / float(n_p)
    q_b = rng.binomial(n_q, q_obs, size=n_boot) / float(n_q)
    lb_b = (q_b - p_b) / np.maximum(1.0 - p_b, 1e-9)
    ci_lo, ci_hi = float(np.quantile(lb_b, 0.025)), float(np.quantile(lb_b, 0.975))
    return lb, ci_lo, ci_hi, p_human, q_obs


# ---------------------------------------------------------------------------
# 4. Pipelines: Multi-Domain LOFO, Stress Test & Zero-Shot Transfer AUC
# ---------------------------------------------------------------------------


def _split_indices(
    idx: np.ndarray, train_frac: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    perm = rng.permutation(idx)
    cut = int(len(perm) * train_frac)
    return perm[:cut], perm[cut:]


def run_lofo_pipeline(
    df: pl.DataFrame,
    X_counts: csr_matrix,
    X_freq: csr_matrix,
    domain_col: str = "field",
    year_col: str = "year",
    period_col: str = "quarter",
    frozen_year: int | None = 2024,
    cfg: EstimatorConfig = EstimatorConfig(),
) -> pl.DataFrame:
    """Run quarterly Within-Domain, LOFO, and Frozen-Year LOFO Q-free estimators."""
    rng = np.random.default_rng(cfg.seed)
    domains = sorted(df[domain_col].unique().to_list())
    y_lo, y_hi = cfg.baseline_years

    dom_arr = df[domain_col].to_numpy()
    yr_arr = df[year_col].to_numpy()
    per_arr = df[period_col].to_numpy()

    target_periods = sorted(
        df.filter(pl.col(year_col) > y_hi)[period_col].unique().to_list()
    )

    P_tr, P_ev = {}, {}
    Q_tr, Q_ev = {}, {}

    for d in domains:
        base_idx = np.where((dom_arr == d) & (yr_arr >= y_lo) & (yr_arr <= y_hi))[0]
        P_tr[d], P_ev[d] = _split_indices(base_idx, cfg.train_frac, rng)

        for per in target_periods:
            q_idx = np.where((dom_arr == d) & (per_arr == per))[0]
            Q_tr[(d, per)], Q_ev[(d, per)] = _split_indices(q_idx, cfg.train_frac, rng)

    p0_dom = {
        d: corpus_token_probs(X_counts, P_tr[d], cfg.laplace_alpha) for d in domains
    }

    p_frozen_dom: dict[str, np.ndarray] = {}
    if frozen_year is not None:
        for d in domains:
            f_idx = np.where((dom_arr == d) & (yr_arr == frozen_year))[0]
            f_tr, _ = _split_indices(f_idx, cfg.train_frac, rng)
            p_frozen_dom[d] = corpus_token_probs(X_counts, f_tr, cfg.laplace_alpha)

    rows: list[dict] = []

    for per in target_periods:
        p1_dom = {
            d: corpus_token_probs(X_counts, Q_tr[(d, per)], cfg.laplace_alpha)
            for d in domains
            if len(Q_tr[(d, per)]) > 0
        }

        for d in domains:
            if len(Q_ev[(d, per)]) == 0 or len(P_ev[d]) == 0:
                continue

            others = [o for o in domains if o != d and o in p1_dom]
            modes: list[tuple[str, np.ndarray]] = []

            if d in p1_dom:
                modes.append(("within", log_odds_weights(p0_dom[d], p1_dom[d])))

            if others:
                p0_out = np.mean([p0_dom[o] for o in others], axis=0)
                p1_out = np.mean([p1_dom[o] for o in others], axis=0)
                modes.append(("lofo", log_odds_weights(p0_out, p1_out)))

            if frozen_year is not None and others:
                p0_out = np.mean([p0_dom[o] for o in others], axis=0)
                pf_out = np.mean([p_frozen_dom[o] for o in others], axis=0)
                modes.append(
                    (f"frozen_{frozen_year}_lofo", log_odds_weights(p0_out, pf_out))
                )

            for mode_name, w in modes:
                s_p_tr = X_freq[P_tr[d]] @ w
                s_q_tr = X_freq[Q_tr[(d, per)]] @ w
                tau, best_q = select_best_quantile(s_p_tr, s_q_tr, cfg.q_grid)

                s_p_ev = X_freq[P_ev[d]] @ w
                s_q_ev = X_freq[Q_ev[(d, per)]] @ w
                lb, ci_lo, ci_hi, p_h, q_o = eval_qfree_bound(
                    s_p_ev, s_q_ev, tau, n_boot=cfg.n_boot, rng=rng
                )

                rows.append(
                    {
                        domain_col: d,
                        period_col: per,
                        "mode": mode_name,
                        "lb": lb,
                        "ci_lo": ci_lo,
                        "ci_hi": ci_hi,
                        "p_human": p_h,
                        "q_obs": q_o,
                        "selected_q": best_q,
                        "n_p_eval": len(P_ev[d]),
                        "n_q_eval": len(Q_ev[(d, per)]),
                    }
                )

    return pl.DataFrame(rows)


def run_length_stress_test(
    df: pl.DataFrame,
    X_counts: csr_matrix,
    X_freq: csr_matrix,
    word_to_idx: dict[str, int],
    target_period: str,
    domain_col: str = "field",
    year_col: str = "year",
    period_col: str = "quarter",
    k_fixed: int = 35,
    cfg: EstimatorConfig = EstimatorConfig(),
) -> pl.DataFrame:
    """Compare full-abstract vs. fixed-K token LOFO bounds at q=0.60 and strict q=0.90."""
    rng = np.random.default_rng(cfg.seed)
    domains = sorted(df[domain_col].unique().to_list())
    y_lo, y_hi = cfg.baseline_years

    X_fixed, valid_k = build_fixed_length_matrix(df, word_to_idx, k_fixed=k_fixed)

    dom_arr = df[domain_col].to_numpy()
    yr_arr = df[year_col].to_numpy()
    per_arr = df[period_col].to_numpy()

    P_tr, P_ev, Q_tr, Q_ev = {}, {}, {}, {}
    p0_dom, p1_dom = {}, {}

    for d in domains:
        base_idx = np.where((dom_arr == d) & (yr_arr >= y_lo) & (yr_arr <= y_hi))[0]
        targ_idx = np.where((dom_arr == d) & (per_arr == target_period))[0]
        P_tr[d], P_ev[d] = _split_indices(base_idx, cfg.train_frac, rng)
        Q_tr[d], Q_ev[d] = _split_indices(targ_idx, cfg.train_frac, rng)
        p0_dom[d] = corpus_token_probs(X_counts, P_tr[d], cfg.laplace_alpha)
        p1_dom[d] = corpus_token_probs(X_counts, Q_tr[d], cfg.laplace_alpha)

    rows: list[dict] = []
    for d in domains:
        others = [o for o in domains if o != d]
        w_lofo = log_odds_weights(
            np.mean([p0_dom[o] for o in others], axis=0),
            np.mean([p1_dom[o] for o in others], axis=0),
        )

        tau_60 = float(np.quantile(X_freq[P_tr[d]] @ w_lofo, 0.60))
        lb_60, *_ = eval_qfree_bound(
            X_freq[P_ev[d]] @ w_lofo, X_freq[Q_ev[d]] @ w_lofo, tau_60, n_boot=200, rng=rng
        )
        tau_90 = float(np.quantile(X_freq[P_tr[d]] @ w_lofo, 0.90))
        lb_90, *_ = eval_qfree_bound(
            X_freq[P_ev[d]] @ w_lofo, X_freq[Q_ev[d]] @ w_lofo, tau_90, n_boot=200, rng=rng
        )

        p_tr_k = P_tr[d][valid_k[P_tr[d]]]
        p_ev_k = P_ev[d][valid_k[P_ev[d]]]
        q_ev_k = Q_ev[d][valid_k[Q_ev[d]]]

        tau_k60 = float(np.quantile(X_fixed[p_tr_k] @ w_lofo, 0.60))
        lb_k60, *_ = eval_qfree_bound(
            X_fixed[p_ev_k] @ w_lofo, X_fixed[q_ev_k] @ w_lofo, tau_k60, n_boot=200, rng=rng
        )
        tau_k90 = float(np.quantile(X_fixed[p_tr_k] @ w_lofo, 0.90))
        lb_k90, *_ = eval_qfree_bound(
            X_fixed[p_ev_k] @ w_lofo, X_fixed[q_ev_k] @ w_lofo, tau_k90, n_boot=200, rng=rng
        )

        rows.append(
            {
                domain_col: d,
                "full_p40_%": round(lb_60 * 100, 1),
                "strict_p10_full_%": round(lb_90 * 100, 1),
                f"fixed{k_fixed}_p40_%": round(lb_k60 * 100, 1),
                f"fixed{k_fixed}_p10_%": round(lb_k90 * 100, 1),
            }
        )

    return pl.DataFrame(rows).sort("full_p40_%", descending=True)


def compute_transfer_auc_matrix(
    df: pl.DataFrame,
    X_counts: csr_matrix,
    X_freq: csr_matrix,
    year_a: int,
    year_b: int,
    domain_col: str = "field",
    year_col: str = "year",
    surging_only: bool = False,
    cfg: EstimatorConfig = EstimatorConfig(),
) -> tuple[list[str], np.ndarray]:
    """Compute D x D zero-shot transfer ROC-AUC matrix between `year_a` and `year_b`."""
    rng = np.random.default_rng(cfg.seed)
    domains = sorted(df[domain_col].unique().to_list())
    dom_arr = df[domain_col].to_numpy()
    yr_arr = df[year_col].to_numpy()

    tr_a, ev_a, tr_b, ev_b = {}, {}, {}, {}
    weights = {}

    for d in domains:
        ia = np.where((dom_arr == d) & (yr_arr == year_a))[0]
        ib = np.where((dom_arr == d) & (yr_arr == year_b))[0]
        tr_a[d], ev_a[d] = _split_indices(ia, cfg.train_frac, rng)
        tr_b[d], ev_b[d] = _split_indices(ib, cfg.train_frac, rng)
        p0 = corpus_token_probs(X_counts, tr_a[d], cfg.laplace_alpha)
        p1 = corpus_token_probs(X_counts, tr_b[d], cfg.laplace_alpha)
        weights[d] = log_odds_weights(p0, p1, surging_only=surging_only)

    mat = np.zeros((len(domains), len(domains)), dtype=np.float64)
    for i, src in enumerate(domains):
        w = weights[src]
        for j, tgt in enumerate(domains):
            idx_a = ev_a[tgt] if src == tgt else np.concatenate([tr_a[tgt], ev_a[tgt]])
            idx_b = ev_b[tgt] if src == tgt else np.concatenate([tr_b[tgt], ev_b[tgt]])
            mat[i, j] = compute_roc_auc(X_freq[idx_a] @ w, X_freq[idx_b] @ w)

    return domains, mat