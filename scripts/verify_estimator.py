import numpy as np
import polars as pl
from src.model.estimator import (
    EstimatorConfig,
    build_shared_vocab,
    build_sparse_matrices,
    clean_and_tokenize,
    compute_transfer_auc_matrix,
    run_length_stress_test,
    run_lofo_pipeline,
)

cfg = EstimatorConfig()
raw = pl.read_parquet("data/raw/arxiv_5fields.parquet").with_columns(
    pl.when(pl.col("primary_category").str.starts_with("q-bio"))
    .then(pl.lit("q-bio"))
    .when(pl.col("primary_category").str.starts_with("econ"))
    .then(pl.lit("econ"))
    .otherwise(pl.col("primary_category"))
    .alias("field")
)

df = clean_and_tokenize(raw, text_col="abstract")
print(df["field"].value_counts().sort("field"))

vocab = build_shared_vocab(df, domain_col="field")
X_counts, X_freq, word_to_idx = build_sparse_matrices(df, vocab)
print(f"Clean docs: {df.height:,} | Shared pre-2022 vocab: {len(vocab)}")

domains, auc_26 = compute_transfer_auc_matrix(df, X_counts, X_freq, 2025, 2026, cfg=cfg)
off_diag = auc_26[~np.eye(len(domains), dtype=bool)]
print(f"2025->2026 off-diagonal AUC mean: {off_diag.mean():.3f}")

res = run_lofo_pipeline(df, X_counts, X_freq, frozen_year=2024, cfg=cfg)
last_q = res["quarter"].max()

print(f"\n=== {last_q} LOFO vs FROZEN-2024 (%) ===")
print(
    res.filter(
        (pl.col("quarter") == last_q)
        & (pl.col("mode").is_in(["lofo", "frozen_2024_lofo"]))
    )
    .with_columns((pl.col("lb") * 100).round(1).alias("lb_%"))
    .pivot(on="mode", index="field", values="lb_%")
    .sort("lofo", descending=True)
)

print("\n=== 2021-2022 PLACEBO MEAN (LOFO, %) ===")
print(
    res.filter((pl.col("quarter") < "2023Q1") & (pl.col("mode") == "lofo"))
    .group_by("field")
    .agg((pl.col("lb").mean() * 100).round(1).alias("placebo_21_22_%"))
    .sort("field")
)

print(f"\n=== STRESS TEST ({last_q}) ===")
print(run_length_stress_test(df, X_counts, X_freq, word_to_idx, target_period=last_q, cfg=cfg))