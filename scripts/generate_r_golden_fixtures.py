#!/usr/bin/env python3
"""Deterministic R golden-fixture generator for CaMP-1 Stage 5 (S5.5 & S5.6).

Invokes the standalone WSL micromamba R environment (`/tmp/mamba_r/envs/r_golden`
or `/home/ifeigen/lab/workspaces/camp-1/.r_env/envs/r_golden` on E:, ZERO C: writes)
to generate two committed JSON golden fixtures:
  1. tests/fixtures/r_competing_risk_golden.json
       - riskRegression::Score (Brier, Brier_null, IPA/BSS, AUC)
       - timeROC::timeROC (Blanche 2013 Def i AUC_1 & Def ii AUC_2)
       - prodlim::prodlim (Aalen-Johansen CIF & reverse-KM censoring survival G(t))
       - pec::cindex (Wolbers 2014 competing-risk truncated C-index)
  2. tests/fixtures/r_genefu_golden.json
       - genefu::molecular.subtyping(sbt.model="pam50") + pam50.robust centroids
       - genefu::gene70() + sig.gene70 metadata
       - genefu::oncotypedx() + sig.oncotypedx metadata

At test runtime (`pytest tests/test_metrics_parity.py`), ZERO R binaries are invoked.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

R_SCRIPT_TEMPLATE = r"""
suppressPackageStartupMessages({
  library(survival)
  library(prodlim)
  library(riskRegression)
  library(timeROC)
  library(pec)
  library(genefu)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
out_cr_path <- args[1]
out_gf_path <- args[2]

pkg_versions <- list(
  R = R.version.string,
  riskRegression = as.character(packageVersion("riskRegression")),
  timeROC = as.character(packageVersion("timeROC")),
  prodlim = as.character(packageVersion("prodlim")),
  survival = as.character(packageVersion("survival")),
  pec = as.character(packageVersion("pec")),
  jsonlite = as.character(packageVersion("jsonlite")),
  genefu = as.character(packageVersion("genefu"))
)

# ==============================================================================
# 1. Competing-Risk Golden Fixture (n = 300, continuous + tied + early/late cens)
# ==============================================================================
set.seed(20261227)
n <- 300L
x1 <- rnorm(n)
x2 <- rnorm(n)

# Cause-specific Weibull / exponential hazards with competing risk
rate1 <- 0.08 * exp(0.85 * x1 - 0.35 * x2)
rate2 <- 0.05 * exp(-0.25 * x1 + 0.55 * x2)
t1 <- rexp(n, rate = rate1)
t2 <- rexp(n, rate = rate2)

# Mix of early censoring and late administrative censoring
c_early <- rexp(n, rate = 0.07)
c_admin <- runif(n, min = 4.0, max = 9.5)
c_time <- pmin(c_early, c_admin)

obs_time <- pmin(t1, t2, c_time)
obs_event <- ifelse(c_time < pmin(t1, t2), 0L, ifelse(t1 <= t2, 1L, 2L))

# Inject realistic tied times (both event-event ties and event-censoring ties)
tie_idx_1 <- c(5L, 12L, 27L, 41L)
obs_time[tie_idx_1] <- 1.50
obs_event[tie_idx_1] <- c(1L, 1L, 2L, 0L)

tie_idx_2 <- c(55L, 68L, 79L, 92L)
obs_time[tie_idx_2] <- 3.25
obs_event[tie_idx_2] <- c(1L, 2L, 0L, 0L)

# True analytical CIF at tau = 2.0 and tau = 5.0 + small realistic noise
true_cif1 <- function(tau) {
  (rate1 / (rate1 + rate2)) * (1 - exp(-(rate1 + rate2) * tau))
}
true_cif2 <- function(tau) {
  (rate2 / (rate1 + rate2)) * (1 - exp(-(rate1 + rate2) * tau))
}

clip_prob <- function(p) pmin(pmax(p, 1e-4), 1 - 1e-4)
pred_c1_2y <- clip_prob(true_cif1(2.0) + rnorm(n, 0, 0.04))
pred_c1_5y <- clip_prob(true_cif1(5.0) + rnorm(n, 0, 0.06))
pred_c2_5y <- clip_prob(true_cif2(5.0) + rnorm(n, 0, 0.05))
pred_c1_5y_weak <- clip_prob(0.5 * true_cif1(5.0) + 0.5 * mean(true_cif1(5.0)) + rnorm(n, 0, 0.08))

df <- data.frame(
  time = obs_time,
  event = obs_event
)

eval_grid <- c(0.5, 1.0, 1.5, 2.0, 3.25, 5.0, 7.5)
horizons <- c(2.0, 5.0)

# prodlim Aalen-Johansen CIF & reverse-KM censoring survival G(t)
aj_fit <- prodlim::prodlim(Hist(time, event) ~ 1, data = df)
aj_c1 <- as.numeric(predict(aj_fit, times = eval_grid, cause = 1))
aj_c2 <- as.numeric(predict(aj_fit, times = eval_grid, cause = 2))

g_fit <- prodlim::prodlim(Hist(time, event) ~ 1, data = df, reverse = TRUE)
g_grid <- as.numeric(predict(g_fit, times = eval_grid))

# riskRegression::Score (marginal KM IPCW, cause = 1 at tau = 2.0 and 5.0)
score_c1_2y <- riskRegression::Score(
  object = list(Model = matrix(pred_c1_2y, ncol = 1)),
  formula = Hist(time, event) ~ 1,
  data = df,
  times = c(2.0),
  cause = 1,
  metrics = c("auc", "brier"),
  summary = "ipa",
  cens.model = "km",
  null.model = TRUE,
  se.fit = FALSE
)

score_c1_5y <- riskRegression::Score(
  object = list(Model = matrix(pred_c1_5y, ncol = 1), Weak = matrix(pred_c1_5y_weak, ncol = 1)),
  formula = Hist(time, event) ~ 1,
  data = df,
  times = c(5.0),
  cause = 1,
  metrics = c("auc", "brier"),
  summary = "ipa",
  cens.model = "km",
  null.model = TRUE,
  se.fit = FALSE
)

score_c2_5y <- riskRegression::Score(
  object = list(Model = matrix(pred_c2_5y, ncol = 1)),
  formula = Hist(time, event) ~ 1,
  data = df,
  times = c(5.0),
  cause = 2,
  metrics = c("auc", "brier"),
  summary = "ipa",
  cens.model = "km",
  null.model = TRUE,
  se.fit = FALSE
)

extract_score <- function(sc, model_name = "Model") {
  b_tbl <- as.data.frame(sc$Brier$score)
  a_tbl <- as.data.frame(sc$AUC$score)
  b_mod <- b_tbl[b_tbl$model == model_name, , drop = FALSE]
  b_null <- b_tbl[b_tbl$model == "Null model", , drop = FALSE]
  a_mod <- a_tbl[a_tbl$model == model_name, , drop = FALSE]
  list(
    brier = as.numeric(b_mod$Brier[1]),
    brier_null = as.numeric(b_null$Brier[1]),
    ipa = as.numeric(b_mod$IPA[1]),
    auc = as.numeric(a_mod$AUC[1])
  )
}

# timeROC::timeROC (Blanche 2013 Def i AUC_1 & Def ii AUC_2)
troc_c1_2y <- timeROC::timeROC(
  T = obs_time, delta = obs_event, marker = pred_c1_2y,
  cause = 1, weighting = "marginal", times = c(2.0), ROC = FALSE, iid = FALSE
)
troc_c1_5y <- timeROC::timeROC(
  T = obs_time, delta = obs_event, marker = pred_c1_5y,
  cause = 1, weighting = "marginal", times = c(5.0), ROC = FALSE, iid = FALSE
)
troc_c2_5y <- timeROC::timeROC(
  T = obs_time, delta = obs_event, marker = pred_c2_5y,
  cause = 2, weighting = "marginal", times = c(5.0), ROC = FALSE, iid = FALSE
)

# pec::cindex (Wolbers 2014 competing-risk truncated C-index)
# NOTE: For competing risks (`Hist(time, event)`), pec::cindex uses predictEventProb (risk directly).
cidx_c1_2y <- pec::cindex(
  object = list(Model = matrix(pred_c1_2y, ncol = 1)),
  formula = Hist(time, event) ~ 1,
  data = df,
  cause = 1,
  eval.times = c(2.0),
  cens.model = "marginal",
  tiedPredictionsIn = TRUE,
  verbose = FALSE
)
cidx_c1_5y <- pec::cindex(
  object = list(Model = matrix(pred_c1_5y, ncol = 1)),
  formula = Hist(time, event) ~ 1,
  data = df,
  cause = 1,
  eval.times = c(5.0),
  cens.model = "marginal",
  tiedPredictionsIn = TRUE,
  verbose = FALSE
)
cidx_c2_5y <- pec::cindex(
  object = list(Model = matrix(pred_c2_5y, ncol = 1)),
  formula = Hist(time, event) ~ 1,
  data = df,
  cause = 2,
  eval.times = c(5.0),
  cens.model = "marginal",
  tiedPredictionsIn = TRUE,
  verbose = FALSE
)

cr_fixture <- list(
  metadata = list(
    seed = 20261227L,
    n = n,
    package_versions = pkg_versions,
    event_counts = list(
      censored = sum(obs_event == 0L),
      cause1 = sum(obs_event == 1L),
      cause2 = sum(obs_event == 2L)
    ),
    tied_indices_1based = list(t_1_5 = tie_idx_1, t_3_25 = tie_idx_2)
  ),
  data = list(
    times = obs_time,
    events = obs_event,
    pred_c1_2y = pred_c1_2y,
    pred_c1_5y = pred_c1_5y,
    pred_c1_5y_weak = pred_c1_5y_weak,
    pred_c2_5y = pred_c2_5y
  ),
  prodlim = list(
    eval_times = eval_grid,
    aj_cif_cause1 = aj_c1,
    aj_cif_cause2 = aj_c2,
    censoring_survival_G = g_grid
  ),
  riskRegression_Score = list(
    cause1_tau2 = extract_score(score_c1_2y, "Model"),
    cause1_tau5 = extract_score(score_c1_5y, "Model"),
    cause1_tau5_weak = extract_score(score_c1_5y, "Weak"),
    cause2_tau5 = extract_score(score_c2_5y, "Model")
  ),
  timeROC = list(
    note = "In R timeROC::timeROC, AUC_2 = Blanche Def (i) [controls = T>tau U competing<=tau, matching riskRegression::Score] and AUC_1 = Blanche Def (ii) [controls = T>tau only].",
    cause1_tau2 = list(
      AUC_1 = as.numeric(troc_c1_2y$AUC_1[length(troc_c1_2y$AUC_1)]),
      AUC_2 = as.numeric(troc_c1_2y$AUC_2[length(troc_c1_2y$AUC_2)]),
      def_i = as.numeric(troc_c1_2y$AUC_2[length(troc_c1_2y$AUC_2)]),
      def_ii = as.numeric(troc_c1_2y$AUC_1[length(troc_c1_2y$AUC_1)])
    ),
    cause1_tau5 = list(
      AUC_1 = as.numeric(troc_c1_5y$AUC_1[length(troc_c1_5y$AUC_1)]),
      AUC_2 = as.numeric(troc_c1_5y$AUC_2[length(troc_c1_5y$AUC_2)]),
      def_i = as.numeric(troc_c1_5y$AUC_2[length(troc_c1_5y$AUC_2)]),
      def_ii = as.numeric(troc_c1_5y$AUC_1[length(troc_c1_5y$AUC_1)])
    ),
    cause2_tau5 = list(
      AUC_1 = as.numeric(troc_c2_5y$AUC_1[length(troc_c2_5y$AUC_1)]),
      AUC_2 = as.numeric(troc_c2_5y$AUC_2[length(troc_c2_5y$AUC_2)]),
      def_i = as.numeric(troc_c2_5y$AUC_2[length(troc_c2_5y$AUC_2)]),
      def_ii = as.numeric(troc_c2_5y$AUC_1[length(troc_c2_5y$AUC_1)])
    )
  ),
  pec_cindex_wolbers = list(
    cause1_tau2 = as.numeric(cidx_c1_2y$AppCindex$Model[1]),
    cause1_tau5 = as.numeric(cidx_c1_5y$AppCindex$Model[1]),
    cause2_tau5 = as.numeric(cidx_c2_5y$AppCindex$Model[1])
  )
)

jsonlite::write_json(cr_fixture, out_cr_path, auto_unbox = TRUE, digits = 12, pretty = TRUE)

# ==============================================================================
# 2. Bioconductor genefu Golden Fixture (n = 60, PAM50 + MammaPrint-70 + Oncotype-21)
# ==============================================================================
set.seed(20261227)
data(pam50.robust)
data(sig.gene70)
data(sig.oncotypedx)

# Build unified non-redundant probe/gene table covering ALL 3 signatures
pam50_df <- data.frame(
  probe = as.character(pam50.robust$centroids.map$probe),
  EntrezGene.ID = as.integer(pam50.robust$centroids.map$EntrezGene.ID),
  symbol = as.character(pam50.robust$centroids.map$probe),
  stringsAsFactors = FALSE
)

g70_sym <- ifelse(
  !is.na(sig.gene70$HUGO.gene.symbol) & nzchar(as.character(sig.gene70$HUGO.gene.symbol)),
  as.character(sig.gene70$HUGO.gene.symbol),
  ifelse(
    !is.na(sig.gene70$NCBI.gene.symbol) & nzchar(as.character(sig.gene70$NCBI.gene.symbol)),
    as.character(sig.gene70$NCBI.gene.symbol),
    as.character(sig.gene70$probe)
  )
)
g70_df <- data.frame(
  probe = as.character(sig.gene70$probe),
  EntrezGene.ID = suppressWarnings(as.integer(sig.gene70$EntrezGene.ID)),
  symbol = g70_sym,
  stringsAsFactors = FALSE
)

onco_df <- data.frame(
  probe = as.character(sig.oncotypedx$symbol),
  EntrezGene.ID = as.integer(sig.oncotypedx$EntrezGene.ID),
  symbol = as.character(sig.oncotypedx$symbol),
  stringsAsFactors = FALSE
)

# Unified table keyed by unique EntrezGene.ID (for mapped genes) + unmapped gene70 probes
all_rows <- rbind(pam50_df, onco_df, g70_df)
has_entrez <- !is.na(all_rows$EntrezGene.ID)
mapped_part <- all_rows[has_entrez, , drop = FALSE]
mapped_part <- mapped_part[!duplicated(mapped_part$EntrezGene.ID), , drop = FALSE]
unmapped_part <- all_rows[!has_entrez, , drop = FALSE]
unmapped_part <- unmapped_part[!duplicated(unmapped_part$probe), , drop = FALSE]

annot_unified <- rbind(mapped_part, unmapped_part)
# Use clean unique column IDs (HGNC symbol if unique, else probe)
col_ids <- ifelse(duplicated(annot_unified$symbol), annot_unified$probe, annot_unified$symbol)
annot_unified$probe <- col_ids
rownames(annot_unified) <- col_ids

n_samples <- 60L
n_genes <- nrow(annot_unified)
sample_names <- sprintf("BRCA_SYN_%03d", seq_len(n_samples))

# Generate structured canonical log2 breast expression spanning all 5 PAM50 subtypes
subtypes_true <- rep(colnames(pam50.robust$centroids), length.out = n_samples)
expr_mat <- matrix(rnorm(n_samples * n_genes, mean = 7.5, sd = 1.2), nrow = n_samples, ncol = n_genes)
rownames(expr_mat) <- sample_names
colnames(expr_mat) <- col_ids

# Inject subtype-aligned PAM50 signal so all 5 subtypes appear cleanly
pam50_cent <- pam50.robust$centroids
for (i in seq_len(n_samples)) {
  st <- subtypes_true[i]
  for (g in rownames(pam50_cent)) {
    ent <- pam50.robust$centroids.map$EntrezGene.ID[pam50.robust$centroids.map$probe == g][1]
    j <- which(annot_unified$EntrezGene.ID == ent)[1]
    if (!is.na(j)) {
      expr_mat[i, j] <- 7.5 + 1.8 * pam50_cent[g, st] + rnorm(1, 0, 0.35)
    }
  }
}

# Inject structured proliferation / ER / HER2 / MammaPrint risk gradient
risk_latent <- seq(-2.0, 2.0, length.out = n_samples)
for (r in seq_len(nrow(sig.gene70))) {
  ent <- suppressWarnings(as.integer(sig.gene70$EntrezGene.ID[r]))
  if (!is.na(ent)) {
    j <- which(annot_unified$EntrezGene.ID == ent)[1]
    if (!is.na(j)) {
      # Negatively correlated genes higher in good prognosis (low risk)
      expr_mat[, j] <- expr_mat[, j] - 0.9 * sig.gene70$correlation[r] * risk_latent
    }
  }
}

# Keep Oncotype reference genes realistic & positive
ref_entrez <- sig.oncotypedx$EntrezGene.ID[sig.oncotypedx$group == "reference"]
for (ent in ref_entrez) {
  j <- which(annot_unified$EntrezGene.ID == ent)[1]
  if (!is.na(j)) {
    expr_mat[, j] <- 9.5 + rnorm(n_samples, 0, 0.25)
  }
}

annot_for_genefu <- data.frame(
  probe = annot_unified$probe,
  EntrezGene.ID = annot_unified$EntrezGene.ID,
  NCBI.gene.symbol = annot_unified$symbol,
  stringsAsFactors = FALSE
)
rownames(annot_for_genefu) <- annot_unified$probe

# Run exact Bioconductor genefu functions
res_pam50 <- genefu::molecular.subtyping(
  sbt.model = "pam50",
  data = expr_mat,
  annot = annot_for_genefu,
  do.mapping = TRUE
)

res_gene70_none <- genefu::gene70(
  data = expr_mat,
  annot = annot_for_genefu,
  do.mapping = TRUE,
  std = "none"
)
res_gene70_robust <- genefu::gene70(
  data = expr_mat,
  annot = annot_for_genefu,
  do.mapping = TRUE,
  std = "robust"
)

res_onco_scaled <- genefu::oncotypedx(
  data = expr_mat,
  annot = annot_for_genefu,
  do.mapping = TRUE,
  do.scaling = TRUE
)
res_onco_unscaled <- genefu::oncotypedx(
  data = expr_mat,
  annot = annot_for_genefu,
  do.mapping = TRUE,
  do.scaling = FALSE
)

# Also compute rorS if available in this genefu build
rors_out <- NULL
if (exists("rorS", where = asNamespace("genefu"), mode = "function")) {
  res_rors <- tryCatch(
    genefu::rorS(data = expr_mat, annot = annot_for_genefu, do.mapping = TRUE),
    error = function(e) NULL
  )
  if (!is.null(res_rors)) {
    rors_out <- list(
      score = as.numeric(res_rors$score),
      risk = as.character(res_rors$risk)
    )
  }
}

# Export PAM50 centroids cleanly as gene -> {Basal, Her2, LumA, LumB, Normal}
pam50_centroids_list <- lapply(seq_len(nrow(pam50.robust$centroids)), function(i) {
  row_vals <- as.list(as.numeric(pam50.robust$centroids[i, ]))
  names(row_vals) <- colnames(pam50.robust$centroids)
  row_vals$symbol <- rownames(pam50.robust$centroids)[i]
  row_vals$EntrezGene.ID <- as.integer(pam50.robust$centroids.map$EntrezGene.ID[i])
  row_vals
})

sig_gene70_list <- lapply(seq_len(nrow(sig.gene70)), function(i) {
  list(
    probe = as.character(sig.gene70$probe[i]),
    EntrezGene.ID = suppressWarnings(as.integer(sig.gene70$EntrezGene.ID[i])),
    HUGO.gene.symbol = if (is.na(sig.gene70$HUGO.gene.symbol[i])) NULL else as.character(sig.gene70$HUGO.gene.symbol[i]),
    NCBI.gene.symbol = if (is.na(sig.gene70$NCBI.gene.symbol[i])) NULL else as.character(sig.gene70$NCBI.gene.symbol[i]),
    correlation = as.numeric(sig.gene70$correlation[i]),
    average_good_prognosis_profile = as.numeric(sig.gene70$average.good.prognosis.profile[i])
  )
})

sig_onco_list <- lapply(seq_len(nrow(sig.oncotypedx)), function(i) {
  list(
    symbol = as.character(sig.oncotypedx$symbol[i]),
    EntrezGene.ID = as.integer(sig.oncotypedx$EntrezGene.ID[i]),
    group = as.character(sig.oncotypedx$group[i]),
    weight = if (is.na(sig.oncotypedx$weight[i])) NULL else as.numeric(sig.oncotypedx$weight[i])
  )
})

gf_fixture <- list(
  metadata = list(
    seed = 20261227L,
    n_samples = n_samples,
    n_genes = n_genes,
    package_versions = pkg_versions
  ),
  expression = list(
    sample_ids = sample_names,
    gene_ids = as.character(annot_unified$probe),
    entrez_ids = annot_unified$EntrezGene.ID,
    symbols = as.character(annot_unified$symbol),
    matrix = unname(lapply(seq_len(n_samples), function(i) as.numeric(expr_mat[i, ])))
  ),
  signatures = list(
    pam50 = list(
      model = "pam50.robust",
      method_cor = pam50.robust$method.cor,
      std = pam50.robust$std,
      rescale_q = pam50.robust$rescale.q,
      subtype_names = colnames(pam50.robust$centroids),
      centroids = pam50_centroids_list,
      outputs = list(
        subtype = as.character(res_pam50$subtype),
        subtype_proba = unname(lapply(seq_len(n_samples), function(i) as.numeric(res_pam50$subtype.proba[i, ]))),
        subtype_proba_columns = colnames(res_pam50$subtype.proba),
        rorS = rors_out
      )
    ),
    mammaprint70 = list(
      model = "sig.gene70",
      n_signature_rows = nrow(sig.gene70),
      gene_table = sig_gene70_list,
      outputs = list(
        std_none = list(
          score = as.numeric(res_gene70_none$score),
          risk = as.integer(res_gene70_none$risk)
        ),
        std_robust = list(
          score = as.numeric(res_gene70_robust$score),
          risk = as.integer(res_gene70_robust$risk)
        )
      )
    ),
    oncotype21 = list(
      model = "sig.oncotypedx",
      n_signature_rows = nrow(sig.oncotypedx),
      gene_table = sig_onco_list,
      outputs = list(
        do_scaling_true = list(
          score = as.numeric(res_onco_scaled$score),
          risk = as.character(res_onco_scaled$risk)
        ),
        do_scaling_false = list(
          score = as.numeric(res_onco_unscaled$score),
          risk = as.character(res_onco_unscaled$risk)
        )
      )
    )
  )
)

jsonlite::write_json(gf_fixture, out_gf_path, auto_unbox = TRUE, digits = 12, pretty = TRUE, na = "null")
cat("Successfully generated:\n  ", out_cr_path, "\n  ", out_gf_path, "\n", sep = "")
"""


def find_rscript(explicit_rscript: str | None = None) -> Path:
    candidates: list[Path] = []
    if explicit_rscript:
        candidates.append(Path(explicit_rscript))
    env_r = os.environ.get("CAMP1_RSCRIPT")
    if env_r:
        candidates.append(Path(env_r))
    candidates.extend(
        [
            Path("/tmp/mamba_r/envs/r_golden/bin/Rscript"),
            Path("/home/ifeigen/lab/workspaces/camp-1/.r_env/envs/r_golden/bin/Rscript"),
        ]
    )
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "Could not locate standalone WSL micromamba Rscript binary. Checked: "
        + ", ".join(str(c) for c in candidates)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate CaMP-1 R golden JSON fixtures.")
    parser.add_argument("--rscript", default=None, help="Path to standalone Rscript executable")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output fixtures directory (default: <repo>/tests/fixtures)",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out_dir) if args.out_dir else repo_root / "tests" / "fixtures"
    out_dir.mkdir(parents=True, exist_ok=True)

    rscript = find_rscript(args.rscript)
    out_cr = out_dir / "r_competing_risk_golden.json"
    out_gf = out_dir / "r_genefu_golden.json"

    # Keep temporary R script strictly inside WSL filesystem (never C:)
    tmp_base = Path("/home/ifeigen/lab/workspaces/camp-1/.r_env/tmp")
    if not tmp_base.exists():
        tmp_base = Path("/tmp")
    tmp_base.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".R", dir=str(tmp_base), delete=False, encoding="utf-8"
    ) as tf:
        tf.write(R_SCRIPT_TEMPLATE)
        r_file = Path(tf.name)

    try:
        env = os.environ.copy()
        env["TMPDIR"] = str(tmp_base)
        proc = subprocess.run(
            [str(rscript), str(r_file), str(out_cr), str(out_gf)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.stdout:
            print(proc.stdout)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        if proc.returncode != 0:
            raise RuntimeError(f"R fixture generation failed with exit code {proc.returncode}")
    finally:
        r_file.unlink(missing_ok=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
