library(here)
library(tibble)
library(dplyr)
library(tidyr)
library(readr)
library(purrr)
library(mixOmics)
library(caret)
library(ggplot2)
library(ggtext)
library(ggnewscale)
library(xtable)
library(knitr)
library(kableExtra)
library(correctR)

data_dir <- here("eposcoring/data")
code_dir <- here("eposcoring")

###
###
###

plot_error_rates <- function(model, dist_measure, size_adjust = 0){
  # Extract means and sds:
  overall_mean <- model$perf_final$error.rate$overall[, dist_measure]
  ber_mean     <- model$perf_final$error.rate$BER[,     dist_measure]
  
  overall_sd <- apply(model$perf_final$error.rate.all$overall[[dist_measure]], 1, sd)
  ber_sd     <- apply(model$perf_final$error.rate.all$BER[[dist_measure]], 1, sd)
  
  ncomp <- length(overall_mean)
  
  # Store in df:
  df <- data.frame(
    comp    = rep(1:ncomp, 2),
    measure = rep(c("overall", "BER"), each = ncomp),
    mean    = c(overall_mean, ber_mean),
    sd      = c(overall_sd,   ber_sd)
  )
  
  # plot:
  ggplot(df, aes(x = comp, y = mean, 
                 ymin = mean - sd, ymax = mean + sd,
                 color = measure, linetype = measure, 
                 shape = measure, fill = measure)) +
    geom_line(linewidth = 0.7) +
    geom_point(size = 6) +
    geom_errorbar(width = 0.8) +
    scale_x_continuous(breaks = 1:ncomp) +
    scale_color_manual(
      values = c("overall" = "steelblue4", "BER" = "steelblue4"),
      name = NULL
    ) +
    scale_fill_manual(
      values = c("overall" = "steelblue4", "BER" = "steelblue1"),
      name = NULL
    ) +
    scale_linetype_manual(
      values = c("overall" = "solid", "BER" = "dotted"),
      name = NULL
    ) +
    scale_shape_manual(
      values = c("overall" = 16, "BER" = 21),
      name = NULL
    ) +
    labs(
      x     = "k",
      y     = paste0("Classification Error Rate\n(", dist_measure, ")"),
      color = NULL, linetype = NULL
    ) +
    theme_classic(base_size = 20 + size_adjust) +  # <-- larger axis text globally
    theme(
      axis.text  = element_text(size = 21 + size_adjust),
      axis.title.x = element_text(size = 21 + size_adjust, margin = margin(t = 12)),
      axis.title.y = element_text(size = 21 + size_adjust, margin = margin(r = 12)),
      legend.text = element_text(size = 21 + size_adjust),
      legend.position = "top",
      legend.margin = margin(b = -15)
    ) +
    guides(
      color    = guide_legend(keywidth = unit(2.5, "cm")),
      linetype = guide_legend(keywidth = unit(2.5, "cm"))
    )
}

###
###
###

plot_k_tuning <- function(
    model, 
    size_adjust = 0, 
    legend_position = c(0.85, 0.75),
    comps = c(1,2,5)
    ){
  tune <- model$tune_res
  
  # --- 1. Extract data ---
  # error.rate:    matrix [ncomp × nkeepX], rownames = "comp1", "comp2", ...
  # error.rate.sd: same dimensions
  
  keepX_vals <- as.numeric(rownames(tune$error.rate))  # the tested keepX values
  ncomp      <- ncol(tune$error.rate)
  
  df_tune_sd <- tune$error.rate.sd %>%
    as_tibble(rownames = "keepX") %>%
    pivot_longer(
      cols = starts_with("comp"), 
      names_to = "comp", 
      values_to = "sd",
      names_prefix = "comp") %>%
    mutate(
      comp   = factor(comp, levels = as.character(1:ncomp)),
      keepX  = as.integer(keepX)
    )
  
  
  df_tune <- tune$error.rate %>%
    as_tibble(rownames = "keepX") %>%
    pivot_longer(
      cols = starts_with("comp"), 
      names_to = "comp", 
      values_to = "mean",
      names_prefix = "comp"
      ) %>%
    mutate(
      comp   = factor(comp, levels = as.character(1:ncomp)),
      keepX  = as.integer(keepX)
    ) %>%
    left_join(df_tune_sd, by = join_by(keepX, comp)) %>%
    filter(comp %in% comps) %>%
    filter(keepX %in% c(1,2,3,5,8,12,15,20,30,40))
  
  
  # Mark the optimal keepX per component (for the large diamond points)
  optimal <- enframe(tune$choice.keepX, name = "comp", value = "keepX") |>
    mutate(
      comp  = as.factor(as.integer(sub("comp", "", comp))),
      keepX = as.integer(keepX)
    ) |>
    left_join(df_tune, by = c("comp", "keepX")) %>%
    filter(comp %in% comps) %>%
    filter(keepX %in% c(1,2,3,5,8,12,15,20,30,40))
  
  ncomp_plot <- length(unique(df_tune$comp))
  
  # --- 2. Plot ---
  ggplot(df_tune, aes(x = keepX, y = mean, 
                      ymin = mean - sd, ymax = mean + sd,
                        color = comp, group = comp)) +
    geom_line(linewidth = 0.6) +
    geom_point(size = 6 + (size_adjust / 2), shape = 19) +
    geom_errorbar(width = 0.07, linetype = "solid", linewidth = 0.5) +
    scale_x_log10(breaks = df_tune$keepX, labels = df_tune$keepX) +
    scale_color_manual(
      values  = c(
        "1"   = "seagreen4",
        "2"   = "grey65",
        "3"   = "grey50",
        "4"   = "grey35",
        "5"   = "grey20",
        "6"   = "black",
        "8"  = "black"
      ),
      name = expression(k)
    ) +
    labs(
      x = "Number of selected features",
      y = "BER"
    ) +
    theme_bw(base_size = 28 + size_adjust) +
    theme(
      panel.grid.major = element_line(colour = "grey95", linewidth = 0.1),
      panel.grid.minor = element_blank(),
      axis.title.x = element_text(margin = margin(t = 12)),
      axis.title.y = element_text(margin = margin(r = 12)),
      legend.position   = legend_position,
      legend.background = element_rect(fill  = "white", colour = "grey50", linewidth = 0.3),
      legend.key.height = unit(0.8, "cm")
    ) +
    guides(
      color    = guide_legend(keywidth = unit(1.5, "cm")),
      linetype = guide_legend(keywidth = unit(1.5, "cm"))
    )
}

###
###
###

plot_corr_loadings <- function(model, inclusion_min = 0.1, inclusion_max = 1, size_adjust = 0){
  X  <- model$model$X                       # n x p predictor block (already centred/scaled by mixOmics)
  t1 <- model$model$variates$X[, 1]         # the first X-variate (scores on comp 1)
  
  cor.t1 <- cor(X, t1, use = "pairwise")[, 1]   # named numeric vector, one value per variable
  
  df <- data.frame(
    var = names(cor.t1),
    cor = as.numeric(cor.t1)
  ) %>%
    filter(abs(cor) > inclusion_min)
  df <- df[order(df$cor), ]                  # sort for readability
  df$var <- factor(df$var, levels = df$var)  # lock the sorted order
  
  ## prefix + sign-encoded colours
  group_col <- ifelse(grepl("^Ton", df$var), "orange1", "steelblue4")  # Ton = orange, Sub = blue
  df$border <- group_col
  df$fill   <- group_col
  
  cutoff <- 0
  
  p <- ggplot(df, aes(y = cor, x = var)) +
    geom_segment(aes(y = 0, yend = cor, xend = var, colour = border), linewidth = 0.8) +
    geom_point(aes(colour = border, fill = fill),
               shape = 21, size = 4 + (size_adjust / 2), stroke = 0.9) +
    geom_hline(yintercept = 0, linewidth = 0.4) +
    geom_hline(yintercept = c(-cutoff, cutoff), linetype = "dashed",
               colour = "grey50", linewidth = 0.3) +
    scale_y_continuous(limits = c(-inclusion_max, inclusion_max), breaks = seq(-1, 1, 0.25)) +
    scale_colour_identity() +
    scale_fill_identity() +
    labs(y = expression("Correlation with " * t[1]), x = NULL,
         title = NULL) +
    theme_minimal(base_size = 16 + size_adjust) +
    theme(
      panel.border       = element_rect(colour = "black", fill = NA, linewidth = 0.3),
      aspect.ratio       = 0.35,                              # wide instead of tall
      axis.text.x        = element_text(angle = 50, hjust = 1, size = 11 + size_adjust),
      panel.grid         = element_line(colour = "grey85", linewidth = 0.3),
      panel.grid.minor.y = element_blank()
    )
  p
}

###
###
###

# Inference only: classify raw sentences with a fitted run_splsda_cv() object.
# Replicates the feature construction of run_splsda_cv() (sections 2-3):
# embed -> row-l2-normalize -> project onto polar-pair basis P -> row-l2-normalize.
# `epo_dim` and `polar_emb_path` must be the ones the model was trained with.
predict_sentences <- function(sentences, fit, epo_dim, polar_emb_path,
                              dist = "centroids.dist") {
  eval_lda <- reticulate::import_from_path("eval_lda_validation", here("eposcoring/scripts"))
  np       <- reticulate::import("numpy")
  
  # Polar-pair projection basis (identical to run_splsda_cv, section 2)
  polar_data <- np$load(polar_emb_path)
  diff_mat   <- as.matrix(polar_data[["pos_embs"]]) - as.matrix(polar_data[["neg_embs"]])
  P          <- sweep(diff_mat, 1, sqrt(rowSums(diff_mat^2)), "/")
  
  # Sentence embeddings (same pooling as embed_and_cache_cv_sentences)
  embs <- eval_lda$`_embed_sentences`(as.list(sentences), epo_dim)
  embs <- matrix(embs, nrow = length(sentences))
  embs <- sweep(embs, 1, sqrt(rowSums(embs^2)), "/")
  X    <- embs %*% t(P)
  X    <- sweep(X, 1, sqrt(rowSums(X^2)), "/")
  colnames(X) <- colnames(fit$model$X)
  
  # Predict with the final model's K components
  K    <- fit$model$ncomp
  pred <- predict(fit$model, newdata = X)
  
  tibble(
    sentence = sentences,
    class    = pred$class[[dist]][, K],
    as_tibble(pred$variates, .name_repair = ~ paste0("t", seq_along(.x)))
  )
}
