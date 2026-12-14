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

source(here("eposcoring/r/fit_full_space_cv.R"))
source(here("eposcoring/r/utils.R"))

###
###
###
# Load models----
## ModernBERT----
mb_pure_cats <- readRDS(
  file = here(
    "eposcoring/data/model_fits/260613_dim_modernbert_l_splsda_pure_categories_centroid.rds"
    )
  )

mb_pure_cats_compare_dists <- readRDS(
  file = here(
    "eposcoring/data/model_fits/260613_dim_modernbert_l_splsda_pure_cats_centroid_compare_dists.rds"
  )
)

mb_pure_cats_maxdist <- readRDS(
  file = here(
    "eposcoring/data/model_fits/260613_dim_modernbert_l_splsda_pure_cats_max.rds"
  )
)

mb_pure_cats_minimal <- readRDS(
  file = here(
    "eposcoring/data/model_fits/260613_dim_modernbert_l_splsda_pure_cats_k_star_1_x_star_1.rds"
  )
)

mb_residual_tone <- readRDS(
  file = here(
    "eposcoring/data/model_fits/260613_dim_modernbert_l_splsda_residual_tone_centroid.rds"
  )
)

mb_mixed_class <- readRDS(
  file = here(
    "eposcoring/data/model_fits/260613_dim_modernbert_l_splsda_mixed_cat_centroid.rds"
  )
) 

mb_ablation_residual_tone <- readRDS(
  file = here(
    "eposcoring/data/model_fits/260613_dim_modernbert_l_splsda_residual_tone_centroid_ablate.rds"
  )
)

mb_ablation_pure_cats <- readRDS(
  file = here(
    "eposcoring/data/model_fits/260613_dim_modernbert_l_splsda_pure_categories_centroid_ablate.rds"
  )
)

## DistilRoBERTa base----
drb_pure_cats <- readRDS(
  file = here(
    "eposcoring/data/model_fits/260613_dim_distilroberta_base_splsda_pure_categories_centroid.rds"
  )
)

drb_residual_tone <- readRDS(
  file = here(
    "eposcoring/data/model_fits/260613_dim_distilroberta_base_splsda_residual_tone_centroid.rds"
  )
)

##DistilRoBERTa FT----
drbft_pure_cats <- readRDS(
  file = here(
    "eposcoring/data/model_fits/260613_dim_distilroberta_ft_splsda_pure_categories_centroid.rds"
  )
)

drbft_residual_tone <- readRDS(
  file = here(
    "eposcoring/data/model_fits/260613_dim_distilroberta_ft_splsda_residual_tone_centroid.rds"
  )
)

## Deberta----
deberta_bench_pure_cats <- readRDS(
  file = here(
    "eposcoring/data/model_fits/260607_benchmark_debertav3_mnli_pure_cats.rds"
  )
) 
deberta_bench_pure_cats$nested_cv <- deberta_bench_pure_cats$nested_cv %>%
  unnest(c(y_test, y_pred)) %>%
  mutate(y_test = as.factor(y_test))


###
###
###
###
# Plots----
## Plot error rates - centroid vs. maximum distance ----

plot_error_rates <- function(model, dist_measure, size_adjust = 0){
  # Extract means and sds:
  overall_mean <- model$perf_final_comp$error.rate$overall[, dist_measure]
  ber_mean     <- model$perf_final_comp$error.rate$BER[,     dist_measure]
  
  overall_sd <- apply(model$perf_final_comp$error.rate.all$overall[[dist_measure]], 1, sd)
  ber_sd     <- apply(model$perf_final_comp$error.rate.all$BER[[dist_measure]], 1, sd)
  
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
    scale_y_continuous(limits = c(0.05, 0.25)) + 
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
      # axis.title = element_text(size = 17),
      axis.title.x = element_text(size = 23 + size_adjust, margin = margin(t = 12)),
      axis.title.y = element_text(size = 23 + size_adjust, margin = margin(r = 12)),
      legend.text = element_text(size = 21 + size_adjust),
      legend.position = "top",
      legend.margin = margin(b = -15)
    ) +
    guides(
      color    = guide_legend(keywidth = unit(3.5, "cm")),
      linetype = guide_legend(keywidth = unit(3.5, "cm"))
    )
}

plot_error_rates(model = mb_pure_cats_compare_dists, dist_measure = "centroids.dist", 5)
ggsave(here("eposcoring", "data", "plots", "Error_rates_centroids.dist.pdf"), 
       plot = last_plot(), width = 10, height = 8, units = "in")


plot_error_rates(model = mb_pure_cats_maxdist, dist_measure = "max.dist", 5)
ggsave(here("eposcoring", "data", "plots", "Error_rates_max.dist.pdf"), 
       plot = last_plot(), width = 10, height = 8, units = "in")



## Plot nested CV performance metrics----

plot_metric <- function(models, model_names = NULL, size_adjust = 0,
                              jitter = TRUE, y_min = 0,
                              metric = "balanced_acc") {
  
  labels <- model_names %||% names(models) %||%
    paste0("Model ", seq_along(models))
  
  # Validate recall category against actual data
  if (metric != "balanced_acc") {
    available_cats <- models[[1]]$nested_cv |>
      pull(y_test) |> as.character() |> unique() |> sort()
    
    if (!metric %in% available_cats) {
      stop(sprintf(
        "'%s' not found in y_test. Available categories: %s",
        metric, paste(available_cats, collapse = ", ")
      ))
    }
  }
  
  df <- map2_dfr(models, labels, function(mod, label) {
    
    if (metric == "balanced_acc") {
      mod$nested_cv |>
        distinct(repeat_i, outer_fold, balanced_acc) |>
        transmute(model = label, value = balanced_acc)
    } else {
      mod$nested_cv |>
        filter(as.character(y_test) == metric) |>
        group_by(repeat_i, outer_fold) |>
        summarise(value = mean(as.character(y_pred) == metric), .groups = "drop") |>
        mutate(model = label)
    }
    
  }) |>
    mutate(model = factor(model, levels = labels))
  
  y_label  <- if (metric == "balanced_acc") "Balanced accuracy" else paste0("Recall \u2014 ", metric)
  y_breaks <- seq(y_min, 1, by = 0.1)
  
  p <- df |>
    ggplot(aes(x = model, y = value, fill = model)) +
    geom_boxplot(width = 0.6, outlier.shape = NA, alpha = 0.6) +
    stat_summary(fun = mean, geom = "point", shape = 20,
                 size = 6 + size_adjust, colour = "red", fill = "red",
                 na.rm = TRUE) +
    scale_y_continuous(limits = c(y_min, 1.01), breaks = y_breaks) +
    coord_cartesian(ylim = c(y_min, 1.01)) +
    labs(x = NULL, y = y_label) +
    theme_classic(base_size = 14 + size_adjust) +
    theme(
      axis.text.x        = element_text(size = 13 + size_adjust),
      axis.title.y       = element_text(size = 16 + size_adjust, margin = margin(r = 12)),
      legend.position    = "none",
      panel.grid.major.y = element_line(colour = "grey92", linewidth = 0.3)
    )
  
  if (jitter) {
    p <- p + geom_jitter(
      width = 0.12, size = 1.5 + (size_adjust / 3),
      alpha = 0.2, colour = "grey30",
      na.rm = TRUE
    )
  }
  
  p
}

summarise_metric <- function(models, metric = "balanced_acc", model_names = NULL) {
  labels <- model_names %||% names(models) %||% paste0("Model ", seq_along(models))
  
  map2_dfr(models, labels, function(mod, label) {
    
    vals <- if (metric == "balanced_acc") {
      mod$nested_cv |>
        distinct(repeat_i, outer_fold, balanced_acc) |>
        pull(balanced_acc)
    } else {
      mod$nested_cv |>
        filter(as.character(y_test) == metric) |>
        group_by(repeat_i, outer_fold) |>
        summarise(recall = mean(as.character(y_pred) == metric), .groups = "drop") |>
        pull(recall)
    }
    
    tibble(
      model  = label,
      n      = sum(!is.na(vals)),
      mean   = mean(vals, na.rm = TRUE),
      Q1     = quantile(vals, 0.25, na.rm = TRUE, type = 7),
      median = quantile(vals, 0.50, na.rm = TRUE, type = 7),
      Q3     = quantile(vals, 0.75, na.rm = TRUE, type = 7),
      min    = min(vals, na.rm = TRUE),
      max    = max(vals, na.rm = TRUE)
    )
  }) |>
    mutate(model = factor(model, levels = labels))
}

plot_metrics_grouped <- function(models,
                                 model_names   = NULL,
                                 recall_cats   = NULL,        # e.g. c("Substance", "Tone")
                                 metric_names  = NULL,        # display labels, same order as keys below
                                 metric_colors = NULL,        # one colour per metric (positional or named)
                                 jitter        = TRUE,
                                 y_min         = 0,
                                 size_adjust   = 0,
                                 dodge_width   = 0.8,
                                 separators    = TRUE) {      # dashed lines between models
  
  labels <- model_names %||% names(models) %||%
    paste0("Model ", seq_along(models))
  
  if (is.null(recall_cats)) {
    recall_cats <- models[[1]]$nested_cv |>
      pull(y_test) |> as.character() |> unique() |> sort()
  }
  
  metric_keys <- c("balanced_acc", paste0("recall_", recall_cats))
  if (is.null(metric_names)) {
    metric_names <- c("Balanced accuracy", paste0("Recall \u2014 ", recall_cats))
  }
  names(metric_names) <- metric_keys
  metric_levels <- metric_names[metric_keys]   # display labels in plot order
  
  df <- map2_dfr(models, labels, function(mod, label) {
    
    ba <- mod$nested_cv |>
      distinct(repeat_i, outer_fold, balanced_acc) |>
      transmute(model = label, metric = "balanced_acc", value = balanced_acc)
    
    rec <- map_dfr(recall_cats, function(cat) {
      mod$nested_cv |>
        filter(as.character(y_test) == cat) |>
        group_by(repeat_i, outer_fold) |>
        summarise(value = mean(as.character(y_pred) == cat), .groups = "drop") |>
        transmute(model = label, metric = paste0("recall_", cat), value = value)
    })
    
    bind_rows(ba, rec)
  }) |>
    mutate(
      model  = factor(model, levels = labels),
      metric = factor(metric, levels = metric_keys, labels = metric_levels)
    )
  
  y_breaks <- seq(y_min, 1, by = 0.1)
  pd       <- position_dodge(width = dodge_width)
  
  p <- ggplot(df, aes(x = model, y = value, fill = metric))
  
  ## dashed separators between adjacent models (drawn behind the boxes)
  if (separators && length(labels) > 1) {
    p <- p + geom_vline(
      xintercept = seq_len(length(labels) - 1) + 0.5,
      linetype   = "dashed",
      colour     = "grey70",
      linewidth  = 0.4
    )
  }
  
  p <- p +
    geom_boxplot(width = 0.7, outlier.shape = NA, alpha = 0.6, position = pd) +
    stat_summary(fun = mean, geom = "point", shape = 20,
                 size = 4 + size_adjust, colour = "tomato",
                 position = pd, na.rm = TRUE, show.legend = FALSE) +
    scale_y_continuous(limits = c(y_min, 1.01), breaks = y_breaks) +
    coord_cartesian(ylim = c(y_min, 1.01)) +
    labs(x = NULL, y = NULL, fill = NULL) +
    theme_classic(base_size = 14 + size_adjust) +
    theme(
      axis.text.x        = element_text(size = 13 + size_adjust),
      legend.position    = "top",
      legend.key.size    = unit(0.9, "cm"),          # <- enlarges the boxplot glyphs
      legend.text        = element_text(size = 13 + size_adjust),  # optional: bigger labels
      panel.grid.major.y = element_line(colour = "grey92", linewidth = 0.3)
    )
  
  if (!is.null(metric_colors)) {
    if (is.null(names(metric_colors))) {       # positional -> name by display label
      if (length(metric_colors) != length(metric_levels)) {
        stop(sprintf("metric_colors has %d entries but there are %d metrics.",
                     length(metric_colors), length(metric_levels)))
      }
      names(metric_colors) <- metric_levels
    }
    p <- p + scale_fill_manual(values = metric_colors)
  }
  
  if (jitter) {
    p <- p + geom_point(
      position = position_jitterdodge(jitter.width = 0.15,
                                      dodge.width  = dodge_width),
      size = 1.5 + (size_adjust / 3), alpha = 0.2, colour = "grey30",
      show.legend = FALSE, na.rm = TRUE
    )
  }
  
  p
}

###
###
###
### pure-cat data----

Metric_comp_pure_cats <- plot_metrics_grouped(list(
  "modernBERT"               = mb_pure_cats,
  "DistilRoBERTa"            = drb_pure_cats,
  "DistilRoBERTa FT"         = drbft_pure_cats,
  "Deberta-v3 zero-shot"     = deberta_bench_pure_cats,
  "modernBERT minimal"       = mb_pure_cats_minimal
  ),
  metric_names  = c("Balanced accuracy", "Recall Substance", "Recall Tone"),
  metric_colors = c("grey10",
                    "grey50",
                    "grey90"),
  size_adjust = 5, 
  y_min = 0,
  dodge_width = 0.85)

ggsave(here("eposcoring", "data", "plots", "Nested_cv_metric_comparison_pure_cats.pdf"), 
       plot = Metric_comp_pure_cats, width = 17, height = 8, units = "in")



balanced_acc_pure_cats <- plot_metric(list(
  "modernBERT"               = mb_pure_cats,
  "DistilRoBERTa"            = drb_pure_cats,
  "DistilRoBERTa FT"         = drbft_pure_cats,
  "Deberta-v3 zero-shot"     = deberta_bench_pure_cats,
  "modernBERT minimal"       = mb_pure_cats_minimal
),
size_adjust = 5, y_min = 0, metric = "balanced_acc")

ggsave(here("eposcoring", "data", "plots", "Nested_cv_balanced_acc_pure_cats.pdf"), 
       plot = balanced_acc_pure_cats, width = 7, height = 8, units = "in")


Recall_sub_pure_cats <-  plot_metric(list(
  "modernBERT"               = mb_pure_cats,
  "DistilRoBERTa"            = drb_pure_cats,
  "DistilRoBERTa FT"         = drbft_pure_cats,
  "Deberta-v3 zero-shot"     = deberta_bench_pure_cats,
  "modernBERT minimal"       = mb_pure_cats_minimal
),
size_adjust = 5, y_min = 0, metric = "Substance")

ggsave(here("eposcoring", "data", "plots", "Nested_cv_recall_sub_pure_cats.pdf"), 
       plot = Recall_sub_pure_cats, width = 7, height = 8, units = "in")

Recall_ton_pure_cats <- plot_metric(list(
  "modernBERT"               = mb_pure_cats,
  "DistilRoBERTa"            = drb_pure_cats,
  "DistilRoBERTa FT"         = drbft_pure_cats,
  "Deberta-v3 zero-shot"     = deberta_bench_pure_cats,
  "modernBERT minimal"       = mb_pure_cats_minimal
),
size_adjust = 5, y_min = 0, metric = "Tone")

ggsave(here("eposcoring", "data", "plots", "Nested_cv_recall_ton_pure_cats.pdf"), 
       plot = Recall_ton_pure_cats, width = 7, height = 8, units = "in")


###
###
###
### residual-tone data----

balanced_acc_residual_tone <- plot_metric(list(
  "modernBERT"               = mb_residual_tone,
  "DistilRoBERTa"            = drb_residual_tone,
  "DistilRoBERTa FT"         = drbft_residual_tone
),
size_adjust = 5, y_min = 0, metric = "balanced_acc")

ggsave(here("eposcoring", "data", "plots", "Nested_cv_balanced_acc_residual_tone.pdf"), 
       plot = balanced_acc_residual_tone, width = 7, height = 8, units = "in")


Recall_sub_residual_tone <- plot_metric(list(
  "modernBERT"               = mb_residual_tone,
  "DistilRoBERTa"            = drb_residual_tone,
  "DistilRoBERTa FT"         = drbft_residual_tone
),
size_adjust = 5, y_min = 0, metric = "Substance")

ggsave(here("eposcoring", "data", "plots", "Nested_cv_recall_sub_residual_tone.pdf"), 
       plot = Recall_sub_residual_tone, width = 7, height = 8, units = "in")


Recall_ton_residual_tone <- plot_metric(list(
  "modernBERT"               = mb_residual_tone,
  "DistilRoBERTa"            = drb_residual_tone,
  "DistilRoBERTa FT"         = drbft_residual_tone
),
size_adjust = 5, y_min = 0, metric = "Tone")

ggsave(here("eposcoring", "data", "plots", "Nested_cv_recall_ton_residual_tone.pdf"), 
       plot = Recall_ton_residual_tone, width = 7, height = 8, units = "in")

###
###
###
### ablation data - ablate mask_tokens----
abl_balanced_acc_pure_cats <- plot_metric(list(
  "mBERT"               = mb_pure_cats,
  "mBERT Abl"           = mb_ablation_pure_cats
  ))

ggsave(here("eposcoring", "data", "plots", "Nested_cv_ablation_balanced_acc_pure_cats.pdf"), 
       plot = abl_balanced_acc_pure_cats, width = 7, height = 8, units = "in")


abl_recall_ton_pure_cats <- plot_metric(list(
  "mBERT"               = mb_pure_cats,
  "mBERT Abl"           = mb_ablation_pure_cats
), metric = "Tone")

ggsave(here("eposcoring", "data", "plots", "Nested_cv_ablation_recall_ton_pure_cats.pdf"), 
       plot = abl_recall_ton_pure_cats, width = 7, height = 8, units = "in")


abl_recall_sub_pure_cats <- plot_metric(list(
  "mBERT"               = mb_pure_cats,
  "mBERT Abl"           = mb_ablation_pure_cats
), metric = "Substance")

ggsave(here("eposcoring", "data", "plots", "Nested_cv_ablation_recall_sub_pure_cats.pdf"), 
       plot = abl_recall_sub_pure_cats, width = 7, height = 8, units = "in")



abl_balanced_acc_residual_tone <- plot_metric(list(
  "mBERT (RT)"          = mb_residual_tone,
  "mBERT Abl (RT)"      = mb_ablation_residual_tone
))

ggsave(here("eposcoring", "data", "plots", "Nested_cv_ablation_balanced_acc_residual_tone.pdf"), 
       plot = abl_balanced_acc_residual_tone, width = 7, height = 8, units = "in")


abl_recall_ton_residual_tone <- plot_metric(list(
  "mBERT (RT)"          = mb_residual_tone,
  "mBERT Abl (RT)"      = mb_ablation_residual_tone
), metric = "Tone")

ggsave(here("eposcoring", "data", "plots", "Nested_cv_ablation_recall_ton_residual_tone.pdf"), 
       plot = abl_recall_ton_residual_tone, width = 7, height = 8, units = "in")


abl_recall_sub_residual_tone <- plot_metric(list(
  "mBERT (RT)"          = mb_residual_tone,
  "mBERT Abl (RT)"      = mb_ablation_residual_tone
), metric = "Substance")

ggsave(here("eposcoring", "data", "plots", "Nested_cv_ablation_recall_sub_residual_tone.pdf"), 
       plot = abl_recall_sub_residual_tone, width = 7, height = 8, units = "in")


## Boxplot - pairwise nested CV differences----

plot_balanced_acc_diff <- function(models, jitter = TRUE, size_adjust = 22) {
  
  stopifnot(length(models) == 2)
  
  labels <- names(models)
  
  # Extract fold-level accuracies for each model, then join on the pair key
  df_diff <- map2(models, labels, function(model, label) {
    model$nested_cv %>%
      distinct(repeat_i, outer_fold, balanced_acc) %>%
      # Rename balanced accuracy dynamically with the model label:
      rename(!!label := balanced_acc)
  }) %>%
    # Perform inner join on the model-specific tibbles, compute per-fold diffs:
    reduce(inner_join, by = c("repeat_i", "outer_fold")) %>%
    mutate(diff = .data[[labels[1]]] - .data[[labels[2]]])
  
  # Summary stats for annotation
  med_diff  <- median(df_diff$diff)
  wilcox_p  <- wilcox.test(
    df_diff$diff, 
    mu = 0, 
    exact = FALSE)$p.value

  p <- df_diff %>%
    ggplot(aes(x = 0, y = diff)) +
    geom_hline(yintercept = 0, linetype = "dashed",
               colour = "grey10", linewidth = 1.2) +
    geom_boxplot(width = 0.4, outlier.shape = NA, alpha = 0.7,
                 fill = "#69b3a2") +
    scale_x_continuous(limits = c(-0.25, 0.25)) +
    scale_y_continuous(limits = c(-0.3, 0.2),
                       breaks = scales::pretty_breaks(n = 8)) +
    labs(x = NULL,
         y = "Δ balanced accuracy") +
    theme_classic(base_size = 14 + size_adjust) +
    theme(
      axis.text.x        = element_blank(),
      axis.ticks.x       = element_blank(),
      axis.title.y       = element_text(size = 13 + size_adjust, margin = margin(r = 12)),
      panel.grid.major.y = element_line(colour = "grey92", linewidth = 0.3)
    )
  
  if (jitter) {
    p <- p + geom_jitter(width = 0.08, size = 1.8 + (size_adjust / 4),
                         alpha = 0.55, colour = "grey30")
  }
  
  return(list(
    plot     = p,
    med_diff = med_diff,
    p_value  = wilcox_p
  ))
  
}

# Ablation of mask_token:
plot_diffs_ablation_pure <- plot_balanced_acc_diff(list(
  "mBERT Abl"           = mb_ablation_pure_cats,
  "mBERT"               = mb_pure_cats
))
ggsave(here("eposcoring/data/plots", "plot_diffs_ablation_pure.pdf"),
       plot = plot_diffs_ablation_pure$plot, width = 7, height = 8, device = cairo_pdf)


plot_diffs_ablation_residual <- plot_balanced_acc_diff(list(
  "mBERT Abl"           = mb_ablation_residual_tone,
  "mBERT"               = mb_residual_tone
))
ggsave(here("eposcoring/data/plots", "plot_diffs_ablation_residual.pdf"),
       plot = plot_diffs_ablation_residual$plot, width = 7, height = 8, device = cairo_pdf)


mb_pure_cats$model$loadings$Y
mb_pure_cats$model$loadings$X
###
###
###
###
# Appendix

# Deberta 0-shot vs. EPO with pre-trained:
plot_balanced_acc_diff(list(
  "DRoBERTa"            = drb_pure_cats,
  "mBERT"               = mb_pure_cats
))

plot_balanced_acc_diff(list(
  "DRoBERTa"            = drb_residual_tone,
  "mBERT"               = mb_residual_tone
))

plot_balanced_acc_diff(list(
  "Deberta"             = deberta_bench_pure_cats,
  "mBERT"               = mb_pure_cats
))

plot_balanced_acc_diff(list(
  "Deberta"             = deberta_bench_pure_cats,
  "DRoBERTa"            = drb_pure_cats
))

 plot_balanced_acc_diff(list(
  "DRoBERTa FT"         = drbft_pure_cats,
  "DRoBERTa"            = drb_pure_cats
))

plot_balanced_acc_diff(list(
  "DRoBERTa FT"         = drbft_residual_tone,
  "DRoBERTa"            = drb_residual_tone
))

###
###
###
###
# ---- shared: per-fold, per-class recall in long form
recall_by_fold <- function(models, model_names = NULL) {
  labels <- model_names %||% names(models) %||%
    paste0("Model ", seq_along(models))
  
  purrr::map2_dfr(models, labels, function(model, label) {
    model$nested_cv %>%
      dplyr::mutate(y_test = as.character(y_test)) %>%
      dplyr::group_by(repeat_i, outer_fold, true_class = y_test) %>%
      dplyr::summarise(recall = mean(y_pred == y_test), .groups = "drop") %>%
      dplyr::mutate(model = label)
  })
}

# ---- Wilcoxon signed-rank on paired per-fold recall, per class
wilcox_recall_by_class <- function(models, model_names = NULL) {
  stopifnot(length(models) == 2)
  labels <- model_names %||% names(models) %||%
    paste0("Model ", seq_along(models))
  
  recall_by_fold(models, labels) %>%
    tidyr::pivot_wider(names_from = model, values_from = recall) %>%
    dplyr::mutate(diff = .data[[labels[1]]] - .data[[labels[2]]]) %>%
    dplyr::filter(!is.na(diff)) %>%
    dplyr::group_by(true_class) %>%
    dplyr::group_modify(~{
      wt <- wilcox.test(.x$diff, mu = 0, exact = FALSE)
      tibble::tibble(median_diff = median(.x$diff),
                     W = unname(wt$statistic),
                     p_value = wt$p.value)
    }) %>%
    dplyr::ungroup()
}

# ---- Nadeau–Bengio corrected t (repkfold_ttest), per class
repkfold_recall_by_class <- function(models, model_names = NULL,
                                     n = NULL, n1 = NULL, n2 = NULL,
                                     tailed = c("two", "one"),
                                     greater = NULL) {
  stopifnot(length(models) == 2)
  tailed <- match.arg(tailed)
  labels <- model_names %||% names(models) %||%
    paste0("Model ", seq_along(models))
  
  rec <- recall_by_fold(models, labels)
  k <- dplyr::n_distinct(rec$outer_fold)
  r <- dplyr::n_distinct(rec$repeat_i)
  
  if (is.null(n1) || is.null(n2)) {
    if (is.null(n)) stop("Supply either (n1, n2) or the total sample size n.")
    n2 <- round(n / k); n1 <- n - n2
  }
  
  rec %>%
    dplyr::group_by(true_class) %>%
    dplyr::group_modify(~{
      df_long <- dplyr::transmute(.x, model = model, values = recall,
                                  k = outer_fold, r = repeat_i)
      stopifnot(!any(duplicated(df_long[c("model", "r", "k")])))
      correctR::repkfold_ttest(df_long, n1 = n1, n2 = n2, k = k, r = r,
                               tailed = tailed, greater = greater)
    }) %>%
    dplyr::ungroup()
}

wilcox_recall_by_class(list(
  "mBERT"               = mb_pure_cats,
  "mBERT Abl"           = mb_ablation_pure_cats
))

wilcox_recall_by_class(list(
  "mBERT"               = mb_residual_tone,
  "mBERT Abl"           = mb_ablation_residual_tone
))

# Deberta vs. EPO on pre-trained models:
repkfold_recall_by_class(list(
  "mBERT"               = mb_pure_cats,
  "Deberta"             = deberta_bench_pure_cats
))

wilcox_recall_by_class(list(
  "DRoBERTa"            = drb_pure_cats,
  "DRoBERTa FT"         = drbft_pure_cats
))

wilcox_recall_by_class(list(
  "DRoBERTa"            = drb_residual_tone,
  "DRoBERTa FT"         = drbft_residual_tone
))

wilcox_recall_by_class(list(
  "mBERT"               = mb_pure_cats,
  "Deberta"             = deberta_bench_pure_cats
))

wilcox_recall_by_class(list(
  "DRoBERTa"            = drb_residual_tone,
  "DRoBERTa FT"         = drbft_residual_tone
))

wilcox_recall_by_class(list(
  "mBERT (RT)"          = mb_residual_tone,
  "DRoBERTa (RT)"       = drb_residual_tone
))


## Plot k-tuning----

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

plot_k_tuning(mb_ablation_pure_cats, size_adjust = -4)

## Pure-categories:
plot_k_pure_mb <- plot_k_tuning(mb_pure_cats, size_adjust = -4)
ggsave(here("eposcoring", "data", "plots", "plot_k_pure_mb.pdf"), 
       plot = plot_k_pure_mb, width = 12, height = 6.5, units = "in")

plot_k_pure_drb <- plot_k_tuning(drb_pure_cats, size_adjust = -4, comps = c(1,2,4))
ggsave(here("eposcoring", "data", "plots", "plot_k_pure_drb.pdf"), 
       plot = plot_k_pure_drb, width = 12, height = 6.5, units = "in")

plot_k_pure_drbfr <- plot_k_tuning(drbft_pure_cats, legend_position = c(0.1,0.8), 
                                   size_adjust = -4, comps = c(1,2,8))
ggsave(here("eposcoring", "data", "plots", "plot_k_pure_drbfr.pdf"), 
       plot = plot_k_pure_drbfr, width = 12, height = 6.5, units = "in")

## Residual-tone:
plot_k_res_mb <- plot_k_tuning(mb_residual_tone, size_adjust = -4)
ggsave(here("eposcoring", "data", "plots", "plot_k_res_mb.pdf"), 
       plot = plot_k_res_mb, width = 12, height = 6.5, units = "in")

plot_k_res_drb <- plot_k_tuning(drb_residual_tone, size_adjust = -4, comps = c(1,2,6))
ggsave(here("eposcoring", "data", "plots", "plot_k_res_drb.pdf"), 
       plot = plot_k_res_drb, width = 12, height = 6.5, units = "in")

plot_k_res_drbfr <- plot_k_tuning(drbft_residual_tone, legend_position = c(0.1,0.8), 
                                  size_adjust = -4, comps = c(1,2,4))
ggsave(here("eposcoring", "data", "plots", "plot_k_res_drbfr.pdf"), 
       plot = plot_k_res_drbfr, width = 12, height = 6.5, units = "in")

## Mixed:
plot_k_mixed_mb <- plot_k_tuning(mb_mixed_class, legend_position = c(0.85,0.8), 
                                  size_adjust = -4, comps = c(1,2,4))
ggsave(here("eposcoring", "data", "plots", "plot_k_mixed_mb.pdf"), 
       plot = plot_k_mixed_mb, width = 12, height = 6.5, units = "in")



###
###
###
## Plot score space classification----

plot_score_space <- function(fit, size_adjust = 0, show_background = TRUE){
  model       <- fit$model
  predictions <- fit$predict_data
  eval_tbl    <- fit$eval_tbl
  
  dist = "centroids.dist"
  
  if (show_background) {
    predict_bg <- background.predict(model, comp.predicted = 2,
                                     dist = dist)
    
    base <- plotIndiv(model, comp = 1:2,
                      style      = "ggplot2",
                      group      = model$Y,
                      ind.names  = FALSE,
                      background = predict_bg,
                      legend     = FALSE,
                      plot       = FALSE,
                      alpha      = 0)
    
    # Remove training-data point/text layers; keep only the background fill
    keep <- vapply(base$graph$layers, function(l) {
      !inherits(l$geom, c("GeomPoint", "GeomText"))
    }, logical(1L))
    base$graph$layers <- base$graph$layers[keep]
    
    # Recolour the background fill
    bg_data <- base$graph$layers[[1]]$data
    bg_data$col[bg_data$col == "#388ECC1A"] <- "#bedaed80"
    base$graph$layers[[1]]$data <- bg_data
    
    p <- base$graph +
      scale_fill_identity() +
      new_scale_fill()
  } else {
    # No background: start from an empty ggplot canvas
    p <- ggplot()
  }
  
  # Eval set scores + true labels
  scores <- as.data.frame(predictions$variates[, 1:2])
  colnames(scores) <- c("x", "y")
  scores$true_label <- eval_tbl$true_cat
  
  p +
    geom_point(data = scores,
               aes(x = x, y = y, colour = true_label,
                   fill = true_label, shape = true_label),
               size = 4 + (size_adjust / 4)) +
    scale_shape_manual(values = c("Tone" = 21, "Substance" = 21, "Mixed" = 21),
                       name = NULL) +
    scale_fill_manual(values  = c("Tone" = "yellow2", "Substance" = "steelblue2",
                                  "Mixed" = "white"), name = NULL) +
    scale_color_manual(values = c("Tone" = "orange4", "Substance" = "steelblue4",
                                  "Mixed" = "grey30"), name = NULL) +
    labs(title = NULL, x = expression(t[1]), y = expression(t[2])) +
    theme_classic(base_size = 23 + size_adjust) +
    theme(
      panel.border     = element_rect(colour = "black", fill = NA, linewidth = 0.5),
      panel.grid.major = element_line(colour = "grey85", linewidth = 0.3),
      strip.text       = element_blank(),
      strip.background = element_blank(),
      axis.title.x     = element_text(size = 22 + size_adjust, margin = margin(t = 14)),
      axis.title.y     = element_text(size = 22 + size_adjust, margin = margin(r = 14)),
      legend.position  = "top",
      legend.margin    = margin(b = -10),
      legend.text      = element_text(size = 20 + size_adjust),
    )
}


score_space_mb_pure_cats  <- plot_score_space(fit = mb_pure_cats)
ggsave(here("eposcoring", "data", "plots", "score_space_mb_pure_cats.pdf"), 
       plot = score_space_mb_pure_cats, width = 10, height = 8, units = "in")

score_space_mb_pure_cats  <- plot_score_space(fit = drb_pure_cats)
ggsave(here("eposcoring", "data", "plots", "score_space_mb_pure_cats.pdf"), 
       plot = score_space_mb_pure_cats, width = 10, height = 8, units = "in")

score_space_mb_residual_tone <- plot_score_space(fit = mb_residual_tone)
ggsave(here("eposcoring", "data", "plots", "score_space_mb_residual_tone.pdf"), 
       plot = score_space_mb_residual_tone, width = 10, height = 8, units = "in")

score_space_mb_mixed_class   <- plot_score_space(fit = mb_mixed_class, 
                                                 show_background  = FALSE,
                                                 size_adjust = 8)
ggsave(here("eposcoring", "data", "plots", "score_space_mb_mixed_class.pdf"), 
       plot = score_space_mb_mixed_class, width = 10, height = 8, units = "in")

###
###
###
## Plot correlations----

## --- Recommended: correlation loadings on t_1 (replicates plotVar's quantity) ---
## plotVar plots cor(X, variates$X). For K = 1 there is only t_1, so each
## variable has a single coordinate in [-1, 1].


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

correlation_loadings_mb_pure_cats <- plot_corr_loadings(
  mb_pure_cats, size_adjust = 4, inclusion_min = 0.25, inclusion_max = 0.85)
ggsave(here("eposcoring", "data", "plots", "correlation_loadings_mb_pure_cats.pdf"), 
       plot = correlation_loadings_mb_pure_cats, width = 14, height = 6, units = "in")


correlation_loadings_mb_minimal <- plot_corr_loadings(
  mb_pure_cats_k_x_1, size_adjust = 3, inclusion_min = 0.25, inclusion_max = 1)
ggsave(here("eposcoring", "data", "plots", "correlation_loadings_mb_minimal.pdf"), 
       plot = correlation_loadings_mb_minimal, width = 14, height = 6, units = "in")


## Plot stability of feature selection----

plot_feature_stability <- function(model, fit_y_axis = -1, size_adjust = 0, skip_legend = FALSE) {
  stable <- model$perf_final$features$stable$comp1
  
  df_stable <- data.frame(
    feature   = names(stable),
    stability = as.numeric(stable)
  ) %>% arrange(stability)
  
  df_stable$feature <- factor(df_stable$feature, levels = df_stable$feature)
  df_stable$group   <- ifelse(grepl("^Ton", df_stable$feature), "Tone", "Substance")
  
  ggplot(df_stable, aes(x = feature, y = stability, fill = group, color = group)) +
    geom_col(width = 0.7) +
    scale_fill_manual(values  = c("Tone" = "orange1", "Substance" = "steelblue4"), name = NULL) +
    scale_color_manual(values = c("Tone" = "orange1", "Substance" = "steelblue4"), name = NULL) +
    scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
    scale_x_discrete(expand = expansion(add = fit_y_axis)) +
    coord_flip() +
    labs(x = NULL, y = "Stability frequency") +
    theme_classic(base_size = 13 + size_adjust) +
    theme(
      axis.text.y        = element_text(size = 10 + size_adjust),
      axis.title.x       = element_blank(),
      legend.position    = if (skip_legend) "none" else "top",
      panel.grid.major.x = element_line(colour = "grey45", linewidth = 0.3),
      panel.grid.minor   = element_blank()
    )
}

feat_stabil_mb_pure_cats <- plot_feature_stability(
  mb_pure_cats, fit_y_axis = -1, size_adjust = 10)

n_feat <- length(mb_pure_cats$perf_final$features$stable$comp1)
ggsave(here("eposcoring", "data", "plots", "feat_stabil_mb_pure_cats.pdf"), 
       plot = feat_stabil_mb_pure_cats, width = 6, height = max(4, n_feat * 0.45), dpi = 300)

feat_stabil_mb_pure_cats_k_x_1 <- plot_feature_stability(
  mb_pure_cats_minimal, fit_y_axis = 0.5, size_adjust = 13, skip_legend = T)
n_feat <- length(mb_pure_cats_k_x_1$perf_final$features$stable$comp1)
ggsave(here("eposcoring", "data", "plots", "feat_stabil_mb_pure_cats_minimal.pdf"), 
       plot = feat_stabil_mb_pure_cats_k_x_1, width = 8, height = 4, dpi = 300)


###
###
###
###
# Tables----

## Tabulate stability of feature selection----

tab_feature_stability <- function(model, file, n_folds = 5, abs_vals = FALSE){
  
  freq_vector <- model$perf_final$features$stable$comp
  axis_names  <- names(freq_vector)
  
  if(isTRUE(abs_vals)){
    n_runs        <- length(
      model$perf_final$error.rate.all$BER$centroids.dist) * n_folds
    freq_vector   <- freq_vector * n_runs 
  }
  
  ifelse(isTRUE(abs_vals), digits <- 0, digits <- 3)
  
  freq_vals  = formatC(as.numeric(freq_vector),
                       format = "f",
                       digits = digits)
  
  tab_tbl <- tibble(axis_names, freq_vals) %>%
    rename(
      Features = axis_names,
      Frequ.   = freq_vals
    )
  
  xt <- xtable(
    tab_tbl,
    caption = "Feature selection frequencies",
    label = "tab:feature_selection_stability"
  )
  
  print(
    xt,
    include.rownames  = FALSE,
    sanitize.text.function = identity,
    booktabs          = TRUE,
    caption.placement = "top",
    file              = file
  )
}

tab_feature_stability(
  mb_pure_cats, 
  file = here("eposcoring/data/tables", "tab_feature_stability_mb_pure_cats.tex")
)
  
tab_feature_stability(
  mb_pure_cats_minimal, 
  file = here("eposcoring/data/tables", "tab_feature_stability_mb_pure_cats_minimal.tex"),
  abs_vals = T
)

## Tabulate w_k----

weights_table <- function(model, comp = 1){

  # Recover which class sits at which end of the loading spectrum:
  y_weight <- model$loadings$Y[, comp]
  print(y_weight)
  # The class with pos Y loading is associated with pos X loadings and vice versa
  
  pos_class <- names(which.max(y_weight))
  neg_class <- names(which.min(y_weight))
  
  cat("Positive loadings  ->", pos_class, "\n")
  cat("Negative loadings  ->", neg_class, "\n")
  
  # --- 2. Build the table of final-model weights ---
  x_weight <- model$loadings$X[, comp]
  x_weight <- x_weight[x_weight != 0]           # only keep non-zero features
  
  df <- data.frame(
    Feature  = names(x_weight),
    Weight   = as.numeric(x_weight),
    Class    = ifelse(x_weight > 0, pos_class, neg_class),
    row.names = NULL
  )
  df <- df[order(df$Weight), ]
  
  # --- 3. Emit LaTeX ---
  tab <- xtable(
    df,
    caption = paste0("Final-model loading weights for component ", comp,
                     ". Positive weights are associated with class \\textit{",
                     pos_class, "}, negative weights with class \\textit{",
                     neg_class, "}."),
    label   = "tab:loadings_comp1",
    digits  = c(0, 0, 4, 0)              # row, Feature, Weight, Class
  )
}


tab <- weights_table(mb_pure_cats)

print(
  tab,
  include.rownames = FALSE,
  caption.placement = "top",
  booktabs = TRUE,
  file = here("eposcoring", "data", "tables", "loadings_comp1.tex")
)

## Overall accuracy

mb_pure_cats$nested_cv %>%
  summarise(error = mean(y_test != y_pred))


## Tabulate per-class metrics for best-in-class model----

compute_per_class_metrics <- function(model_list) {
  
  labels <- names(model_list)
  
  per_split <- map2_dfr(model_list, labels, function(model, label) {
    model$nested_cv %>%
      mutate(
        repeat_i,
        y_test = as.character(y_test),
        y_pred = as.character(y_pred)
      ) %>%
      group_by(repeat_i, outer_fold, class = y_test) %>%
      summarise(
        recall  = mean(y_pred == y_test),  # per-class accuracy = recall
        support = n(),                     # test samples of this class in repeat
        .groups = "drop"
      ) %>%
      mutate(model = label, .before = 1)
  }) %>%
    mutate(model = factor(model, levels = labels))
  
  per_split_ba <- per_split %>%
  group_by(model, repeat_i, outer_fold) %>%
  summarise(bal_acc = mean(recall), .groups = "drop")   # one BA per split

  summary_ba <- per_split_ba %>%
    group_by(model) %>%
    summarise(
      balanced_acc = mean(bal_acc),
      sd_balacc    = sd(bal_acc),
      n_splits     = n(),
      .groups      = "drop"
    )

  summary_recall <- per_split %>%
    group_by(model, class) %>%
    summarise(
      mean_recall = mean(recall),
      sd_recall   = sd(recall),
      n_repeats   = n(),
      mean_support = mean(support),         # avg per-repeat support, for calibration
      .groups     = "drop"
    ) 
  
  list(
    per_split = per_split, 
    summary_ba = summary_ba, 
    summary_recall = summary_recall)
}

metrics_pure_cats <- compute_per_class_metrics(list(
  "modernBERT"            = mb_pure_cats,
  "DistilRoBERTa"         = drb_pure_cats,
  "DistilRoBERTa FT"      = drbft_pure_cats,
  "DeBERTa-v3 zero-shot "  = deberta_bench_pure_cats
))

metrics_residual_tone <- compute_per_class_metrics(list(
  "modernBERT"            = mb_residual_tone,
  "DistilRoBERTa"         = drb_residual_tone,
  "DistilRoBERTa FT"      = drbft_residual_tone
))

metrics_mixed <- compute_per_class_metrics(list(
  "modernBERT"            = mb_mixed_class
))


export_per_class_table <- function(metrics,
                            classes = c("Substance", "Tone", "Mixed"),
                            digits  = 3,
                            file    = NULL) {
  
  fmt <- paste0("%.", digits, "f")
  
  # [t] = top-align so mean sits flush with model name in the same row
  make_cell <- function(mean, sd) {
    sprintf("\\makecell[t]{%s\\%% \\\\ (%s pp)}",
            sprintf(fmt, mean * 100),
            sprintf(fmt, sd * 100))
  }
  
  bal_df <- metrics$summary_ba %>%
    distinct(model, balanced_acc, sd_balacc) %>%
    mutate(bal_cell = make_cell(balanced_acc, sd_balacc)) %>%
    dplyr::select(model, bal_cell)
  
  recall_df <- metrics$summary_recall %>%
    mutate(cell = make_cell(mean_recall, sd_recall)) %>%
    dplyr::select(model, class, cell) %>%
    pivot_wider(names_from = class, values_from = cell) %>%
    { bind_cols(
      dplyr::select(., Model = model),
      map_dfc(set_names(classes), \(cl)
              tibble(!!cl := if (cl %in% names(.)) .[[cl]] else NA_character_))
    ) } %>%
    mutate(across(all_of(classes), \(x) replace_na(x, "--")))
  
  df <- recall_df %>%
    left_join(bal_df, by = c("Model" = "model")) %>%
    dplyr::select(Model, `Balanced Acc.` = bal_cell, all_of(classes))
  
  present_classes <- intersect(classes, names(df))
  n_recall        <- length(present_classes)
  recall_start    <- 3                          # col 1 = Model, col 2 = Bal.Acc.
  recall_end      <- recall_start + n_recall - 1
  
  # Two-line header: "Recall" spanner on line 1, class names on line 2
  add_hdr <- list(
    pos     = list(0),
    command = paste0(
      "Model & Balanced Acc. & ",
      "\\multicolumn{", n_recall, "}{c}{Recall} \\\\\n",
      "\\cmidrule(lr){", recall_start, "-", recall_end, "}\n",
      " & & ", paste(present_classes, collapse = " & "), " \\\\\n",
      "\\midrule\n"
    )
  )
  
  tab <- xtable(
    as.data.frame(df),
    caption = paste("Per-class recall and balanced accuracy from nested cross-validation.",
                    "Values are mean with SD across repeats shown below in parentheses."),
    label   = "tab:per_class_acc",
    align   = c("l", "l", rep("c", 1 + n_recall))
  )
  
  print(tab,
        include.rownames       = FALSE,
        include.colnames       = FALSE,      # suppress default header; we inject our own
        caption.placement      = "top",
        booktabs               = TRUE,
        add.to.row             = add_hdr,
        NA.string              = "--",
        sanitize.text.function = identity,
        file = if (is.null(file)) "" else file)
  
  invisible(df)
}

export_per_class_table(metrics_pure_cats, 
                  file = here("eposcoring", "data", "tables", "per_class_metrics_pure_cats.tex"), 
                  digits = 1,
                  classes = c("Substance", "Tone"))


export_per_class_table(metrics_residual_tone, 
                  file = here("eposcoring", "data", "tables", "per_class_metrics_residual_tone.tex"), 
                  digits = 1,
                  classes = c("Substance", "Tone"))


export_per_class_table(metrics_mixed, 
                  file = here("eposcoring", "data", "tables", "per_class_metrics_mixed.tex"), 
                  digits = 1,
                  classes = c("Substance", "Tone", "Mixed"))


## Confusion matrix for 3-category classifier----


average_confusion_matrix <- function(model, cat_order) {
  splits <- model$nested_cv %>%
    mutate(
      repeat_i, outer_fold,
      y_test = factor(as.character(y_test), levels = cat_order),
      y_pred = factor(as.character(y_pred), levels = cat_order)
    ) %>%
    group_split(repeat_i, outer_fold)
  
  mats <- map(splits, function(s) {
    tab <- table(Prediction = s$y_pred, Reference = s$y_test)
    prop.table(tab, margin = 2)          # P(pred | true) within this split
  })
  
  Reduce(`+`, mats) / length(mats)        # mean over splits
}


write_confusion_matrix <- function(model,
                                   out_path,
                                   cat_order = c("Substance", "Tone", "Mixed"),
                                   caption = paste0(
                                     "Column-normalised confusion matrix for the three-class ",
                                     "EPO classifier (\\textsc{ModernBERT} backbone). Columns ",
                                     "sum to $100\\,\\%$; diagonal entries correspond to ",
                                     "per-class recall."
                                   ),
                                   label = "confusion_matrix_mixed") {
  
  props <- average_confusion_matrix(model, cat_order)
  
  display_nums <- matrix(
    sprintf("%.1f\\%%", props * 100),
    nrow     = nrow(props),
    dimnames = dimnames(props)
  )
  
  tex <- kable(
    display_nums,
    format   = "latex",
    booktabs = TRUE,
    escape   = FALSE,
    align    = "r",
    caption  = caption,
    label    = label
  )
  
  dir.create(dirname(out_path), recursive = TRUE, showWarnings = FALSE)
  writeLines(tex, out_path)
  
  invisible(tex)
}


write_confusion_matrix(
  model = mb_mixed_class,
  out_path  = here("eposcoring", "data", "tables", "confusion_matrix_mixed_new.tex")
)



# Appendix tables:----
## Mixed Class:----
# Model Selection CV:
mb_mixed_class$tune_res$choice.ncomp$ncomp
mb_mixed_class$tune_res$choice.keepX
mb_mixed_class$tune_res$error.rate
mb_mixed_class$tune_res$error.rate.class
# error rate for each level of Y and for each component computed with the optimal keepX

# Nested CV:
test <- mb_mixed_class$nested_cv %>%
  distinct(repeat_i, outer_fold, .keep_all = T) %>%
  select(-c(keepX_f, y_test, y_pred)) #%>%
  
hist(test$best_k)

## Pure Cats:----
mb_pure_cats$tune_res$choice.ncomp$ncomp
mb_pure_cats$tune_res$choice.keepX
mb_pure_cats$tune_res$error.rate
mb_pure_cats$tune_res$error.rate.class

# Nested CV:
test <- mb_pure_cats$nested_cv %>%
  distinct(repeat_i, outer_fold, .keep_all = T) %>%
  select(-c(keepX_f, y_test, y_pred)) #%>%

hist(test$best_k)


mb_mixed_class$tune_res$choice.keepX
mb_mixed_class$tune_res$error.rate
mb_mixed_class$tune_res$error.rate.class



format_tune_block <- function(tune_res, digits = 3) {
  err   <- tune_res$error.rate          # keepX x ncomp : mean BER
  errc  <- tune_res$error.rate.class    # class  x ncomp : per-class error
  kstar <- tune_res$choice.ncomp$ncomp  # selected number of components
  K     <- ncol(err)
  keepX <- rownames(err)                # keepX grid (character)
  
  ## optimal keepX per component: full-precision argmin (== choice.keepX)
  best  <- apply(err, 2L, which.min)
  xstar <- as.integer(keepX)[best]
  
  ## rounded display grid (dims/dimnames preserved)
  grid <- err
  grid[] <- formatC(err, format = "f", digits = digits)
  
  ## emphasise the per-component optimum for k = 1..k*; k* in bold-italic
  for (j in seq_len(K)) if (j <= kstar) {
    i <- best[j]
    grid[i, j] <- if (j == kstar)
      sprintf("\\textbf{\\textit{%s}}", grid[i, j])
    else
      sprintf("\\textbf{%s}", grid[i, j])
  }
  
  ## visual gap between the grid and the summary rows
  grid[nrow(grid), K] <- paste0(grid[nrow(grid), K], " \\vspace{0.5em}")
  
  ## per-class error rows (read at the optimal keepX path)
  recall <- errc
  recall[] <- formatC(errc, format = "f", digits = digits)
  
  body <- rbind(grid, as.character(xstar), recall)
  rownames(body) <- c(keepX, "$x^*_k$", paste("Recall", rownames(errc)))
  colnames(body) <- as.character(seq_len(K))
  body
}

## Tabulate model selection CV:----
## One table per model.
tune_table <- function(tune_res, model_name, digits = 3, caption = NULL, label = NULL) {
  blk <- format_tune_block(tune_res, digits)
  df  <- data.frame(rowlab = rownames(blk$body), blk$body, check.names = FALSE)
  n   <- blk$n_keepX
  if (is.null(caption))
    caption <- sprintf(paste(
      "Inner-loop model selection (\\texttt{mixOmics::tune.splsda}) for %s.",
      "Rows of the upper block are candidate keepX levels, columns the number of sPLS-DA",
      "components $k$; entries are the mean balanced error rate (BER) over the inner folds.",
      "The selected keepX per component is in \\textbf{bold}; the \\textbf{\\textit{bold-italic}}",
      "entry marks the selected $(k^{\\star},\\,\\text{keepX}^{\\star})$, here $k^{\\star}=%d$.",
      "Columns with $k>k^{\\star}$ are shown for completeness only."),
      model_name, blk$ncomp_sel)
  
  kbl(df, format = "latex", booktabs = TRUE, escape = FALSE, row.names = FALSE,
      align = c("l", rep("r", ncol(blk$body))),
      col.names = c("", colnames(blk$body)),
      caption = caption, label = label, linesep = "") |>
    add_header_above(c(" " = 1, "Number of sPLS-DA components $k$" = ncol(blk$body)), escape = FALSE) |>
    pack_rows("Balanced error rate (BER) by keepX", 1,     n,     escape = FALSE) |>
    pack_rows("Selected sparsity",                  n + 1, n + 1, escape = FALSE) |>
    pack_rows("Class-wise error rate",              n + 2, n + 3, escape = FALSE) |>
    kable_styling(latex_options = "hold_position")
}

## All models in one table (one panel per model).
## Assumes a common keepX grid and a common max. component count.


tune_table_combined <- function(tune_list, digits = 3,
                                caption = NULL, label = NULL,
                                first_gap = "0.3em", block_gap = "1em") {
  bodies <- lapply(tune_list, format_tune_block, digits = digits)
  K      <- ncol(bodies[[1L]])
  
  df_block <- function(b) {
    out <- data.frame(x = rownames(b), b,
                      check.names = FALSE, stringsAsFactors = FALSE)
    rownames(out) <- NULL
    out
  }
  df <- do.call(rbind, lapply(bodies, df_block))
  rownames(df) <- NULL
  
  sizes  <- vapply(bodies, nrow, integer(1L))
  starts <- cumsum(c(1L, head(sizes, -1L)))
  ends   <- cumsum(sizes)
  
  kt <- kbl(df, format = "latex", booktabs = TRUE, escape = FALSE,
            row.names = FALSE, align = c("l", rep("r", K)),
            col.names = c("\\hspace{1em} $x$", colnames(bodies[[1L]])),
            linesep = "") |>
    add_header_above(c(" " = 1L,
                       "Number of sPLS-DA components $k$" = K),
                     escape = FALSE)
  
  for (m in seq_along(bodies))
    kt <- pack_rows(kt, names(tune_list)[m], starts[m], ends[m],
                    escape = FALSE,
                    latex_gap_space = if (m == 1L) first_gap else block_gap)
  
  ## --- assemble the full-width float: label on top, caption at the bottom ---
  tab <- as.character(kt)
  tab <- sub("\\begin{tabular}{", "\\begin{tabular}[t]{", tab, fixed = TRUE)
  
  paste0(
    "\\begin{table*}\n",
    if (!is.null(label))   sprintf("\\label{%s}\n", label) else "",
    "\\centering\n",
    tab, "\n",
    if (!is.null(caption)) sprintf("\\caption{%s}\n", caption) else "",
    "\\end{table*}\n"
  )
}

cat(tune_table_combined(
  list(
    "ModernBERT-large"                          = mb_residual_tone$tune_res,
    "DistilRoBERTa-base"                        = drb_residual_tone$tune_res,
    "DistilRoBERTa-base (sentiment fine-tuned)" = drbft_residual_tone$tune_res
  ),
  caption = "Results of model selection CV (mixomics function \\texttt{tune.splsda} on pure-category data. Elements show per-configuration mean balanced accuracies and class-recalls over 125 runs.",
  label   = "tab:tune_splsda_pure"))


cat(tune_table_combined(
  list(
    "ModernBERT-large"                          = mb_mixed_class$tune_res
  ),
  caption = "Results of model selection CV (mixomics function \\texttt{tune.splsda} on three-class data. Elements show per-configuration mean balanced accuracies and class-recalls over 125 runs.",
  label   = "tab:tune_splsda_mixed"))

## Table 1:----

data_pure_cats <- read_csv(
  paste0(data_dir, "/out_val/260521_label_data_out_cv_pure_categories.csv")) 

data_residual_tone <- read_csv(
  paste0(data_dir, "/out_val/260521_label_data_out_cv_residual_tone.csv")) 

data_three_cat <- read_csv(
  paste0(data_dir, "/out_val/260521_label_data_out_cv_include_mixed.csv")) 

data_summary_pure_cats <- data_pure_cats %>%
  group_by(true_cat) %>%
  summarise(pure_cats = n())
  
data_summary_residual_tone <- data_residual_tone %>%
  group_by(true_cat) %>%
  summarise(residual_tone = n())

data_summary_three_cat <- data_three_cat %>%
  group_by(true_cat) %>%
  summarise(three_cat = n())

summary_table <- left_join(
  data_summary_three_cat, data_summary_pure_cats, by = join_by(true_cat)) %>%
  left_join(data_summary_residual_tone, by = join_by(true_cat)) %>%
  mutate(
    true_cat = factor(true_cat, levels = c("Substance", "Tone", "Mixed"))
  ) %>%
  relocate(true_cat, pure_cats, residual_tone, three_cat) %>%
  arrange(true_cat) %>%
  bind_rows(
    tibble(
      true_cat = factor("N"),
      pure_cats = 400L,
      residual_tone = 400L,
      three_cat = 400L
    )
  )

summary_table %>%
  kable(
    format = "latex",
    booktabs = TRUE,
    col.names = c("Category", "Pure Cats", "Residual Tone", "Three Cat"),
    escape = FALSE
  ) %>%
  write(here("eposcoring/data/tables", "/table_1.tex"))

## Zero-shot hypotheses----

library(jsonlite)

# --- 1. Load JSON ------------------------------------------------------------
# Point this at your actual file, or use fromJSON(txt = '...') if pasting
# the JSON as a string directly.
json_path <- here("eposcoring/data/model_fits", "260605_deberta_zeroshot_label_maps.json")
lm <- fromJSON(json_path, simplifyVector = FALSE)$label_maps

# --- 2. Build a tidy table -----------------------------------------------------
# For each candidate_set, pull the raw label whose value is "Substance" and
# the one whose value is "Tone". Matching on value (not position) makes this
# robust even if the stated convention is ever violated in the JSON.
label_tbl <- imap_dfr(lm, function(map, candidate_set) {
  vals  <- unlist(map)
  subst <- names(vals)[vals == "Substance"]
  tone  <- names(vals)[vals == "Tone"]
  tibble(
    candidate_set   = candidate_set,
    substance_label = subst,
    tone_label      = tone
  )
})

# --- 3. Cosmetic touches for LaTeX ----------------------------------------------
label_tbl_tex <- label_tbl %>%
  arrange(candidate_set) %>%
  select(-candidate_set) %>%
  mutate(
    substance_label = tools::toTitleCase(substance_label),
    tone_label      = tools::toTitleCase(tone_label)
  ) %>%
  rename(
    `Substance Label` = substance_label,
    `Tone Label`       = tone_label
  )

# --- 4. Emit booktabs-style LaTeX table ------------------------------------------
tex <- xtable(
  label_tbl_tex,
  caption = "Mapping from zero-shot candidate labels to Substance/Tone classes.",
  label   = "tab:label_maps",
  align   = c("l", "l", "l")
)

print(
  tex,
  include.rownames       = FALSE,
  booktabs                = TRUE,
  caption.placement       = "top",
  sanitize.text.function  = identity,   # underscores already escaped above
  file                    = here("eposcoring/data/tables", "deberta_zeroshot_label_maps_table.tex")
)
