# Reads cached embeddings produced by embed_and_cache_polar_pairs /
# embed_and_cache_cv_sentences, constructs the differential embedding matrix,
# runs ::splsda model including cv hyperparameter tuning, 
# estimates generalization with nested CV,
# returns a named list.

library(mixOmics)
library(reticulate)
library(ggplot2)
library(here)
source(here::here("eposcoring", "r", "utils.R"))


# ---------------------------------------------------------------------------
# run_splsda_cv
# ---------------------------------------------------------------------------


run_splsda_cv <- function(
  polar_emb_path,
  cv_emb_path,
  eval_tbl_path,
  polar_cats,
  id_col,
  classifier         = "splsda",
  compare_dists      = FALSE,
  dist_measure       = "centroids.dist",
  run_nested_cv      = TRUE,
  test_keepX         = c(1,2,3,5,8,12,15,20,30,40),
  max_k              = 8L,
  x_final_fit        = NULL,
  k_final_fit        = NULL,
  class_levels       = NULL,
  n_inner_splits     = 3L,
  n_outer_splits     = 5L,
  n_folds_tuning     = 5L,
  nrepeat_cv         = 10L,
  nrepeat_inner      = 5L,
  nrepeat_final      = 25L,
  max_pls_components = NULL,
  class_ratio_train  = c(1, 1),
  seed               = 20L,
  oversample_mnrty   = FALSE
) {

  # ---- 0. Sanity checks on arguments --------------------------------------
  if (!classifier %in% c("splsda"))
    stop(sprintf("classifier must be 'splsda'; got '%s'.", classifier))
  if (length(polar_cats) != 2L)
    stop("polar_cats must have exactly 2 elements (the projection poles).")
  if (is.null(class_levels)) class_levels <- polar_cats
  if (length(class_levels) < 2L)
    stop("class_levels must have at least 2 elements.")

  # ---- 1. Load cached embeddings & compute related variables --------------
  np         <- reticulate::import("numpy")
  polar_data <- np$load(polar_emb_path)
  pos_embs   <- as.matrix(polar_data[["pos_embs"]])   # (n_pairs, emb_dim)
  neg_embs   <- as.matrix(polar_data[["neg_embs"]])   # (n_pairs, emb_dim)
  cv_records <- np$load(cv_emb_path, allow_pickle = FALSE)
  cv_ids     <- as.vector(cv_records["id"])           # length n_sentences
  cv_embs    <- as.matrix(cv_records["emb"])          # (n_sentences, emb_dim)
  # Get metadata on polar embeddings and print:
  n_pairs    <- nrow(pos_embs)
  emb_dim    <- ncol(pos_embs)
  pair_names <- tryCatch(as.character(polar_data[["pair_names"]]),
                         error = function(e) NULL)
  cat(sprintf("[run_plsda_cv] loaded  polar: %d pairs × %d dim  |  cv: %d × %d\n",
              n_pairs, emb_dim, nrow(cv_embs), ncol(cv_embs)))


  # ---- 2. Differential embedding matrix (form row-normalized projection basis) -
  # row-l2-normalize projection matrix:
  diff_mat <- pos_embs - neg_embs                                  # (n_pairs, emb_dim)
  P <- sweep(diff_mat, 1, sqrt(rowSums(diff_mat^2)), "/")


  # ---- 3. Consistency checks on cv labels & cv embeddings ---------------
  label_map <- make_label_map(class_levels)   # class_levels[i] → (i - 1L)
  eval_tbl  <- read.csv(eval_tbl_path, stringsAsFactors = FALSE)
  if (!id_col %in% names(eval_tbl))
    stop(sprintf("id_col '%s' not found in eval_tbl columns: %s",
                 id_col, paste(names(eval_tbl), collapse = ", ")))

  # Consistency check on labels in cv data and class_levels:
  unknown <- setdiff(unique(eval_tbl$true_cat), class_levels)
  if (length(unknown) > 0L)
    stop(sprintf("eval_tbl$true_cat has labels not in class_levels: %s",
                 paste(unknown, collapse = ", ")))

  # Consistency check on ids of cv eval_tbl and cv embeddings:
  eval_ids    <- eval_tbl[[id_col]]
  missing_ids <- setdiff(eval_ids, cv_ids)
  if (length(missing_ids) > 0L)
    stop(sprintf("eval_tbl[[%s]] has %d ids not in cached cv_ids; first: %s",
                 id_col, length(missing_ids),
                 paste(head(missing_ids, 5), collapse = ", ")))

  row_lookup <- match(eval_ids, cv_ids)
  cv_subset  <- cv_embs[row_lookup, , drop = FALSE]                    # (n_eval, emb_dim)
  cv_subset  <- sweep(cv_subset, 1, sqrt(rowSums(cv_subset^2)), "/")   # row-l2-normalize cv data
  X_cv       <- cv_subset %*% t(P)                                     # (n_eval, n_pairs)
  X_cv       <- sweep(X_cv, 1, sqrt(rowSums(X_cv^2)), "/")
  if (!is.null(pair_names) && length(pair_names) == ncol(X_cv)) {
    colnames(X_cv) <- make.names(pair_names, unique = TRUE)
  } else {
    colnames(X_cv) <- paste0("X", seq_len(ncol(X_cv)))
  }
  y_cv      <- factor(eval_tbl$true_cat, levels = class_levels)


  # ---- 4. Helper: .oversample (closes over class_ratio_train + seed) -------------
  .oversample <- function(X, y) {
    if (length(class_levels) > 2L) return(list(X = X, y = as.character(y)))
    oversample_minority(X, as.character(y), class_ratio = class_ratio_train, seed = seed)
  }


  # ---- 5. Helper: max component count for a training set -------------------
  .max_k <- function(n_train) {
    k <- min(n_pairs, n_train - 1L)
    if (!is.null(max_pls_components)) k <- min(k, max_pls_components)
    max(k, 1L)
  }


  # ---- 6. Helper: fit splsda ---------------------------------------
  .fit_model <- function(X_tr, y_tr, K, keepX = NULL) {
    y_fac <- factor(as.character(y_tr), levels = class_levels)
    splsda(X_tr, y_fac, ncomp = K, keepX = keepX)
  }


  # ---- 7. Helper: predict using a distance metric --------------------------
  .predict_labels <- function(model, X_te, dist = dist_measure, K) {
    pred_obj  <- predict(model, newdata = X_te)
    class_mat <- pred_obj$class[[dist]]   # matrix: n_test × ncomp
    as.character(class_mat[, K])          # last component = K
  }


  # ---- 8. Inner CV for plsda: select K by balanced accuracy ----------------
  .inner_cv <- function(X_tr, y_tr) {
    if (is.null(max_k)) max_k <- .max_k(nrow(X_tr))
    folds_i <- stratified_kfold(as.character(y_tr), n_splits = n_inner_splits, seed = NULL)
    rows <- lapply(seq_len(max_k), function(K) {
      scores <- vapply(folds_i, function(fold) {
        if (isTRUE(oversample_mnrty)) {        
          os <- .oversample(X_tr[fold$train_idx, , drop = FALSE],
                            y_tr[fold$train_idx])
          X_tr <- os$X
          y_tr <- factor(os$y, levels = class_levels)
        }
        tryCatch({
          m   <- .fit_model(os$X, factor(os$y, levels = class_levels), K)
          prd <- .predict_labels(m, X_tr[fold$test_idx, , drop = FALSE], K = K)
          balanced_accuracy(as.character(y_tr[fold$test_idx]), prd)
        }, error = function(e) {
          NA_real_
        })
      }, numeric(1L))
      cat(sprintf("  K=%d  fold_scores: %s\n", K,
            paste(round(scores, 3), collapse = ", ")))
      data.frame(K = K,
                 mean_balanced_acc = mean(scores, na.rm = TRUE),
                 std_balanced_acc  = sd(scores,   na.rm = TRUE))
    })
    tbl    <- do.call(rbind, rows)
    k_star <- tbl$K[which.max(tbl$mean_balanced_acc)]
    list(k_star = k_star, cv_table = tbl)
  }


  # ---- 9. Inner CV for splsda (via mixOmics::tune.splsda; picks K + keepX) ----
  .tune_splsda <- function(X_tr, y_tr, seed, nrepeat, n_folds) {
    y_fac <- factor(as.character(y_tr), levels = class_levels)
    tune_res <- tune.splsda(
      X_tr, y_fac,
      ncomp       = max_k,
      test.keepX  = test_keepX,
      validation  = "Mfold",
      folds       = n_folds,
      nrepeat     = nrepeat,
      measure     = "BER",
      dist        = dist_measure,
      progressBar = FALSE,
      BPPARAM     = BiocParallel::SerialParam()
    )
    # mixOmics == 6.24 returns choice.ncomp as list(ncomp=, stable=)
    raw_ncomp  <- tune_res$choice.ncomp
    best_ncomp <- as.integer(if (is.list(raw_ncomp)) raw_ncomp$ncomp else raw_ncomp)
    if (length(best_ncomp) == 0L || is.na(best_ncomp)) best_ncomp <- max_k
    best_keepX <- as.integer(tune_res$choice.keepX)[seq_len(best_ncomp)]
    list(k_star = best_ncomp, keepX = best_keepX, tune_res = tune_res)
  }

  if (isTRUE(run_nested_cv)){
  # ---- 10. Nested outer CV (performance estimation) -----------------------
  # Single global seed for the entire nested-CV procedure: every outer repeat,
  # every stratified_kfold call, and every tune.splsda invocation consumes from
  # the same RNG stream, so repeats yield genuinely different partitions while
  # remaining reproducible from `seed`.
    set.seed(seed)

    repeat_rows <- lapply(seq_len(nrepeat_cv), function(rep_i) {
      outer_folds <- stratified_kfold(as.character(y_cv),
                                      n_splits = n_outer_splits,
                                      seed = NULL)
      message(sprintf("  [repeat %d/%d] created %d outer folds",
                      rep_i, nrepeat_cv, n_outer_splits))

      outer_rows <- lapply(seq_along(outer_folds), function(fold_i) {
        fold    <- outer_folds[[fold_i]]
        X_outer <- X_cv[fold$train_idx, , drop = FALSE]
        y_outer <- y_cv[fold$train_idx]
        X_test  <- X_cv[fold$test_idx,  , drop = FALSE]
        y_test  <- y_cv[fold$test_idx]

        if (isTRUE(oversample_mnrty)) {
          os <- .oversample(X_outer, y_outer)
          X_outer <- os$X
          y_outer <- factor(os$y, levels = class_levels)
        }

        tuned   <- .tune_splsda(X_outer, y_outer, seed,
                                nrepeat_inner, n_inner_splits)
        k_f     <- tuned$k_star
        keepX_f <- tuned$keepX

        model_f <- .fit_model(X_outer, y_outer, k_f, keepX = keepX_f)
        prd_f   <- .predict_labels(model_f, X_test, K = k_f)
        score_f <- balanced_accuracy(as.character(y_test), prd_f)

        cat(sprintf("  rep %d  outer fold %d: K*=%d  balanced_acc=%.3f\n",
                    rep_i, fold_i, k_f, score_f))

        tibble::tibble(
          repeat_i     = rep_i,
          outer_fold   = fold_i,
          best_k       = k_f,
          keepX_f      = I(list(keepX_f)),
          balanced_acc = score_f,
          y_test       = y_test,
          y_pred       = prd_f
        )
      })
      do.call(rbind, outer_rows)
    })

    nested_df   <- do.call(rbind, repeat_rows)
    nested_mean <- mean(nested_df$balanced_acc, na.rm = TRUE)
    nested_std  <- sd(nested_df$balanced_acc,   na.rm = TRUE)
    cat(sprintf("[run_splsda_cv] nested CV (%d repeats × %d folds): %.3f ± %.3f\n",
                nrepeat_cv, n_outer_splits, nested_mean, nested_std))
  }

  else{
    nested_df <- NULL
  }


  # ---- 11. Final K / keepX selection on all data --------------------------
  set.seed(seed)
  if (isTRUE(oversample_mnrty)) {
    os_all <- .oversample(X_cv, y_cv)
    X_cv   <- os_all$X
    y_cv   <- factor(os_all$y, levels = class_levels)
  }

  tuned_all  <- .tune_splsda(X_cv, y_cv, seed, nrepeat_final, n_folds_tuning)
  best_k     <- tuned_all$k_star
  best_keepX <- tuned_all$keepX
  tune_res   <- tuned_all$tune_res
  diag_keepX <- as.integer(tune_res$choice.keepX)   # full max_k vector
  plot_k     <- length(diag_keepX)
  
  message(best_k)
  if(!is.null(k_final_fit) && !is.null(x_final_fit)) {
      final_model <- .fit_model(X_cv, y_cv, k_final_fit, x_final_fit)
  }
  else {
      final_model <- .fit_model(X_cv, y_cv, best_k,
                                 keepX = diag_keepX)
  }

  perf_final  <- perf(final_model, validation = "Mfold", folds = n_folds_tuning, nrepeat = nrepeat_final,
                     dist = dist_measure, progressBar = FALSE, seed = seed)

  perf_final_range <- NULL
  if(isTRUE(compare_dists)) {
    final_model_range <- .fit_model(X_cv, y_cv, plot_k,
                                    keepX = diag_keepX)
    perf_final_range  <- perf(final_model_range, validation = "Mfold", folds = n_folds_tuning, nrepeat = nrepeat_final,
                              dist = dist_measure, progressBar = FALSE, seed = seed)
  }
  
  cat(sprintf("[run_plsda_cv] final model: K*=%d  plot_k=%d  classifier=%s\n",
              best_k, plot_k, classifier))



  # ---- 15. Return -----------------------------------------------------------
  predict_data <- predict(final_model, newdata = X_cv)

  list(
    model            = final_model,
    perf_final       = perf_final,
    perf_final_comp  = if (compare_dists) perf_final_range else NULL,
    tune_res         = tune_res,
    predict_data     = predict_data,
    eval_tbl         = eval_tbl,
    nested_cv        = nested_df,
    label_map        = label_map
  )
}
