# ============================================================
# Semantic pole inventory -> LaTeX longtable (landscape)
# Reads epo_dim_pca directly from dimensions.py (reticulate).
# Emits a hand-built longtable: full control over escaping.
# Output: pole_inventory_table.tex  (\input{} into Overleaf)
#
# ============================================================

library(reticulate)

# ----------------------------------------------------------
# 1.  Configuration
# ----------------------------------------------------------
DIMENSIONS_PATH <- here("eposcoring/config/dimensions.py")
DIM_KEY         <- "epo_dim_ablate"
OUT_PATH        <- here("eposcoring/data/tables/semantic_differential_inventory_ablation.tex")

# Fixed column widths (centimetres). Tuned for a landscape A4/Letter page.
W_LABEL <- "2.7cm"
W_POLE  <- "8.4cm"

# ----------------------------------------------------------
# 2.  Parse the Python dict
# ----------------------------------------------------------
py_run_file(DIMENSIONS_PATH)

dim      <- py$EPO_DIMENSIONS[[DIM_KEY]]
cats     <- dim[["polar_cats"]]          # e.g. list("Substance", "Tone")
pairs    <- dim[["polar_pairs"]]         # list of lists of ((pos,0,20),(neg,0,20))
names_py <- dim[["polar_pair_names"]]    # parallel short labels

# ----------------------------------------------------------
# 3.  LaTeX escaping
#     Escape specials that occur in the data, THEN render the
#     <mask> token. Order matters: the \texttt{[MASK]} we insert
#     must not have its own braces/backslash re-escaped.
# ----------------------------------------------------------
latex_escape <- function(x) {
  x <- gsub("\\", "\\textbackslash{}", x, fixed = TRUE)
  x <- gsub("&",  "\\&",  x, fixed = TRUE)
  x <- gsub("%",  "\\%",  x, fixed = TRUE)
  x <- gsub("#",  "\\#",  x, fixed = TRUE)
  x <- gsub("$",  "\\$",  x, fixed = TRUE)
  x <- gsub("_",  "\\_",  x, fixed = TRUE)
  x <- gsub("{",  "\\{",  x, fixed = TRUE)
  x <- gsub("}",  "\\}",  x, fixed = TRUE)
  x <- gsub("<mask>", "\\texttt{[MASK]}", x, fixed = TRUE)
  x
}

# labels contain only "_" among the specials
label_escape <- function(x) gsub("_", "\\_", x, fixed = TRUE)

# ----------------------------------------------------------
# 4.  Assemble body rows, grouped by category
# ----------------------------------------------------------
body_lines <- character(0)

for (ci in seq_along(cats)) {
  cat_name  <- cats[[ci]]
  cat_pairs <- pairs[[ci]]
  cat_names <- names_py[[ci]]
  
  # group header spanning all three columns
  body_lines <- c(body_lines,
                  sprintf("\\addlinespace[2pt]\\multicolumn{3}{@{}l}{\\textbf{%s}}\\\\[1pt]",
                          cat_name))
  
  for (i in seq_along(cat_pairs)) {
    pair  <- cat_pairs[[i]]
    label <- label_escape(cat_names[[i]])
    pos   <- latex_escape(pair[[1]][[1]])   # ((sentence,0,20), ...) -> sentence
    neg   <- latex_escape(pair[[2]][[1]])
    body_lines <- c(body_lines,
                    sprintf("%s & %s & %s\\\\", label, pos, neg))
  }
}

# ----------------------------------------------------------
# 5.  Header / footer scaffolding
# ----------------------------------------------------------
dim_key_tex <- label_escape(DIM_KEY)

colspec <- sprintf(
  "@{}>{\\raggedright\\arraybackslash}p{%s}>{\\raggedright\\arraybackslash}p{%s}>{\\raggedright\\arraybackslash}p{%s}@{}",
  W_LABEL, W_POLE, W_POLE)

caption <- sprintf(paste0(
  "Semantic pole inventory for the \\textsc{Substance} and \\textsc{Tone} ",
  "axes (\\texttt{%s}). \\texttt{[MASK]} marks the position of the mask ",
  "token, inserted at the start and end of each template."), dim_key_tex)

header <- c(
  "\\clearpage",
  "\\onecolumn",
  "\\begin{landscape}",
  "\\begingroup",
  "\\setlength{\\tabcolsep}{6pt}",
  "\\renewcommand{\\arraystretch}{1.15}",
  "\\footnotesize",
  "\\centering",
  sprintf("\\begin{longtable}{%s}", colspec),
  sprintf("\\caption{%s}\\label{tab:pole_inventory}\\\\", caption),
  "\\toprule",
  "\\textbf{Label} & \\textbf{Positive pole} & \\textbf{Negative pole}\\\\",
  "\\midrule",
  "\\endfirsthead",
  "\\multicolumn{3}{@{}l}{\\footnotesize\\itshape Table~\\ref{tab:pole_inventory} continued from previous page}\\\\",
  "\\toprule",
  "\\textbf{Label} & \\textbf{Positive pole} & \\textbf{Negative pole}\\\\",
  "\\midrule",
  "\\endhead",
  "\\midrule",
  "\\multicolumn{3}{r@{}}{\\footnotesize\\itshape continued on next page}\\\\",
  "\\endfoot",
  "\\bottomrule",
  "\\endlastfoot"
)

footer <- c(
  "\\end{longtable}",
  "\\endgroup",
  "\\end{landscape}",
  "\\twocolumn"
)

# ----------------------------------------------------------
# 6.  Write
# ----------------------------------------------------------
writeLines(c(header, body_lines, footer), con = OUT_PATH)

n_total <- length(unlist(pairs, recursive = FALSE))
cat(sprintf("Written: %s\n", OUT_PATH))
cat(sprintf("Categories: %s\n", paste(unlist(cats), collapse = ", ")))
cat(sprintf("Pairs: %s\n",
            paste(sprintf("%s=%d", unlist(cats), sapply(pairs, length)),
                  collapse = ", ")))