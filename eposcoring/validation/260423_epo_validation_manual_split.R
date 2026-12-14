library(jsonlite)
library(tidyverse)
library(here)

data_dir <- here("eposcoring/data")
code_dir <- here("eposcoring/src")

# Complete re-label for consistency----
# Format for EPO algo:

df_labels_residual_tone <- read_csv(
  paste0(data_dir, "/in_val/label_data_out_non_neutral.csv")) %>%
  rownames_to_column(var = "row_idx") %>%
  mutate(true_cat = case_when(
    Substance ~ "Substance",
    Tone      ~ "Tone",
    # Neutral should not occur, keep it as failsave
    T         ~ "Neutral"
  )) %>%
  select(c(id,sentence,true_cat,row_idx))

write_csv(df_labels_residual_tone, paste0(
  data_dir, "/out_val/260521_label_data_out_cv_residual_tone.csv"))


df_labels_pure_categories <- read_csv(
  paste0(data_dir, "/in_val/label_data_out_non_neutral.csv")) %>%
  rownames_to_column(var = "row_idx") %>%
  mutate(true_cat = case_when(
    Tone & !Substance    ~ "Tone",
    Substance & ! Tone   ~ "Substance",
    # Neutral should not occur, keep it as failsave
    T         ~ "Mixed"
  )) %>%
  select(c(id,sentence,true_cat,row_idx)) %>%
  filter(true_cat != "Mixed")

write_csv(df_labels_pure_categories, paste0(
  data_dir, "/out_val/260521_label_data_out_cv_pure_categories.csv"))
 

df_labels_include_mixed <- read_csv(
  paste0(data_dir, "/in_val/label_data_out_non_neutral.csv")) %>%
  rownames_to_column(var = "row_idx") %>%
  mutate(true_cat = case_when(
    Tone & !Substance    ~ "Tone",
    Substance & ! Tone   ~ "Substance",
    # Neutral should not occur, keep it as failsave
    T         ~ "Mixed"
  )) %>%
  select(c(id,sentence,true_cat,row_idx))

write_csv(df_labels_include_mixed, paste0(
  data_dir, "/out_val/260521_label_data_out_cv_include_mixed.csv"))
