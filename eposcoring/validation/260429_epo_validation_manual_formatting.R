library(jsonlite)
library(tidyverse)
library(here)

data_dir <- here("eposcoring/data/in_val")
code_dir <- here("eposcoring/src")

# Sample oos sentences for validation:----
df <- read_csv(paste0(
  data_dir,"/1.8.1_240407_Refinitiv_presentation_ECs_sample_1_sentencized.csv"))

## 1000 samples to feed to sentiment classifier for stratified manual validation----
set.seed(523)  # for reproducibility

refinitiv_sample <- df %>%
  # Parse the Python-style list string into actual R character vectors
  mutate(sents_parsed = map(sents, ~{
    .x %>%
      # Remove outer brackets
      str_remove("^\\[") %>%
      str_remove("\\]$") %>%
      # Split on the delimiter between list elements: ', ' followed by a quote
      # Handle both single and double quoted strings
      str_split("(?<=['\"])\\s*,\\s*(?=['\"])") %>%
      .[[1]] %>%
      # Strip surrounding quotes from each element
      str_remove_all("^['\"]|['\"]$") %>%
      # Remove escaped quotes
      str_replace_all("\\\\'", "'") %>%
      str_replace_all('\\\\"', '"')
  })) %>%
  # Unnest to get one row per sentence
  unnest(sents_parsed) %>%
  # Filter out empty strings
  filter(nchar(sents_parsed) > 0) %>%
  # Sample 5000
  slice_sample(n = 7500) %>%
  rowid_to_column(var = "id") %>%
  rename(sentence = sents_parsed) %>%
  select(-sents)

write_csv(refinitiv_sample, paste0(data_dir, "/260429_epo_validation_7500.csv"))

### Set weighted sample for manual labeling----
# positive and negative sentiment are overweighted because I assume they
# carry most of the "signal":
set.seed(523)  # for reproducibility

sample_val <- read_csv(paste0(
  data_dir, "/260429_epo_validation_7500_sa_mrm8488_b_sa.csv")) %>%
  mutate(
    label_mrm8488_b_sa = as_factor(label_mrm8488_b_sa),
    ) %>%
  group_by(label_mrm8488_b_sa) %>%
  group_modify(~ slice_sample(.x, n = case_when(
    .y$label_mrm8488_b_sa == "0" ~ 200,
    .y$label_mrm8488_b_sa == "1" ~ 200,
    .y$label_mrm8488_b_sa == "2" ~ 100
  ))) %>%
  ungroup() %>%
  mutate(
    Substance  = F,
    Agency     = F,
    Tone       = F,
  )

write_csv(sample_val, paste0(
  data_dir, "/label_data_in.csv"))
  
# restrict to non-neutral sentiment----
label_data <- read_csv(paste0(data_dir,
                "/label_data_in.csv")) 

label_data_neutral <- label_data %>%
  filter(label_mrm8488_b_sa != 2)

write_csv(label_data_neutral, paste0(data_dir, 
                                     "/label_data_in_non_neutral.csv"))