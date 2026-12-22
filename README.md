# EPO: Embedded Polarity Classification

A method for decomposing sentiment into interpretable sub-dimensions.

- Introduced and applied in “[EPO: Disentangling Sentiment Dimensions with Embedded Polarity Classification](https://dx.doi.org/10.4419/96973422)”, 2026 (Preprint).
- Applied to earnings-call transcripts: separating **verifiable financial information** (*Substance*) from **managerial framing** (*Tone*).

## Why EPO?

Sentiment classifiers usually stop at *positive / neutral / negative*. But research questions usually go deeper: Is an earnings call considered positive because it contains solid financials, or because management voices optimism? EPO can answer these kinds of questions **without fine-tuning or expensive generative models**. It is...

- **label-efficient:** a few hundred labeled sentences suffice, and performance holds up under class imbalance.
- **analyst-controlled:** you define the dimensions through antonym pairs, EPO optimizes the decision boundary.
- **interpretable:** every classification decision can be traced back to specific semantic axes.
- **model-agnostic:** works with any encoder that produces contextual sentence embeddings, **including future models**.

## Application results in brief

Nested cross-validation on manually labeled earnings-call sentences (S&P 500 firms, 2000–2022), pure-category data (only unambiguous data points included):

| Backbone | Balanced accuracy |
| --- | --- |
| ModernBERT large + EPO | 89.4% |
| DistilRoBERTa base + EPO | 86.5% |
| DistilRoBERTa, *sentiment fine-tuned* + EPO | 76.6% |
| DeBERTa-v3 zero-shot NLI baseline | 79.7% |

Refer to the paper for more results.

## Getting started

### Option A: Dev container (recommended)

The repository ships a [Dev Container](https://containers.dev/) configuration (`.devcontainer/devcontainer.json`) with Python, R, all system libraries and both Jupyter kernels.

### Option B: Local installation

- **Python:** [uv](https://docs.astral.sh/uv/) installs the exact environment from `uv.lock` with `uv sync`.
- **R:** [renv](https://rstudio.github.io/renv/) restores the exact package versions from `renv.lock` with `renv::restore()`.
- On Linux, some R packages need system libraries (see the `apt-packages` list in `.devcontainer/devcontainer.json`).

## Reproducing the paper

> The labeled earnings-call sentences used in the paper come from licensed transcripts and cannot be shared. The repository therefore does not reproduce the paper's numbers end to end. It includes the full code, the polar pairs, the configuration and the model featuring ModernBERT large backbone. You can rerun every step on your own data and use the model for inference on CPU.
>
> To classify your own sentences with the model, see [`epo_tutorial.ipynb`](epo_tutorial.ipynb).
>
> Results differ slightly from the preprint (balanced accuracy within 0.8 pp) because the model was refit in the Linux dev container, whose numerical libraries differ from the original Windows setup.
>
> A worked application on public data will follow.

## Polar pairs

The polar pairs are defined in [`eposcoring/config/dimensions.py`](eposcoring/config/dimensions.py), in the dictionary `EPO_DIMENSIONS`.

- `tokens_pos` and `tokens_neg` hold the two poles as sentence templates. The n-th positive and the n-th negative template form one polar pair, e.g. *Revenue increased by …* vs. *Revenue decreased by …*

If you use or adapt the polar pairs, please cite the paper (see Citation).

## Using EPO for your own dimensions

1. Pick categories that can be expressed as a spectrum between antonyms (e.g. *formal — informal, polite — impolite*).
2. Write many polar pairs per category, using vocabulary and grammar that roughly match your corpus. The algorithm will select for usefulness, so, when in doubt, err on the side of using too many instead of too few polar pairs.
3. Label a few hundred sentences from your data set.
4. Use EPO and the probing tools to check which axes carry the signal.

## Citation

```
@techreport{reccius2026epo,
  author      = {Reccius, Matthias},
  title       = {{EPO}: Disentangling Sentiment Dimensions with Embedded Polarity Classification},
  institution = {RWI -- Leibniz-Institut f{\"u}r Wirtschaftsforschung},
  type        = {Ruhr Economic Papers},
  number      = {1236},
  year        = {2026},
  doi         = {10.4419/96973422}
}
```

## Acknowledgments

This work is part of the Narrative Economics Alliance Ruhr (NEAR) project, supported by the Mercator Research Center Ruhr (MERCUR) under project number Ko-2022-0015.

Parts of this code were developed with the assistance of Claude Code (Anthropic).

## License

See `LICENSE` in the repository root.
