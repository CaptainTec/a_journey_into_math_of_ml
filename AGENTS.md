# AGENTS.md

## Cursor Cloud specific instructions

This repo (`a_journey_into_math_of_ml`) is an educational collection of Chinese
machine-learning math tutorials. There is **no web app / backend service** — the
"application" is a set of Jupyter notebooks (`.ipynb`) plus supporting PyTorch
training/inference scripts under the `03_*` and `04_*` transformer/BERT folders.

### Running / testing

- Dependencies are Python-only (installed by the update script): `numpy`, `pandas`,
  `matplotlib`, `seaborn`, `scikit-learn`, `plotly`, `tqdm`, `torch` (CPU build),
  and Jupyter (`jupyter`, `notebook`, `nbconvert`).
- Console scripts install to `~/.local/bin`, which is **not on PATH** by default.
  Run `export PATH="$HOME/.local/bin:$PATH"` (or invoke via `python3 -m ...`,
  e.g. `python3 -m jupyter notebook`) before using `jupyter`.
- No GPU is available; `torch` is the CPU wheel. Keep any model sizes / batch
  counts small when smoke-testing training code.
- Start the notebook server (the app) with:
  `jupyter notebook --no-browser --ip=127.0.0.1 --port=8888 --NotebookApp.token="" --NotebookApp.password=""`
- Execute a notebook headlessly (good CI-style check) with:
  `MPLBACKEND=Agg jupyter nbconvert --to notebook --execute --output /tmp/out.ipynb <notebook.ipynb>`
  Set `MPLBACKEND=Agg` so matplotlib does not require a display.

### Gotchas

- There is no lint config and no automated test suite in this repo; "testing"
  means executing the notebooks/scripts end-to-end.
- The BERT training/inference scripts (`04_transformer_tutorial_2nd_part/BERT_tutorial`)
  expect pretrained weights in `bert_state_dict/` / `sentiment_state_dict/`, which
  contain only `df_log.pickle` (no actual weights) in the repo. Full inference/training
  from those scripts needs weights that are not committed; the model code itself
  (`models/bert_model.py`) imports and runs a forward pass fine on random inputs.
- `models/bert_model.py` `forward(input_ids, positional_enc, token_type_ids)` expects
  `positional_enc` to be a precomputed encoding matrix of shape `(seq_len, hidden_size)`,
  not position-id integers.
