# French → Wolof Neural Machine Translation

**mT5-small (fine-tuned) vs an LSTM with attention and a Transformer trained from scratch**

CS4714 Natural Language Processing, final project, Dakar American University of Science and Technology (DAUST).
Author: Daro Dieng SARR. Supervisor: Dr. Allahsera Auguste Tapo.

## Question

With about 88,000 French–Wolof sentence pairs, is it better to fine-tune a multilingual model that never saw Wolof (mT5-small), or to train a model from scratch? How much do data size, data cleaning and the choice of test set matter?

## Main results

Test chrF++ (macro average over the three corpus sources; LSTM and Transformer are the mean of 3 seeds):

| Training data | LSTM | Transformer | mT5-small |
|---|---|---|---|
| 25% (22k pairs) | 17.41 ± 2.08 | 18.72 ± 6.32 | 28.67 |
| 50% (44k pairs) | 24.52 ± 2.89 | 26.34 ± 0.54 | 32.75 |
| 100% (88k pairs) | 31.28 ± 0.28 | 29.89 ± 1.51 | 36.16 |

NLLB-200 (600M) zero-shot: 21.87.

Blind native-speaker evaluation (35 sentences, 1–5 scale, adequacy / fluency): LSTM 2.46 / 2.34, Transformer 3.00 / 2.91, mT5-small 3.63 / 3.51. All pairwise differences are significant (Wilcoxon, p < 0.05).

Findings:

1. Pretraining pays off even without Wolof: mT5 trained on half the data beats both scratch models trained on all of it.
2. At about 13M parameters, the LSTM and the Transformer are close on automatic metrics; the native speaker prefers the Transformer.
3. Cleaning (2.6% of pairs removed) had at most a small effect.
4. Every MAFAND-MT test and FLORES devtest sentence is inside the corpus. Scores on those benchmarks are inflated unless that text is removed before training, as done here.

## Repository

| Path | Content |
|---|---|
| `scripts/` | Data audit, external test sets, cleaning and splits, tokenizer, length filter, run scripts, mT5 and NLLB scripts, scoring, human evaluation, figure |
| `src/` | LSTM and Transformer models (PyTorch, from scratch), data loading, training loop, greedy and beam-search decoding, translation |
| `configs/` | Hyperparameters of the LSTM and Transformer |
| `tests/` | Unit tests for both models (`pytest tests`) |
| `human_eval/` | The native-speaker rating sheet and `.key.json`, which maps items to systems |
| `report/` | Final report (PDF) and defense slides |

## Running it

Run everything from the repository root, in this order:

```bash
pip install -r requirements.txt

# 1. Data
python scripts/audit_dataset.py            # corpus statistics
python scripts/fetch_external.py           # MAFAND-MT test (GitHub) and FLORES+ devtest (needs `hf auth login`, gated)
python scripts/clean_and_split.py          # cleaning, decontamination, leakage-free splits, 25/50/100% subsets
python scripts/check_external_family.py    # overlap of MAFAND train/dev and FLORES dev with the training set
python scripts/train_tokenizer.py          # shared 8k SentencePiece model
python scripts/filter_length.py            # same over-long pairs removed for every model

# 2. From-scratch models (3 seeds each), then beam-search translation
bash scripts/run_lstm_all.sh
bash scripts/run_transformer_all.sh
bash scripts/translate_all.sh

# 3. Pretrained models (we ran these on Kaggle GPUs; see the usage notes at the top of each script)
torchrun --nproc_per_node 2 scripts/train_mt5.py --data-dir <folder with data/final> --run-name mt5_clean100
python scripts/nllb_translate.py --data-dir <folder with data/final>

# 4. Results
python scripts/score.py                    # chrF++, BLEU, per source, seed means, paired bootstrap, training cost
python scripts/human_eval.py analyze       # statistics of the native-speaker ratings
python scripts/make_figure.py              # learning-curve figure of the report
```

The LSTM and Transformer were trained on an Apple M4 MacBook (MPS); mT5-small and NLLB-200 on Kaggle Tesla T4 GPUs. Finished runs are skipped when a run script is restarted. GPU training is not bit-for-bit deterministic, so re-run scores differ slightly from the report, typically within the reported seed standard deviations.

## Data

[galsenai/centralized_wolof_french_translation_data](https://huggingface.co/datasets/galsenai/centralized_wolof_french_translation_data) on Hugging Face. External test sets: MAFAND-MT (fr–wol) and FLORES-200.

## AI use

Claude (Anthropic) was used to discuss the research design, to write and debug the code, and to draft the report. The author made the design decisions, ran all experiments, inspected the data as a native Wolof speaker and did the human evaluation.
