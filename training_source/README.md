# Team 13 recovered original source
This directory preserves historical source code for the research record. No training was executed during recovery.

## Files
- Team_13_Original_Source.ipynb: all 208 notebook cells in original order; code and Markdown source preserved; saved outputs, execution counters and runtime metadata removed to reduce exposure of private information.
- Team_13_Resume_MT5_Latest_Safe.py: original saved mT5 checkpoint continuation script.
- Team13_NLLB_DialectTags_Corrected.py: recovered original corrected NLLB training script (before the notebook's compatibility changes).

## Notebook guide (one-based cell numbers)
- 1–49: corpus inspection and preprocessing.
- 50–54: similarity-aware corpus splitting and verification.
- 55–58: corpus statistics.
- 67–96: mBART setup and training.
- 97–107: mBART evaluation.
- 111–159: four-direction mT5 setup, training, and resume workflow.
- 167, 188: original NLLB training and Epoch 3 continuation.
- 189–192: corrected NLLB external script and compatibility changes.

## Reproducibility limits
These are historical Colab sources, not a single clean end-to-end training program. They contain exploratory cells, repeated steps, checkpoint-resume dependencies, and hard-coded Google Drive paths. Several cells install/uninstall packages or modify local files. Do not use Run all or rerun training merely to inspect them. The corrected NLLB script must be considered together with the subsequent tokenizer-registration and assertion fixes recorded in notebook cells 190–192; the archived script has not been patched or rerun. Some original outputs and checkpoint histories are separately retained in the project's evidence files. The required datasets and model adapters are not bundled here. Review licenses and dataset sharing permissions before publication.

Basic credential-pattern checks on source did not find common hard-coded token or private-key formats, but are not a comprehensive security review. Original uploaded notebook and recovered scripts remain unchanged.
