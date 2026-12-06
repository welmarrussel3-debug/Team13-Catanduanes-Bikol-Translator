# Team 13: Catanduanes Bikol Translator

## Project Overview

A low-resource Neural Machine Translation (NMT)
research prototype for English, Virac Bikol, and
Pandan Bikol.

The system integrates fine-tuned multilingual
transformer models and a separately identified
corpus-based translation method through a web
interface and REST API.

## Supported Translation Directions

| Direction | mT5 | NLLB | Corpus Rules |
|---|---|---|---|
| English to Virac | Yes | No | No |
| English to Pandan | Yes | No | No |
| Virac to Pandan | Yes | Yes | Yes |
| Pandan to Virac | Yes | Yes | Yes |

## Translation Methods

### mT5

- Base model: google/mt5-base
- Fine-tuning method: LoRA
- Completed epochs: 15
- LoRA rank: 8
- LoRA alpha: 16
- Dropout: 0.05
- Target modules: q, v

### NLLB

- Base model: facebook/nllb-200-distilled-600M
- Parent adapter: Epoch 3
- Corrected adapter: Epoch 3
- LoRA rank: 16
- LoRA alpha: 32
- Dropout: 0.05
- Distinct custom dialect identifiers:
  - Virac: <virac_Bikol>
  - Pandan: <pandan_Bikol>

The corrected model uses distinct dialect identifiers
to address the language-conditioning problem observed
in earlier experiments.

### Corpus Rules

A separate non-neural translation approach using
training-derived vocabulary rules, context rules,
template adaptation, and training-sentence matching.

This method must not be classified as neural
machine translation.

## Dataset

The parallel corpus contains 1,500 aligned records
in English, Virac Bikol, and Pandan Bikol.

| Split | Records | Percentage |
|---|---:|---:|
| Training | 1050 | 70% |
| Validation | 225 | 15% |
| Testing | 225 | 15% |
| Total | 1500 | 100% |

Dataset preparation included missing-value checks,
duplicate detection, text inspection, targeted
translation review, and similarity-aware splitting.

Normalized exact sentence overlap between the
training and test splits was checked for all three
languages.

External vocabulary comparisons used Central Bikol
and Tagalog Wikipedia corpora from the Leipzig
Corpora Collection. These external corpora were
not used for model training.

## System Architecture

Browser interface
    |
FastAPI REST API
    |
Translation method selection
    |
mT5 / NLLB / Corpus Rules
    |
Translation response and inference latency

User feedback is stored locally using SQLite.

## Technology Stack

- Python
- PyTorch
- Hugging Face Transformers
- PEFT / LoRA
- FastAPI
- Uvicorn
- HTML, CSS, and JavaScript
- SQLite
- SacreBLEU
- Google Colab for model training

## Website Features

- Side-by-side translation interface
- Source and target language selection
- Translation method selection
- Dialect language swapping
- Copy translation
- PDF export through browser printing
- Translation feedback
- Character counter
- Inference latency reporting

## Project Structure

    team13_final_web/
    |-- app.py
    |-- static/
    |   |-- index.html
    |-- template_adapter.py
    |-- dialect_rules.json
    |-- batch_translation_rules.json
    |-- train_aligned.csv
    |-- evaluate_team13.py
    |-- test_nllb.py
    |-- evaluation_results/
    |-- training_source/
    |-- models/
    |-- requirements.txt
    |-- README.md

Model weights and private feedback databases are
excluded from regular Git tracking.

## Local Installation

The final application was tested using Python
3.14.4 in Ubuntu WSL with CPU-based inference.

Create and activate a Python environment:

    python -m venv team13_env
    source team13_env/bin/activate

Install the CPU version of PyTorch:

    python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu

Install the remaining dependencies:

    python -m pip install -r requirements.txt

The dependency versions reflect the existing
working environment. Installation in a completely
fresh environment has not yet been independently
verified.

## Model Checkpoint Setup

The following checkpoint directories are required
for neural translation:

    models/
    |-- mt5_epoch15/
    |-- nllb_bundle/
        |-- Team_13_NLLB_Epoch3_Virac_to_Pandan/
        |   |-- epoch_03/
        |-- Team_13_NLLB_DistinctDialectCodes_v1/
            |-- epoch_03/
            |-- tokenizer/

NLLB requires both the original parent adapter
and the corrected adapter with its tokenizer.

The base pretrained model weights must also be
available locally or obtained from Hugging Face.

Model distribution and access instructions will
be provided separately after publication review.

## Run the Application

From the project root:

    python -m uvicorn app:app --host 127.0.0.1 --port 8000

Open the following address in a browser:

    http://127.0.0.1:8000

## REST API

### Health Check

    GET /api/v1/health

### Translation

    POST /api/v1/translate

Example JSON request:

    {
        "source_text": "Nagdangog ako ning estorya.",
        "source_lang": "bcl_South",
        "target_lang": "bcl_North",
        "mode": "nllb"
    }

Language identifiers:

| Identifier | Language |
|---|---|
| eng_Latn | English |
| bcl_South | Virac Bikol |
| bcl_North | Pandan Bikol |

Translation modes:

- mt5
- nllb
- best_validation (Corpus Rules)

The API returns the generated translation, model
or method used, translation quality flag, and
measured inference latency.

Confidence scores remain null because calibrated
translation confidence has not been established.

### Feedback

    POST /api/v1/feedback

User-reported translation problems are stored
locally in SQLite.

## Held-out Model Evaluation

Each model was evaluated using 225 test cases
per dialect translation direction.

| Model | Direction | BLEU | chrF++ | TER |
|---|---|---:|---:|---:|
| mT5 | Virac to Pandan | 58.76 | 76.30 | 26.69 |
| mT5 | Pandan to Virac | 59.11 | 76.95 | 26.71 |
| NLLB | Virac to Pandan | 70.22 | 82.03 | 20.24 |
| NLLB | Pandan to Virac | 67.17 | 81.02 | 21.87 |

Higher BLEU and chrF++ scores are preferable.
Lower TER scores are preferable.

NLLB achieved better held-out scores than mT5
in both dialect translation directions.

## Untuned versus Fine-tuned mT5

| Direction | Model | BLEU | chrF++ | TER |
|---|---|---:|---:|---:|
| Virac to Pandan | Untuned | 0.33 | 5.95 | 98.29 |
| Virac to Pandan | Fine-tuned | 58.76 | 76.30 | 26.69 |
| Pandan to Virac | Untuned | 0.72 | 6.61 | 97.17 |
| Pandan to Virac | Fine-tuned | 59.11 | 76.95 | 26.71 |

The untuned baseline represents the original
pretrained mT5 model rather than a specialized
zero-shot translation system.

All 450 untuned outputs contained sentinel tokens.
The fine-tuned outputs contained none.

Evaluation used SacreBLEU version 2.6.0.

## Inference Performance

CPU inference was optimized through thread
configuration and NLLB adapter merging.

A final NLLB API test produced the following:

- Cold-start latency: 17383.0 ms
- Warm inference latency: 1648.5 ms

Both requests generated identical translations.

These measurements represent a single repeated
test sentence, not an exhaustive benchmark.

The 300 ms latency target was not achieved.

The full held-out latency analysis was recorded
before the later inference optimizations.

## Training Source and Reproducibility

The training_source directory contains the
recovered original project notebook, mT5
checkpoint continuation script, and corrected
NLLB training script.

These files document the historical training
procedures and experimental development.

The original notebook contains intermediate
experiments and historical environment paths.
It is not intended to be executed from beginning
to end without inspection.

Do not overwrite existing trained checkpoints.

## Research Limitations

- The corpus is limited to 1,500 aligned records.
- Neural translations can contain vocabulary,
  grammatical, and meaning errors.
- The corrected NLLB training stage used three
  epochs rather than the recommended 15 to 30.
- The original NLLB loss history was not recovered.
- A matched untuned NLLB dialect baseline has
  not been established.
- Held-out automatic metrics do not independently
  guarantee linguistic correctness.
- Linguistic error analysis was AI-assisted and
  reference-based, not independently validated
  by native-speaking linguistic experts.
- Confidence scores are not calibrated.
- CPU inference remains above the latency target.

## Intended Use

This project is an experimental undergraduate
research prototype. It is not a certified or
production-grade translation service.

Dataset and model redistribution remain subject
to the applicable permissions and licenses.

## Development Team

Team 13
Low-Resource Neural Machine Translation Project

## Instructor Template Reproducibility Supplement

### Required project entry points

- `main.py`: Official FastAPI application entry point.
- `train.py`: Consolidated mT5 LoRA training implementation.
- `data/`: Cleaned corpus and dataset splits.
- `results/`: Evaluation tables and error analysis.
- `training_source/`: Recovered historical training code.

### Dataset organization

| File | Records |
|---|---:|
| data/Team_13_Cleaned_Corpus.csv | 1500 |
| data/Team_13_Train.csv | 1050 |
| data/Team_13_Validation.csv | 225 |
| data/Team_13_Test.csv | 225 |

The existing application file paths are retained for
compatibility with the deployed translator.

### Local application execution

Follow the Ubuntu WSL dependency and model installation
instructions above. From the project root, execute:

```bash
python main.py
```

Open http://127.0.0.1:8000 in a browser.

The API health endpoint is:

http://127.0.0.1:8000/api/v1/health

### Training script usage

Read-only dataset and configuration verification:

```bash
python train.py --check
```

Single GPU optimizer update without saving checkpoints:

```bash
python train.py --smoke-test
```

Optional full training of a new mT5 LoRA model:

```bash
python train.py --train --output-dir new_training_run
```

Full training requires a GPU and access to the pretrained
google/mt5-base checkpoint. It is not required to launch
the existing translator.

### Google Colab GPU setup

Select a T4 GPU runtime. Preserve the installed CUDA
version of PyTorch.

In the project directory, execute:

```bash
pip uninstall -y torchao
pip install -r requirements-colab.txt
pip uninstall -y gradio gradio-client diffusers hf-gradio
pip check
```

The removal commands address conflicts encountered in
the tested temporary Colab environment.

Restart the Python session after installation.

Run the training script with its training and validation
CSV files available under data/.

### Verified execution evidence

Verification date: December 4, 2026.

Local environment:

- Ubuntu WSL
- Python 3.14.4
- PyTorch 2.15.0+cpu
- main.py startup and API health check passed.
- train.py dataset precheck passed.

Google Colab environment:

- Python 3.13.16
- Tesla T4 GPU
- PyTorch 2.14.1+cu130
- Transformers 4.57.6
- PEFT 0.22.0
- Accelerate 1.16.0
- SacreBLEU 2.6.0
- CUDA computation and required library imports passed.
- Dependency consistency check passed.
- train.py smoke-test subprocess completed successfully.

### Reproducibility limitations

The standalone train.py is a consolidated implementation
of the historical mT5 training procedure.

The diagnostic test verifies a limited training operation,
not reproduction of the complete 15-epoch experiment.

Historical NLLB training scripts are retained separately.

A complete fresh repository clone and installation test
remains to be verified.

The full original training experiments were not repeated,
and existing deployed checkpoints were not replaced.

The system is a research prototype. Translation accuracy
is not guaranteed, and measured neural inference latency
exceeds the project's 300 ms target.

## Pretrained Models, Licenses, and Modifications

This project was developed by Team 13 for academic research and educational purposes.

### Original Pretrained Models

| Model | Original Source | License |
|---|---|---|
| mT5-base | [Google](https://huggingface.co/google/mt5-base) | Apache 2.0 |
| mBART-50 | [Meta](https://huggingface.co/facebook/mbart-large-50) | MIT |
| NLLB-200 Distilled 600M | [Meta](https://huggingface.co/facebook/nllb-200-distilled-600M) | CC BY-NC 4.0 |

### Project Modifications

Team 13 fine-tuned the pretrained models using Low-Rank Adaptation (LoRA) and a locally prepared English, Virac, and Pandan parallel corpus.

- mT5: Fine-tuned for four translation directions using language-specific prompts.
- mBART: Fine-tuned during experimental model development.
- NLLB: Fine-tuned for bidirectional Virac and Pandan translation. The corrected model incorporates distinct dialect identifiers, trainable dialect-token embeddings, and expanded attention adaptation.

The original pretrained models remain subject to their respective licenses. Team 13 does not claim ownership of the original pretrained models.

NLLB-derived materials are restricted to noncommercial use under the applicable CC BY-NC 4.0 license.

### License References

- Apache 2.0: https://www.apache.org/licenses/LICENSE-2.0
- MIT: https://opensource.org/license/mit
- CC BY-NC 4.0: https://creativecommons.org/licenses/by-nc/4.0/

Original copyright notices, applicable license texts, and attribution requirements must be retained when redistributing model-derived materials.

The dataset and trained adapters may only be distributed when the necessary data permissions and applicable license conditions have been satisfied.
