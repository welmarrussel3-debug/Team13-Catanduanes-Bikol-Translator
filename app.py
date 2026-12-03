"""Team 13 NMT: selectable mT5 Epoch 15 and corrected NLLB Epoch 3.

Four directions use the genuine fine-tuned mT5 checkpoint by default.
Corpus-derived rules/templates remain selectable as a separate baseline.
No validation/test sentences are embedded in the translation engine.
"""
from __future__ import annotations

import csv
import gc
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Literal
from template_adapter import TemplateAdapter

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
DRIVE = Path(os.getenv("TEAM13_DRIVE_ROOT", "/content/drive/MyDrive"))
MBART_CKPT = DRIVE / "Team_13_NMT_Backup" / "mBART50_LoRA_Checkpoints" / "epoch_15"
NLLB_ROOT = ROOT / "models" / "nllb_bundle"
NLLB_PARENT = NLLB_ROOT / "Team_13_NLLB_Epoch3_Virac_to_Pandan" / "epoch_03"
NLLB_CORRECTED = NLLB_ROOT / "Team_13_NLLB_DistinctDialectCodes_v1" / "epoch_03"
NLLB_TOKENIZER = NLLB_ROOT / "Team_13_NLLB_DistinctDialectCodes_v1" / "tokenizer"
NLLB_TAGS = {"bcl_South": "<virac_Bikol>", "bcl_North": "<pandan_Bikol>"}
NLLB_IDS = {"bcl_South": 256204, "bcl_North": 256205}


def _adapter_available(path):
    return (path / "adapter_config.json").is_file() and any(
        (path / name).is_file()
        for name in ("adapter_model.safetensors", "adapter_model.bin")
    )


def _nllb_available():
    return (_adapter_available(NLLB_PARENT)
            and _adapter_available(NLLB_CORRECTED)
            and NLLB_TOKENIZER.is_dir())
MT5_CKPT = ROOT / "models" / "mt5_epoch15"
MT5_PREFIXES = {
    ("eng_Latn", "bcl_South"): "Translate English to Virac Bikol: ",
    ("eng_Latn", "bcl_North"): "Translate English to Pandan Bikol: ",
    ("bcl_South", "bcl_North"): "Translate Virac Bikol to Pandan Bikol: ",
    ("bcl_North", "bcl_South"): "Translate Pandan Bikol to Virac Bikol: ",
}
DB_PATH = ROOT / "translation_feedback.sqlite3"

LANGS = {"eng_Latn": "English", "bcl_South": "Virac", "bcl_North": "Pandan"}
DIRECTIONS = {
    ("eng_Latn", "bcl_South"): ("English", "Virac", None),
    ("eng_Latn", "bcl_North"): ("English", "Pandan", None),
    ("bcl_South", "bcl_North"): ("Virac", "Pandan", "Virac_to_Pandan"),
    ("bcl_North", "bcl_South"): ("Pandan", "Virac", "Pandan_to_Virac"),
}
WORD_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)

rules_data = json.loads((ROOT / "dialect_rules.json").read_text(encoding="utf-8"))
WORD_RULES = {
    direction: {source: details["target"] for source, details in pairings.items()}
    for direction, pairings in rules_data["directions"].items()
}

# Step 133 context rules learned from the same 1,050 training triplets.
# The JSON is included with this release. Reject mismatched word maps to avoid
# quietly mixing incompatible rule versions.
BATCH_FILE = ROOT / "batch_translation_rules.json"
BATCH_RULES = json.loads(BATCH_FILE.read_text(encoding="utf-8"))
CONTEXT_RULES = {}
for direction, payload in BATCH_RULES.items():
    if payload["word_rules"] != WORD_RULES[direction]:
        raise RuntimeError(f"Step 133 and Step 125 word rules differ: {direction}")
    indexed = {}
    for rule in payload["context_rules"]:
        src = tuple(rule["source"])
        if not src or rule["side"] not in ("left", "right"):
            raise RuntimeError(f"Invalid Step 133 context rule: {direction}")
        indexed.setdefault(src[0], []).append((
            src, rule["side"], rule["anchor"],
            tuple(rule["target"]), int(rule["support"])
        ))
    for key in indexed:
        indexed[key].sort(key=lambda x: (-len(x[0]), -x[4]))
    CONTEXT_RULES[direction] = indexed

# TRAINING split only: no validation or held-out test leakage.
training_lookup = {}
train_csv = ROOT / "train_aligned.csv"
if train_csv.is_file():
    with train_csv.open(encoding="utf-8-sig", newline="") as f:
        for item in csv.DictReader(f):
            for direction, a, b in (
                ("Virac_to_Pandan", "Virac", "Pandan"),
                ("Pandan_to_Virac", "Pandan", "Virac"),
            ):
                key = (direction, " ".join(item[a].casefold().split()))
                if key not in training_lookup:
                    training_lookup[key] = item[b]

app = FastAPI(title="Team 13 Catanduanes Bikol Translator", version="1.1.0")
_model_lock = threading.RLock()
_model = None
_tokenizer = None
_loaded = None

class TranslateRequest(BaseModel):
    source_text: str = Field(min_length=1, max_length=1000)
    source_lang: str
    target_lang: str
    mode: Literal["best_validation", "neural_experimental", "mt5", "nllb"] = "neural_experimental"

class FeedbackRequest(BaseModel):
    source_text: str = Field(min_length=1, max_length=1000)
    source_lang: str
    target_lang: str
    translated_text: str = Field(max_length=2000)
    note: str = Field(default="", max_length=2000)


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS feedback (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
          source_text TEXT NOT NULL,
          source_lang TEXT NOT NULL,
          target_lang TEXT NOT NULL,
          translated_text TEXT NOT NULL,
          note TEXT NOT NULL
        )""")

@app.on_event("startup")
def start():
    init_db()

@app.get("/")
def page():
    return FileResponse(ROOT / "static" / "index.html")

@app.get("/api/v1/health")
def health():
    return {
        "status": "ok",
        "training_pairs_loaded": len(training_lookup) // 2,
        "rule_counts": {k:len(v) for k,v in WORD_RULES.items()},
        "template_adaptation_enabled": True,
        "step133_context_rule_counts": {
            k: sum(len(v) for v in indexed.values())
            for k, indexed in CONTEXT_RULES.items()
        },
        "mbart_available": (MBART_CKPT / "adapter_config.json").is_file(),
        "default_translation_mode": "neural_experimental",
        "primary_neural_model": "mT5-base LoRA Epoch 15",
        "mt5_available": (MT5_CKPT / "adapter_config.json").is_file() and (
            (MT5_CKPT / "adapter_model.safetensors").is_file()
            or (MT5_CKPT / "adapter_model.bin").is_file()
        ),
        "nllb_available": {d: _nllb_available() for d in WORD_RULES},
        "nllb_model": "Corrected NLLB Epoch 3 (parent merged; distinct dialect codes)",
        "available_translation_modes": ["mt5", "nllb", "best_validation"],
        "neural_model_loaded": _loaded,
    }


def match_training(direction: str, text: str):
    return training_lookup.get((direction, " ".join(text.casefold().split())))


def word_translate(text: str, direction: str) -> str:
    """Original Step 125 baseline; unchanged for fallback/comparison."""
    mapping = WORD_RULES[direction]
    def replacement(match):
        original = match.group(0)
        target = mapping.get(original.casefold(), original)
        if original[:1].isupper() and target != original:
            target = target[:1].upper() + target[1:]
        return target
    return WORD_RE.sub(replacement, text)


def context_translate(text: str, direction: str) -> str:
    """Reproduce Step 133, checking neighboring source tokens and punctuation.

    Context rules are statistical training-corpus patterns, not verified
    grammatical translations; novel inputs can still be incorrect.
    """
    matches = list(WORD_RE.finditer(text))
    tokens = [m.group().casefold() for m in matches]
    word_rules = WORD_RULES[direction]
    indexed = CONTEXT_RULES[direction]

    output = []
    pointer = 0
    i = 0
    while i < len(matches):
        selected = None
        for source, side, anchor, target, support in indexed.get(tokens[i], []):
            n = len(source)
            if tuple(tokens[i:i+n]) != source:
                continue
            if side == "left" and (i == 0 or tokens[i-1] != anchor):
                continue
            if side == "right" and (i+n >= len(tokens) or tokens[i+n] != anchor):
                continue
            if any(
                not text[matches[j].end():matches[j+1].start()].isspace()
                for j in range(i, i+n-1)
            ):
                continue
            selected = (n, " ".join(target))
            break

        original = matches[i].group()
        if selected:
            n, replacement = selected
        else:
            n = 1
            replacement = word_rules.get(tokens[i], original)

        if original[:1].isupper() and replacement != original:
            replacement = replacement[:1].upper() + replacement[1:]

        output.append(text[pointer:matches[i].start()])
        output.append(replacement)
        pointer = matches[i+n-1].end()
        i += n
    output.append(text[pointer:])
    return "".join(output)


TEMPLATE_ADAPTER = TemplateAdapter(train_csv, WORD_RULES, context_translate)


def _ensure_neural(kind, direction=None):
    """Load the requested genuine LoRA seq2seq model (not the rules)."""
    global _model, _tokenizer, _loaded
    identity = kind if kind == "nllb" or direction is None else f"{kind}:{direction}"
    if _loaded == identity and _model is not None:
        return
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    if kind == "mt5":
        cp, base_name = MT5_CKPT, "google/mt5-base"
    elif kind == "mbart":
        cp, base_name = MBART_CKPT, "facebook/mbart-large-50"
    elif kind == "nllb":
        if not _nllb_available():
            raise RuntimeError(f"Corrected NLLB bundle incomplete: {NLLB_ROOT}")
        cp, base_name = NLLB_CORRECTED, "facebook/nllb-200-distilled-600M"
    else:
        raise RuntimeError(f"Unknown model type: {kind}")

    if not (cp / "adapter_config.json").is_file():
        raise RuntimeError(f"LoRA checkpoint not available: {cp}")
    if not any((cp / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        raise RuntimeError(f"LoRA weights missing in: {cp}")

    _model = None
    _tokenizer = None
    _loaded = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if kind == "nllb":
        # Reproduce the already tested CPU loader, without running test_nllb.py.
        tokenizer = AutoTokenizer.from_pretrained(
            str(NLLB_TOKENIZER), extra_special_tokens={}
        )
        tokenizer.add_special_tokens(
            {"additional_special_tokens": list(NLLB_TAGS.values())},
            replace_additional_special_tokens=False,
        )
        ids = {key: tokenizer.convert_tokens_to_ids(tag)
               for key, tag in NLLB_TAGS.items()}
        if ids != NLLB_IDS or len(tokenizer) != 256206:
            raise RuntimeError(f"Unexpected NLLB dialect vocabulary: {ids}")

        base = AutoModelForSeq2SeqLM.from_pretrained(
            base_name, dtype=torch.float32, low_cpu_mem_usage=True
        )
        parent = PeftModel.from_pretrained(
            base, str(NLLB_PARENT), is_trainable=False
        )
        merged = parent.merge_and_unload()
        del parent, base
        gc.collect()
        merged.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        model = PeftModel.from_pretrained(
            merged, str(NLLB_CORRECTED), is_trainable=False
        )

        # Merge the corrected LoRA adapter for faster CPU inference.
        model = model.merge_and_unload(safe_merge=True)
        gc.collect()

        model.eval()
        model.config.use_cache = True
        if model.get_input_embeddings().weight.shape[0] != len(tokenizer):
            raise RuntimeError("NLLB embedding/tokenizer size mismatch")
        _model, _tokenizer, _loaded = model, tokenizer, identity
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if kind == "mt5":
        # The exported checkpoint contains tokenizer.json but not spiece.model.
        # Fast tokenizer loads the saved JSON directly; slow tokenizer may fail.
        tokenizer = AutoTokenizer.from_pretrained(str(cp), use_fast=True)
    elif kind == "mbart":
        tokenizer = AutoTokenizer.from_pretrained(str(cp), src_lang="en_XX", tgt_lang="tl_XX")

    base = AutoModelForSeq2SeqLM.from_pretrained(
        base_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, str(cp), is_trainable=False).to(device)
    model.eval()
    model.config.use_cache = True
    _model, _tokenizer, _loaded = model, tokenizer, identity


def neural_translate(text: str, source_lang: str, target_lang: str, direction):
    """Actual Epoch-15 mT5 output, using the four exact training prefixes."""
    import torch
    prompt = MT5_PREFIXES[(source_lang, target_lang)] + text
    with _model_lock:
        _ensure_neural("mt5")
        device = next(_model.parameters()).device
        inputs = _tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=128,
        ).to(device)
        with torch.inference_mode():
            generated = _model.generate(
                **inputs,
                num_beams=2,
                do_sample=False,
                max_new_tokens=64,
                use_cache=True,
            )
        result = _tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        return result.strip(), "mT5-base LoRA Epoch 15 (four-direction neural; experimental)"


def nllb_translate(text: str, source_lang: str, target_lang: str):
    """Corrected Epoch 3 output using the tested dialect-token pipeline."""
    import torch
    with _model_lock:
        _ensure_neural("nllb")
        _tokenizer.src_lang = NLLB_TAGS[source_lang]
        _tokenizer.tgt_lang = NLLB_TAGS[target_lang]
        device = next(_model.parameters()).device
        inputs = _tokenizer(text, return_tensors="pt").to(device)
        sequence = inputs["input_ids"][0].tolist()
        if NLLB_IDS[source_lang] not in (sequence[0], sequence[-1]):
            raise RuntimeError("NLLB source dialect token missing")
        # Use the validated six-thread CPU inference configuration.
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(6)
            with torch.inference_mode():
                output = _model.generate(
                    **inputs,
                    forced_bos_token_id=NLLB_IDS[target_lang],
                    num_beams=2,
                    do_sample=False,
                    max_new_tokens=64,
                )
        finally:
            torch.set_num_threads(previous_threads)
        result = _tokenizer.batch_decode(output, skip_special_tokens=True)[0]
        return result.strip(), "NLLB-200 corrected LoRA Epoch 3 (experimental)"


@app.post("/api/v1/translate")
def translate(req: TranslateRequest):
    text = req.source_text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Enter a nonblank source sentence.")
    route = (req.source_lang, req.target_lang)
    if route not in DIRECTIONS:
        raise HTTPException(status_code=400, detail="Unsupported direction")
    source_name, target_name, direction = DIRECTIONS[route]

    if req.mode == "nllb" and direction is None:
        raise HTTPException(status_code=400, detail="NLLB supports Virac to Pandan and Pandan to Virac only.")

    start = time.perf_counter()
    if direction and req.mode == "best_validation":
        known = match_training(direction, text)
        if known is not None:
            translated, method, status = known, "Exact approved training-pair lookup", "training_sentence_match"
        else:
            translated, used_template = TEMPLATE_ADAPTER.translate(text, direction)
            method = (
                "Step 136: source-matched training template adaptation"
                if used_template else "Step 133: training-derived contextual rules"
            )
            status = "unverified_training_template" if used_template else "unverified_context_conversion"
    else:
        try:
            if req.mode == "nllb":
                translated, method = nllb_translate(text, req.source_lang, req.target_lang)
            else:
                translated, method = neural_translate(text, req.source_lang, req.target_lang, direction)
            status = "experimental_neural_unverified"
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"NMT unavailable: {type(exc).__name__}: {exc}") from exc
    latency = round((time.perf_counter() - start) * 1000, 1)
    return {
        "status": "success", "translated_text": translated,
        "method": method, "translation_quality": status,
        "confidence_score": None, "inference_latency_ms": latency,
        "notice": "Research prototype: meaning and grammar are not guaranteed."
    }

@app.post("/api/v1/feedback")
def feedback(req: FeedbackRequest):
    if (req.source_lang, req.target_lang) not in DIRECTIONS:
        raise HTTPException(status_code=400, detail="Unsupported direction")
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """INSERT INTO feedback
               (source_text, source_lang, target_lang, translated_text, note)
               VALUES (?, ?, ?, ?, ?)""",
            (req.source_text, req.source_lang, req.target_lang, req.translated_text, req.note),
        )
        return {"status":"saved", "feedback_id":cursor.lastrowid}
