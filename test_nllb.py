
import gc
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parent / "models" / "nllb_bundle"

PARENT = ROOT / "Team_13_NLLB_Epoch3_Virac_to_Pandan" / "epoch_03"
CORRECTED = ROOT / "Team_13_NLLB_DistinctDialectCodes_v1" / "epoch_03"
TOKENIZER = ROOT / "Team_13_NLLB_DistinctDialectCodes_v1" / "tokenizer"

LANG = {
    "Virac": "<virac_Bikol>",
    "Pandan": "<pandan_Bikol>"
}

print("=== LOADING NLLB TOKENIZER ===", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    str(TOKENIZER),
    extra_special_tokens={}
)

tokenizer.add_special_tokens(
    {"additional_special_tokens": list(LANG.values())},
    replace_additional_special_tokens=False
)

lang_ids = {
    name: tokenizer.convert_tokens_to_ids(tag)
    for name, tag in LANG.items()
}

assert lang_ids == {
    "Virac": 256204,
    "Pandan": 256205
}

assert len(tokenizer) == 256206

print("Tokenizer verified:", lang_ids, flush=True)

print("\n=== LOADING BASE MODEL ===", flush=True)
start = time.perf_counter()

base = AutoModelForSeq2SeqLM.from_pretrained(
    "facebook/nllb-200-distilled-600M",
    dtype=torch.float32,
    low_cpu_mem_usage=True
)

print("=== LOADING PARENT ADAPTER ===", flush=True)

parent = PeftModel.from_pretrained(
    base,
    str(PARENT),
    is_trainable=False
)

print("=== MERGING PARENT ===", flush=True)

merged = parent.merge_and_unload()

del parent, base
gc.collect()

print("=== RESTORING DIALECT VOCABULARY ===", flush=True)

merged.resize_token_embeddings(
    len(tokenizer),
    mean_resizing=False
)

print("=== LOADING CORRECTED EPOCH 3 ===", flush=True)

model = PeftModel.from_pretrained(
    merged,
    str(CORRECTED),
    is_trainable=False
)

model.eval()
model.config.use_cache = True

assert model.get_input_embeddings().weight.shape[0] == len(tokenizer)

print("\nNLLB MODEL LOADED SUCCESSFULLY", flush=True)
print("Load seconds:", round(time.perf_counter() - start, 2))

tests = [
    ("Virac", "Pandan", "Nagdangog ako ning estorya."),
    ("Pandan", "Virac", "Nagdungog ako ning istorya.")
]

for source_lang, target_lang, text in tests:
    print(f"\n=== {source_lang} TO {target_lang} ===", flush=True)

    tokenizer.src_lang = LANG[source_lang]
    tokenizer.tgt_lang = LANG[target_lang]

    inputs = tokenizer(text, return_tensors="pt")

    token_sequence = inputs["input_ids"][0].tolist()

    assert lang_ids[source_lang] in (
        token_sequence[0], token_sequence[-1]
    )

    start = time.perf_counter()

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            forced_bos_token_id=lang_ids[target_lang],
            num_beams=2,
            do_sample=False,
            max_new_tokens=64
        )

    translation = tokenizer.batch_decode(
        output,
        skip_special_tokens=True
    )[0]

    latency = (time.perf_counter() - start) * 1000

    print("Input:", text)
    print("Translation:", translation)
    print("Inference latency (ms):", round(latency, 2))

print("\n=== BOTH NLLB DIRECTIONS TESTED ===")
