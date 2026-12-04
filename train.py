"""Team 13: standalone mT5 LoRA training entry point.

Adapted from Team_13_Original_Source.ipynb, cells 111–116 (Steps 82–86),
with the recovered checkpoint continuation procedure as context. This is a
new portable implementation, not the original historical script verbatim.

Default: validate train/validation data and print the training configuration.
--smoke-test: one diagnostic GPU optimizer update; no checkpoint is saved.
--train --output-dir NEW_DIRECTORY: run the full 15-epoch experiment on GPU.
The held-out test split is never opened by this script.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = 'google/mt5-base'
SEED = 42
EPOCHS = 15
BATCH = 2
VAL_BATCH = 4
ACCUM = 8
LR = 3e-4
RANK = 8
ALPHA = 16
DROPOUT = 0.05
COLUMNS = ('English', 'Virac', 'Pandan')
DIRECTIONS = (
    ('English', 'Virac', 'Translate English to Virac Bikol: '),
    ('English', 'Pandan', 'Translate English to Pandan Bikol: '),
    ('Virac', 'Pandan', 'Translate Virac Bikol to Pandan Bikol: '),
    ('Pandan', 'Virac', 'Translate Pandan Bikol to Virac Bikol: '),
)


def read_split(directory, split, expected):
    path = directory / f'Team_13_{split}.csv'
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f'Unexpected columns: {path}')
        rows = list(reader)
    if len(rows) != expected or any(
        not row.get(c) or not row[c].strip() for row in rows for c in COLUMNS
    ):
        raise ValueError(f'Invalid row count or empty text: {path}')
    return rows


def normalize(text):
    return ' '.join(text.casefold().split())


def prepare(directory):
    train = read_split(directory, 'Train', 1050)
    validation = read_split(directory, 'Validation', 225)
    for column in COLUMNS:
        shared = {normalize(r[column]) for r in train} & {
            normalize(r[column]) for r in validation
        }
        if shared:
            raise ValueError(f'{column}: {len(shared)} train/validation overlaps')
        print(f'{column}: 0 normalized train/validation overlaps')
    def pairs(rows):
        return [(prefix + r[src].strip(), r[tgt].strip())
                for r in rows for src, tgt, prefix in DIRECTIONS]
    return pairs(train), pairs(validation)


def settings(train_count, val_count):
    updates = math.ceil(math.ceil(train_count / BATCH) / ACCUM)
    return dict(base_model=MODEL, seed=SEED, epochs=EPOCHS,
                train_examples=train_count, validation_examples=val_count,
                batch_size=BATCH, validation_batch_size=VAL_BATCH,
                gradient_accumulation=ACCUM, learning_rate=LR,
                lora_rank=RANK, lora_alpha=ALPHA, lora_dropout=DROPOUT,
                target_modules=['q', 'v'], optimizer='AdamW',
                schedule='linear decay with warmup', max_grad_norm=1.0,
                updates_per_epoch=updates, total_updates=updates * EPOCHS,
                warmup_steps=math.ceil(updates * EPOCHS * .10))


def run_training(train, validation, config, output, smoke=False):
    # Import GPU dependencies only when explicitly requested.
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM,
                              DataCollatorForSeq2Seq,
                              get_linear_schedule_with_warmup)
    from peft import LoraConfig, TaskType, get_peft_model

    if not torch.cuda.is_available():
        raise RuntimeError('GPU required. Use a GPU-enabled Colab runtime.')
    if not smoke:
        if output is None:
            raise ValueError('--train requires --output-dir NEW_DIRECTORY')
        output = output.resolve()
        # Reject paths inside the deployed checkpoint directory.
        if output.is_relative_to(ROOT / 'models') or output == ROOT:
            raise ValueError('Choose a new output directory outside models/.')
        if output.exists():
            raise FileExistsError(f'Will not overwrite {output}')

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=False)

    # Derive token limits only from the training and validation data, as in Step 82.
    combined = train + validation
    source_max = max(map(len, tokenizer([s for s, _ in combined],
                                       truncation=False)['input_ids']))
    target_max = max(map(len, tokenizer(text_target=[t for _, t in combined],
                                       truncation=False)['input_ids']))
    source_limit = max(64, math.ceil(source_max / 8) * 8)
    target_limit = max(64, math.ceil(target_max / 8) * 8)
    if max(source_limit, target_limit) > 256:
        raise ValueError('Token limit exceeds historical maximum of 256.')
    config.update(source_max_length=source_limit, target_max_length=target_limit)
    print('Token limits:', source_limit, target_limit, flush=True)

    def encode(pairs):
        source = tokenizer([s for s, _ in pairs], truncation=True,
                           max_length=source_limit, padding=False)
        labels = tokenizer(text_target=[t for _, t in pairs], truncation=True,
                           max_length=target_limit, padding=False)['input_ids']
        return [dict(input_ids=a, attention_mask=b, labels=c)
                for a, b, c in zip(source['input_ids'], source['attention_mask'], labels)]

    # Smoke mode uses a small diagnostic subset, never the test data.
    train_data = encode(train[:BATCH * ACCUM] if smoke else train)
    val_data = encode(validation[:VAL_BATCH] if smoke else validation)
    base = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL, dtype=torch.float32, low_cpu_mem_usage=True)
    model = get_peft_model(base, LoraConfig(
        r=RANK, lora_alpha=ALPHA, lora_dropout=DROPOUT,
        target_modules=['q', 'v'], bias='none', task_type=TaskType.SEQ_2_SEQ_LM
    )).to('cuda')
    model.config.use_cache = False
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not named or not all('lora_' in n for n, _ in named):
        raise RuntimeError('Unexpected trainable parameters.')
    params = [p for _, p in named]
    model.print_trainable_parameters()
    collate = DataCollatorForSeq2Seq(tokenizer=tokenizer,
                                   label_pad_token_id=-100, pad_to_multiple_of=8)
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(train_data, batch_size=BATCH, shuffle=True,
                        generator=generator, collate_fn=collate,
                        num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_data, batch_size=VAL_BATCH, shuffle=False,
                            collate_fn=collate, num_workers=0, pin_memory=True)
    optimizer = torch.optim.AdamW(params, lr=LR)
    # Smoke uses zero warmup so the single optimizer step is nonzero.
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0 if smoke else config['warmup_steps'],
        num_training_steps=1 if smoke else config['total_updates'])
    if not smoke:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'training_config.json').write_text(json.dumps(config, indent=2) + '\n')
    history = []
    for epoch in range(1, (1 if smoke else EPOCHS) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = count = updates = 0
        for index, batch in enumerate(loader):
            batch = {k: v.to('cuda', non_blocking=True) for k, v in batch.items()}
            loss = model(**batch).loss
            if not torch.isfinite(loss).item():
                raise RuntimeError('Non-finite training loss')
            group = min(ACCUM, len(loader) - (index // ACCUM) * ACCUM)
            (loss / group).backward()
            n = batch['input_ids'].shape[0]
            loss_sum += loss.item() * n
            count += n
            if (index + 1) % ACCUM == 0 or index + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                if updates % 25 == 0:
                    print(f'Epoch {epoch}: optimizer update {updates}', flush=True)
        model.eval()
        val_sum = val_count = 0
        with torch.inference_mode():
            for batch in val_loader:
                batch = {k: v.to('cuda', non_blocking=True) for k, v in batch.items()}
                loss = model(**batch).loss
                if not torch.isfinite(loss).item():
                    raise RuntimeError('Non-finite validation loss')
                n = batch['input_ids'].shape[0]
                val_sum += loss.item() * n
                val_count += n
        if updates != (1 if smoke else config['updates_per_epoch']):
            raise RuntimeError('Unexpected optimizer update count')
        record = {'Epoch': epoch, 'Training Loss': loss_sum / count,
                  'Validation Loss': val_sum / val_count, 'Optimizer Updates': updates}
        print(json.dumps(record), flush=True)
        history.append(record)
        if not smoke:
            staging = output / f'epoch_{epoch:02d}_incomplete'
            final = output / f'epoch_{epoch:02d}'
            staging.mkdir(exist_ok=False)
            model.save_pretrained(str(staging), safe_serialization=True)
            tokenizer.save_pretrained(str(staging))
            torch.save({'completed_epoch': epoch, 'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(), 'train_generator': generator.get_state(),
                        'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                        'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                        'history': history}, staging / 'trainer_state.pt')
            if final.exists():
                raise FileExistsError(final)
            staging.rename(final)
            with (output / 'training_history.csv').open('w', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(record))
                writer.writeheader()
                writer.writerows(history)
    if smoke:
        print('=== GPU SMOKE TEST PASSED ===')
        print('Diagnostic optimizer updates: 1; no checkpoint saved.')
    else:
        print('=== NEW TRAINING RUN COMPLETE ===')
        print('Output:', output)
    print('Existing deployed checkpoints: PRESERVED')
    print('Held-out test data: NOT ACCESSED')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output-dir', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='Read-only validation (default).')
    mode.add_argument('--smoke-test', action='store_true', help='One diagnostic GPU optimizer update; no saved checkpoint.')
    mode.add_argument('--train', action='store_true', help='Run a new full 15-epoch mT5 experiment on GPU.')
    args = parser.parse_args()
    if args.train and args.output_dir is None:
        parser.error('--train requires --output-dir NEW_DIRECTORY')
    train, validation = prepare(args.data_dir)
    config = settings(len(train), len(validation))
    print(json.dumps(config, indent=2))
    if args.train or args.smoke_test:
        run_training(train, validation, config, args.output_dir, smoke=args.smoke_test)
    else:
        print('=== TRAIN.PY PRECHECK PASSED ===')
        print('Model loading: NOT PERFORMED')
        print('Training: NOT PERFORMED')
        print('Held-out test data: NOT ACCESSED')
        print('Existing checkpoints: PRESERVED')


if __name__ == '__main__':
    main()
