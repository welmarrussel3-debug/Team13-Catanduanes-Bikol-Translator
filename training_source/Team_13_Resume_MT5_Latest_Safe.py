# TEAM 13 — SAFE MT5 RESUME FROM LATEST FULLY SAVED EPOCH
# Self-contained. Original 1050/225 splits; four directions; no test access.
# Only load torch checkpoints created by your own trusted Colab notebook.
import os, gc, math, random, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, get_linear_schedule_with_warmup
from peft import PeftModel
from google.colab import drive

print('TEAM 13 — RESUME MT5 FROM LATEST SAVED EPOCH')
print('=' * 65)
assert torch.cuda.is_available(), 'Please connect a GPU runtime before training.'
if not Path('/content/drive/MyDrive').is_dir():
    drive.mount('/content/drive')
ROOT = Path('/content/drive/MyDrive/Team_13_NMT_Backup')
OUT = Path('/content/drive/MyDrive/Team_13_MT5_Four_Directions_v1')
assert ROOT.is_dir() and OUT.is_dir(), (
    'Shared folders are not visible in this account\'s MyDrive. '
    'In Google Drive > Shared with me, add a shortcut for BOTH folders to MyDrive '
    'using their original names; then rerun this cell.'
)
HISTORY = OUT / 'training_history.csv'
assert HISTORY.is_file(), f'Missing history: {HISTORY}'
history = pd.read_csv(HISTORY)
assert 'Epoch' in history.columns
completed = history['Epoch'].astype(int).tolist()
assert completed == list(range(1, len(completed) + 1)), f'Unexpected epoch history: {completed}'
last_epoch = completed[-1]
assert 8 <= last_epoch <= 15, f'Expected saved Epoch 8 or newer, found {last_epoch}'
CKPT = OUT / f'epoch_{last_epoch:02d}'
state_path = CKPT / 'trainer_state.pt'
assert state_path.is_file() and (CKPT / 'adapter_config.json').is_file(), f'Incomplete checkpoint: {CKPT}'
assert any((CKPT / f).is_file() for f in ('adapter_model.safetensors', 'adapter_model.bin'))
assert not (OUT / 'training_history_pending.csv').exists(), (
    'An unfinished history save exists. Inspect it before continuing.'
)
for epoch in range(last_epoch + 1, 16):
    assert not (OUT / f'epoch_{epoch:02d}').exists(), f'Unrecorded checkpoint exists: epoch_{epoch:02d}'
    assert not (OUT / f'epoch_{epoch:02d}_incomplete').exists(), f'Incomplete checkpoint exists: epoch_{epoch:02d}'

# Check saved state BEFORE allocating GPU memory.
saved = torch.load(state_path, map_location='cpu', weights_only=False)
assert saved['completed_epoch'] == last_epoch
assert saved['scheduler']['last_epoch'] == last_epoch * 263
assert len(saved['optimizer']['state']) == 144
print('Last saved epoch:', last_epoch)
print('Next epoch:', last_epoch + 1 if last_epoch < 15 else 'Training already complete')
print('Checkpoint:', CKPT)
if last_epoch == 15:
    print('All 15 epochs are already saved. No training necessary.')
else:
    # Use original approved split (NOT the 1003-row candidate).
    def load_split(name, n):
        path = ROOT / f'Team_13_{name}.csv'
        assert path.is_file(), f'Missing original split: {path}'
        df = pd.read_csv(path, encoding='utf-8-sig', dtype=str, keep_default_na=False)
        assert len(df) == n and list(df.columns) == ['English','Virac','Pandan']
        assert df.apply(lambda col: col.str.strip().ne('')).all().all()
        return df

    training = load_split('Train', 1050)
    validation = load_split('Validation', 225)

    def make_pairs(df):
        pairs = []
        for _, r in df.iterrows():
            en, vi, pa = (str(r[c]).strip() for c in ('English','Virac','Pandan'))
            pairs.extend([
                ('Translate English to Virac Bikol: ' + en, vi),
                ('Translate English to Pandan Bikol: ' + en, pa),
                ('Translate Virac Bikol to Pandan Bikol: ' + vi, pa),
                ('Translate Pandan Bikol to Virac Bikol: ' + pa, vi),
            ])
        return pairs

    train_pairs, val_pairs = make_pairs(training), make_pairs(validation)
    assert len(train_pairs) == 4200 and len(val_pairs) == 900

    # Free old notebook models if this is rerun in a populated runtime.
    for name in ('mt5_model','mt5_base','mt5_optimizer','mt5_scheduler'):
        if name in globals():
            del globals()[name]
    gc.collect()
    torch.cuda.empty_cache()

    print('Restoring tokenizer and model from:', CKPT)
    tokenizer = AutoTokenizer.from_pretrained(str(CKPT), use_fast=False)
    base = AutoModelForSeq2SeqLM.from_pretrained(
        'google/mt5-base', dtype=torch.float32, low_cpu_mem_usage=True
    )
    model = PeftModel.from_pretrained(base, str(CKPT), is_trainable=True).to('cuda')
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == 884736

    class PairsDataset(Dataset):
        def __init__(self, pairs):
            sources, targets = zip(*pairs)
            self.src = tokenizer(list(sources), max_length=64, truncation=True, padding=False)
            self.tgt = tokenizer(text_target=list(targets), max_length=64, truncation=True, padding=False)
        def __len__(self):
            return len(self.src['input_ids'])
        def __getitem__(self, i):
            return {
                'input_ids': self.src['input_ids'][i],
                'attention_mask': self.src['attention_mask'][i],
                'labels': self.tgt['input_ids'][i]
            }

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, label_pad_token_id=-100, pad_to_multiple_of=8
    )
    shuffle_generator = torch.Generator()
    shuffle_generator.set_state(saved['train_generator'])
    train_loader = DataLoader(
        PairsDataset(train_pairs), batch_size=2, shuffle=True,
        generator=shuffle_generator, collate_fn=collator, num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        PairsDataset(val_pairs), batch_size=4, shuffle=False,
        collate_fn=collator, num_workers=0, pin_memory=True
    )
    assert len(train_loader) == 2100 and len(val_loader) == 225
    assert math.ceil(len(train_loader)/8) == 263

    optimizer = torch.optim.AdamW(params, lr=3e-4)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=395, num_training_steps=3945
    )
    optimizer.load_state_dict(saved['optimizer'])
    scheduler.load_state_dict(saved['scheduler'])
    assert scheduler.last_epoch == last_epoch * 263

    # Restore RNG after model creation, before the first training iterator.
    assert len(saved['cuda_rng']) == torch.cuda.device_count(), 'GPU device count differs from saved state.'
    torch.set_rng_state(saved['torch_rng'])
    torch.cuda.set_rng_state_all(saved['cuda_rng'])
    random.setstate(saved['python_rng'])
    np.random.set_state(saved['numpy_rng'])
    del saved
    print('Optimizer, scheduler and shuffle states restored.')
    print('Training directions: English→Virac, English→Pandan, Virac→Pandan, Pandan→Virac')
    print('Using original train/validation data only; test set untouched.')

    # Stop if an epoch cannot be saved safely; never overwrite a checkpoint.
    for epoch in range(last_epoch + 1, 16):
        print(f'\n========== EPOCH {epoch}/15 ==========')
        assert scheduler.last_epoch == (epoch - 1) * 263
        assert int(history.iloc[-1]['Epoch']) == epoch - 1
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = n = updates = 0
        for b, batch in enumerate(tqdm(train_loader, desc=f'Epoch {epoch} train')):
            batch = {k: v.to('cuda', non_blocking=True) for k,v in batch.items()}
            loss = model(**batch).loss
            assert torch.isfinite(loss).item(), f'Nonfinite training loss at epoch {epoch}, batch {b}'
            group_start = (b // 8) * 8
            group_size = min(8, len(train_loader) - group_start)
            (loss / group_size).backward()
            bs = batch['input_ids'].shape[0]
            loss_sum += float(loss.detach()) * bs
            n += bs
            if (b + 1) % 8 == 0 or (b + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
        assert updates == 263 and scheduler.last_epoch == epoch * 263

        model.eval()
        val_sum = val_n = 0
        with torch.inference_mode():
            for batch in tqdm(val_loader, desc=f'Epoch {epoch} val'):
                batch = {k: v.to('cuda', non_blocking=True) for k,v in batch.items()}
                loss = model(**batch).loss
                assert torch.isfinite(loss).item(), f'Nonfinite validation loss at epoch {epoch}'
                bs = batch['input_ids'].shape[0]
                val_sum += float(loss.detach()) * bs
                val_n += bs
        train_loss, val_loss = loss_sum / n, val_sum / val_n
        new_history = pd.concat([history, pd.DataFrame([{
            'Epoch': epoch, 'Training Loss': train_loss,
            'Validation Loss': val_loss, 'Optimizer Updates': updates
        }])], ignore_index=True)

        staging = Path(f'/content/mt5_epoch_{epoch:02d}_staging')
        incomplete = OUT / f'epoch_{epoch:02d}_incomplete'
        final = OUT / f'epoch_{epoch:02d}'
        pending_history = OUT / 'training_history_pending.csv'
        assert not any(p.exists() for p in (staging, incomplete, final, pending_history)), 'Existing save target; stop to protect data'
        staging.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(str(staging), safe_serialization=True)
        tokenizer.save_pretrained(str(staging))
        torch.save({
            'completed_epoch': epoch,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'train_generator': shuffle_generator.get_state(),
            'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all(),
            'python_rng': random.getstate(),
            'numpy_rng': np.random.get_state(),
            'history': new_history.to_dict('records')
        }, staging / 'trainer_state.pt')
        new_history.to_csv(staging / 'training_history.csv', index=False)
        shutil.copytree(staging, incomplete)
        assert (incomplete / 'adapter_config.json').is_file()
        assert (incomplete / 'trainer_state.pt').is_file()
        assert any((incomplete / f).is_file() for f in ('adapter_model.safetensors', 'adapter_model.bin'))
        incomplete.rename(final)
        new_history.to_csv(pending_history, index=False)
        os.replace(pending_history, HISTORY)
        history = new_history
        shutil.rmtree(staging)
        print(f'Epoch {epoch} SAVED | training loss={train_loss:.6f} | validation loss={val_loss:.6f}')
        print('Checkpoint:', final, '| Scheduler step:', scheduler.last_epoch)
    print('\nTRAINING COMPLETE THROUGH EPOCH 15')
    print(history.tail(8).to_string(index=False))
    print('NOTE: Lower loss does NOT prove meaning accuracy; validation translations need checking.')
