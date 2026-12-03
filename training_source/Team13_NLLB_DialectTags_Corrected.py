"""Team 13: NLLB dialect-tag fine-tuning.

Addresses the previous tgl_Latn -> tgl_Latn language-conditioning problem.
The experiment uses only approved training and validation examples, and it
reports actual results rather than asserting accuracy. Requires Colab T4.
"""

from pathlib import Path
import importlib.metadata as md
import subprocess, sys

# Every new Colab account/runtime may lack these packages.
try:
    import sacrebleu
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'sacrebleu>=2.4,<3'])

try:
    v = md.version('torchao')
    from packaging.version import Version
    if Version(v) < Version('0.16'):
        if 'torchao' in sys.modules:
            raise RuntimeError('torchao already imported; restart Colab runtime first.')
        subprocess.check_call([sys.executable, '-m', 'pip', 'uninstall', '-y', 'torchao'])
except md.PackageNotFoundError:
    pass

import gc, json, math, random, re, hashlib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from sacrebleu.metrics import CHRF
from google.colab import drive
from IPython.display import display
from tqdm.auto import tqdm

assert torch.cuda.is_available(), 'Enable T4 GPU.'
assert torch.cuda.get_device_properties(0).total_memory >= 12*1024**3, 'GPU VRAM below 12 GB; not safe to run NLLB.'
ROOT = Path('/content/drive/MyDrive')
if not ROOT.is_dir():
    drive.mount('/content/drive')

DATA = ROOT / 'Team_13_NMT_Backup'
OLDER = ROOT / 'Team_13_NLLB_Epoch3_Virac_to_Pandan' / 'epoch_03'
OUT = ROOT / 'Team_13_NLLB_DistinctDialectCodes_v1'
MODEL_ID = 'facebook/nllb-200-distilled-600M'
EPOCHS = 3
BATCH_SIZE = 2
GRAD_ACCUM = 8
LEARNING_RATE = 2e-4
MAX_LEN = 128
LANG = {'Virac':'<virac_Bikol>', 'Pandan':'<pandan_Bikol>'}
DIRECTIONS = [('Virac_to_Pandan','Virac','Pandan'),('Pandan_to_Virac','Pandan','Virac')]

assert not OUT.exists(), ('Output already exists. Do not overwrite trained files: ' + str(OUT))
assert (OLDER / 'adapter_config.json').is_file(), 'Epoch3 NLLB adapter not found.'

def read_split(name, expected):
    p = DATA / ('Team_13_' + name + '.csv')
    assert p.is_file(), f'Missing {p}'
    df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    assert len(df) == expected and list(df.columns) == ['English','Virac','Pandan']
    assert df[['English','Virac','Pandan']].apply(lambda s:s.str.strip().ne('')).all().all()
    return df

train = read_split('Train',1050)
val = read_split('Validation',225)
assert set(map(tuple, train.values)).isdisjoint(set(map(tuple, val.values))), 'Train/validation overlap'

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

print('TEAM 13 — DISTINCT DIALECT LANGUAGE IDENTIFIERS')
print('Original code: tgl_Latn -> tgl_Latn')
print('Corrected codes:', LANG)
print('Starting from NLLB Virac->Pandan Epoch 3 adapter merged into base.')
print('Training: 2,100 direction-specific pairs per epoch, 3 epochs maximum.')

# The old adapter learned some lexical conversions. Preserve this work.
base = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, dtype=torch.float16, low_cpu_mem_usage=True)
old = PeftModel.from_pretrained(base, str(OLDER), is_trainable=False)
merged = old.merge_and_unload()
del old, base
gc.collect()
torch.cuda.empty_cache()

# Introduce real, distinct source and target dialect identifiers.
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, src_lang='tgl_Latn', tgt_lang='tgl_Latn')
tokenizer.add_special_tokens({'additional_special_tokens': list(LANG.values())}, replace_additional_special_tokens=False)
old_vocab_size = merged.get_input_embeddings().weight.shape[0]
merged.resize_token_embeddings(len(tokenizer), mean_resizing=False)
assert len(tokenizer) == old_vocab_size + 2, (old_vocab_size, len(tokenizer))
lang_ids = {k:tokenizer.convert_tokens_to_ids(v) for k,v in LANG.items()}
assert len(set(lang_ids.values())) == 2
assert all(i != tokenizer.unk_token_id for i in lang_ids.values())

# Initialize both new token embeddings from the closest available NLLB proxy.
proxy = tokenizer.convert_tokens_to_ids('tgl_Latn')
with torch.no_grad():
    embed = merged.get_input_embeddings().weight
    for i in lang_ids.values():
        embed[i].copy_(embed[proxy].clone())

# Important: train the two new language embeddings, not only attention LoRA.
lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias='none',
    target_modules=['q_proj','k_proj','v_proj','out_proj'],
    task_type=TaskType.SEQ_2_SEQ_LM,
    trainable_token_indices=list(lang_ids.values()),
    ensure_weight_tying=True,
)
model = get_peft_model(merged, lora).to('cuda')
model.config.use_cache = False
model.print_trainable_parameters()

class PairDataset(Dataset):
    def __init__(self, frame):
        self.data = []
        for _,src,tgt in DIRECTIONS:
            tokenizer.src_lang = LANG[src]
            tokenizer.tgt_lang = LANG[tgt]
            enc = tokenizer(frame[src].tolist(), truncation=False)
            labels = tokenizer(text_target=frame[tgt].tolist(), truncation=False)['input_ids']
            for a,b in zip(enc['input_ids'], labels):
                assert len(a)<=MAX_LEN and len(b)<=MAX_LEN, 'Unexpected long sentence; do not truncate.'
                assert a[0]==lang_ids[src], ('bad source language token',a[0],lang_ids[src])
                assert b[0]==lang_ids[tgt], ('bad target language token',b[0],lang_ids[tgt])
                self.data.append({'input_ids':a,'attention_mask':[1]*len(a),'labels':b})
    def __len__(self):return len(self.data)
    def __getitem__(self,i):return self.data[i]

training = PairDataset(train)
validation = PairDataset(val)
assert len(training)==2100 and len(validation)==450

collator = DataCollatorForSeq2Seq(tokenizer=tokenizer,label_pad_token_id=-100,pad_to_multiple_of=8)
gen = torch.Generator().manual_seed(42)
train_loader = DataLoader(training,batch_size=BATCH_SIZE,shuffle=True,generator=gen,collate_fn=collator,num_workers=0)
val_loader = DataLoader(validation,batch_size=4,shuffle=False,collate_fn=collator,num_workers=0)
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE)
scaler = torch.amp.GradScaler('cuda')
metric = CHRF(word_order=2)

OUT.mkdir(parents=True,exist_ok=False)
tokenizer.save_pretrained(str(OUT/'tokenizer'))
(OUT/'experiment.json').write_text(json.dumps({
    'parent_adapter':str(OLDER), 'model':MODEL_ID, 'special_tokens':LANG,
    'direction_pairs':2100, 'epochs':EPOCHS, 'test_accessed':False,
    'note':'Rebuild base from pretrained model + parent adapter merge, add tokens, then load saved LoRA adapter',
},indent=2),encoding='utf-8')

@torch.inference_mode()
def predict_direction(source_col, target_col):
    model.eval()
    model.config.use_cache = True
    tokenizer.src_lang = LANG[source_col]
    tokenizer.tgt_lang = LANG[target_col]
    actual = val[source_col].tolist()
    preds = []
    for start in range(0,len(actual),4):
        batch = tokenizer(actual[start:start+4],padding=True,truncation=False,return_tensors='pt').to('cuda')
        out = model.generate(**batch, forced_bos_token_id=lang_ids[target_col],num_beams=2,do_sample=False,max_new_tokens=128)
        preds += tokenizer.batch_decode(out,skip_special_tokens=True)
    return preds

def normalized(text):return ' '.join(str(text).casefold().split())

history = []
for epoch in range(1,EPOCHS+1):
    model.train()
    model.config.use_cache=False
    optimizer.zero_grad(set_to_none=True)
    running=0.0
    for idx,batch in enumerate(tqdm(train_loader,desc=f'Dialect-tags epoch {epoch}'),start=1):
        batch={k:v.to('cuda') for k,v in batch.items()}
        group=min(GRAD_ACCUM,len(train_loader)-((idx-1)//GRAD_ACCUM)*GRAD_ACCUM)
        with torch.autocast('cuda',dtype=torch.float16):
            loss=model(**batch).loss
        if not torch.isfinite(loss).item():
            raise RuntimeError(f'Non-finite loss at epoch {epoch}, batch {idx}')
        running += loss.item()
        scaler.scale(loss/group).backward()
        if idx%GRAD_ACCUM==0 or idx==len(train_loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params,1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

    model.eval()
    total=0.0
    with torch.inference_mode():
        for batch in val_loader:
            batch={k:v.to('cuda') for k,v in batch.items()}
            with torch.autocast('cuda',dtype=torch.float16):
                total += model(**batch).loss.item()
    val_loss=total/len(val_loader)

    per_direction=[]
    for direction,src,tgt in DIRECTIONS:
        pred=predict_direction(src,tgt)
        references=val[tgt].tolist()
        inputs=val[src].tolist()
        row={'Epoch':epoch,'Direction':direction,'chrF++':round(metric.corpus_score(pred,[references]).score,2),
             'Exact':sum(normalized(p)==normalized(r) for p,r in zip(pred,references)),
             'Incorrect Full Copies':sum(normalized(p)==normalized(s) and normalized(s)!=normalized(r)
                  for p,s,r in zip(pred,inputs,references)),
             'Training Loss':round(running/len(train_loader),4),'Validation Loss':round(val_loss,4)}
        per_direction.append(row)
        pd.DataFrame({'Source':inputs,'Reference':references,'Prediction':pred}).to_csv(
            OUT/f'{direction}_epoch_{epoch:02d}_predictions.csv',index=False,encoding='utf-8-sig')
    history.extend(per_direction)
    pd.DataFrame(history).to_csv(OUT/'validation_history.csv',index=False,encoding='utf-8-sig')
    ckpt=OUT/f'epoch_{epoch:02d}'
    ckpt.mkdir(exist_ok=False)
    model.save_pretrained(str(ckpt),safe_serialization=True)
    tokenizer.save_pretrained(str(ckpt))
    print('\nACTUAL VALIDATION RESULTS:')
    display(pd.DataFrame(per_direction))

print('\nCOMPLETED: Distinct dialect ID fine-tuning')
print('Previous neural validation baselines: V->P chrF++ 81.65 (Epoch 3), P->V chrF++ 80.67 (Epoch 2).')
print('Previous Step 133 rule validation baselines: V->P 87.30, P->V 87.41.')
print('Do not call this a fix unless the actual unseen validation translations improve.')
print('Outputs:',OUT)
print('Test data: NOT ACCESSED')
