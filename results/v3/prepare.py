import os
WORK='.'
if os.path.exists('real_multi_dataset_output_length.parquet'):raise SystemExit('Using existing parquet. Move it to rebuild.')
# 2. Configuration
MAX_PER_DATASET = 12000   # up to ~48k total real prompts across 4 datasets (fast on Kaggle T4/P100)
TARGET_TOKENIZER = 'gpt2' # change to 'Qwen/Qwen2.5-0.5B-Instruct' if evaluating Qwen token lengths
MAX_ENCODER_LEN = 192     # 128, 192, or 256
MAX_GEN_CAP = 1024        # samples >= cap are marked hit_max_tokens=True (censored)
BATCH_SIZE = 32
EPOCHS = 4
LR_HEAD = 3e-4
LR_BACKBONE = 2e-5
WEIGHT_DECAY = 0.01
PATIENCE = 2
SEED = 42
# 3. Multi-Dataset Ingestion + Target Tokenization + Leak-Free Hash-Grouped Splits
import csv, hashlib, json, time
import numpy as np
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(TARGET_TOKENIZER)
rng = np.random.default_rng(SEED)
records = []

def add_sample(prompt, response, task, source, lic, target_model):
    p = (prompt or '').strip()
    r = (response or '').strip()
    if len(p) < 5 or len(r) < 2:
        return
    p_tok = len(tok.encode(p, truncation=True, max_length=MAX_GEN_CAP))
    r_tok = len(tok.encode(r, truncation=True, max_length=MAX_GEN_CAP))
    ph = hashlib.sha256(' '.join(p.lower().split()).encode('utf-8', errors='ignore')).hexdigest()[:16]
    records.append({
        'prompt_hash': ph,
        'prompt_text': p[:2500],
        'prompt_tokens': int(p_tok),
        'task': task,
        'target_model': target_model,
        'response_tokens': int(max(1, r_tok)),
        'hit_max_tokens': bool(r_tok >= MAX_GEN_CAP),
        'source_dataset': source,
        'license': lic,
    })

# Dataset 1: Databricks Dolly-15k (human-written, CC-BY-SA-3.0)
try:
    ds1 = load_dataset('databricks/databricks-dolly-15k', split='train')
    tmap = {'summarization': 'summarize', 'information_extraction': 'summarize',
            'brainstorming': 'reasoning', 'creative_writing': 'reasoning'}
    for ex in ds1.select(range(min(len(ds1), MAX_PER_DATASET))):
        pr = f"{ex['instruction']}\n\nContext: {ex['context']}" if ex.get('context') else ex['instruction']
        add_sample(pr, ex['response'], tmap.get(ex['category'], 'chat'),
                   'databricks/databricks-dolly-15k', 'CC-BY-SA-3.0', 'dolly_human')
    print('Loaded Dolly-15k:', len(records))
except Exception as e:
    print('Dolly-15k skipped:', e)

# Dataset 2: OpenAssistant oasst1 (English first-turn user->assistant pairs, Apache-2.0)
try:
    ds2 = load_dataset('OpenAssistant/oasst1', split='train')
    by_id = {ex['message_id']: ex for ex in ds2 if ex.get('lang') == 'en'}
    added_oasst = 0
    for ex in by_id.values():
        if ex.get('role') == 'assistant' and ex.get('parent_id') in by_id:
            par = by_id[ex['parent_id']]
            if par.get('role') == 'prompter':
                task = 'code' if '```' in ex['text'] or 'def ' in ex['text'] else 'chat'
                add_sample(par['text'], ex['text'], task,
                           'OpenAssistant/oasst1', 'Apache-2.0', 'oasst1_human')
                added_oasst += 1
                if added_oasst >= MAX_PER_DATASET:
                    break
    print('Loaded OASST1 pairs:', added_oasst, '| Total:', len(records))
except Exception as e:
    print('OASST1 skipped:', e)

# Dataset 3: Stanford Alpaca (52k instruction prompts, CC-BY-NC-4.0)
try:
    ds3 = load_dataset('tatsu-lab/alpaca', split='train').shuffle(seed=SEED)
    n3 = 0
    for ex in ds3.select(range(min(len(ds3), MAX_PER_DATASET))):
        pr = f"{ex['instruction']}\n\nInput: {ex['input']}" if ex.get('input') else ex['instruction']
        low = pr.lower()
        task = 'summarize' if 'summarize' in low else ('code' if 'python' in low or 'code' in low else 'chat')
        add_sample(pr, ex['output'], task, 'tatsu-lab/alpaca', 'CC-BY-NC-4.0', 'alpaca_gpt')
        n3 += 1
    print('Loaded Alpaca:', n3, '| Total:', len(records))
except Exception as e:
    print('Alpaca skipped:', e)

# Dataset 4: Python Code Instructions 18k (code generation length distribution)
try:
    ds4 = load_dataset('iamtarun/python_code_instructions_18k_alpaca', split='train').shuffle(seed=SEED)
    n4 = 0
    for ex in ds4.select(range(min(len(ds4), MAX_PER_DATASET))):
        pr = f"{ex['instruction']}\n{ex['input']}" if ex.get('input') else ex['instruction']
        add_sample(pr, ex['output'], 'code',
                   'iamtarun/python_code_instructions_18k_alpaca', 'Apache-2.0', 'code_alpaca')
        n4 += 1
    print('Loaded Code Instructions:', n4, '| Total:', len(records))
except Exception as e:
    print('Code Instructions skipped:', e)

df = pd.DataFrame(records).drop_duplicates(subset=['prompt_hash']).reset_index(drop=True)
df = df[~df['hit_max_tokens']].reset_index(drop=True)

# Leak-free split assignment by unique prompt_hash
hashes = df['prompt_hash'].unique()
rng.shuffle(hashes)
n_tot = len(hashes)
split_map = {}
for idx, h in enumerate(hashes):
    frac = idx / max(1, n_tot)
    split_map[h] = 'train' if frac < 0.70 else ('val' if frac < 0.80 else ('calibration' if frac < 0.90 else 'test'))
df['split'] = df['prompt_hash'].map(split_map)

out_ds_path = os.path.join(WORK, 'real_multi_dataset_output_length.parquet')
if df.source_dataset.nunique()!=4: raise RuntimeError('Missing source. Use original Kaggle parquet or retry.')
df.to_parquet(out_ds_path, index=False)
print('Final deduplicated uncensored samples:', len(df))
print(df.groupby(['source_dataset', 'split']).size().unstack(fill_value=0))
print('\nResponse token summary by task:')
print(df.groupby('task')['response_tokens'].describe(percentiles=[0.5, 0.9]))
