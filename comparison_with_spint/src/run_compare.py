"""SPINT vs UT+SPINT zero-shot / few-shot decoding comparison (see SPINT_vs_UT_guide.md).

Usage, from the repository root:
    python -m src.run_compare prepare
    python -m src.run_compare train --model spint --seed 42 --gpu 0
    python -m src.run_compare eval --model spint --seed 42 --gpu 0
    python -m src.run_compare summarize
"""
import argparse
import contextlib
import csv
import glob
import io
import os
import pickle
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.data.co_rt_datamodule import (
    FEW_SHOT_TRIALS, UT_ROOT, TrialStore, build_cache, few_shot_split, group_by_session, session_batches,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / 'data' / 'co_rt_compare_cache.pkl'
RESULTS = ROOT / 'results'
INPUT_KEY = {'spint': 'fr', 'ut_spint': 'z'}
CONFIG = {'spint': 'configs/co_rt_spint.yaml', 'ut_spint': 'configs/co_rt_ut_spint.yaml'}
SNAPSHOT_EVERY = 10
CSV_FIELDS = ['model', 'setting', 'variant', 'ratio', 'domain', 'monkey', 'session', 'seed', 'R2',
              'R2_unfiltered', 'n_trials', 'n_filtered']


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg, device, calib_shape=None):
    model = instantiate(cfg.net).to(device)
    if calib_shape is not None: # materialize LazyLinear before the optimizer or load_state_dict sees it
        with torch.no_grad():
            model(torch.zeros(1, cfg.window_size, calib_shape[3], device=device), calib_trialized_neural_features=torch.zeros(calib_shape, device=device))
    return model


def calib_probe_shape(cfg):
    return (1, 1, cfg.max_trial_length, 8)


def load_trials():
    with open(CACHE_PATH, 'rb') as f:
        return pickle.load(f)


def make_store(trials, model_name, cfg, device):
    calib_length = cfg.max_trial_length if model_name == 'spint' else None
    return TrialStore(trials, INPUT_KEY[model_name], cfg.window_size, device, calib_length=calib_length)


def fit(model, model_name, stores, cfg, epochs, device, log_prefix='', checkpoint=None):
    """Adam on the last-timestep MSE; both models share this loop.

    `checkpoint` (model name, seed) resumes from and saves to the run's rolling checkpoint.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay)
    first_epoch = 0
    if checkpoint is not None and rolling_path(*checkpoint).exists():
        state = torch.load(rolling_path(*checkpoint), map_location=device)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        first_epoch = state['epoch']
        print(f'resuming after epoch {first_epoch}', flush=True)
    for epoch in range(first_epoch, epochs):
        model.train()
        start, total_loss, n_batches = time.time(), 0.0, 0
        for store, indices in session_batches(stores, cfg.batch_size):
            indices = indices.to(device)
            windows = store.windows(indices)
            if model_name == 'spint':
                calib = store.random_calibration(cfg.calibration_n_trials)
                pred = model(windows, calib_trialized_neural_features=calib)
            else:
                pred = model(windows)
            loss = torch.nn.functional.mse_loss(pred[:, -1, :], store.targets[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        if log_prefix:
            print(f'{log_prefix} epoch {epoch + 1}/{epochs} loss {total_loss / max(n_batches, 1):.4f} '
                  f'steps {n_batches} time {time.time() - start:.0f}s', flush=True)
        if checkpoint is not None:
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch + 1}, rolling_path(*checkpoint))
            if (epoch + 1) % SNAPSHOT_EVERY == 0:
                torch.save(model.state_dict(), checkpoint_path(*checkpoint, epoch=epoch + 1))
    return model


def checkpoint_path(model_name, seed, epoch=None):
    suffix = f'_epoch{epoch}' if epoch else ''
    return RESULTS / 'ckpt' / f'{model_name}_seed{seed}{suffix}.pt'


def rolling_path(model_name, seed):
    return RESULTS / 'ckpt' / f'{model_name}_seed{seed}_rolling.pt'


def train(args):
    cfg = OmegaConf.load(ROOT / CONFIG[args.model])
    device = torch.device(f'cuda:{args.gpu}')
    set_seed(args.seed)
    sessions = group_by_session(load_trials()['train'])
    if args.max_sessions:
        sessions = dict(list(sessions.items())[:args.max_sessions])
    stores = [make_store(trials, args.model, cfg, device) for trials in sessions.values()]
    print(f'{args.model} seed {args.seed}: {len(stores)} sessions, {sum(len(s) for s in stores)} windows', flush=True)

    model = build_model(cfg, device, calib_probe_shape(cfg) if args.model == 'spint' else None)
    path = checkpoint_path(args.model, args.seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    fit(model, args.model, stores, cfg, args.epochs or cfg.epochs, device, log_prefix=f'{args.model}/{args.seed}', checkpoint=(args.model, args.seed))
    torch.save(model.state_dict(), path)
    print(f'saved {path}', flush=True)


def id_embedding(model, calib):
    """The SPINT IDEncoder on BxMxTxN calibration trials, returning BxNxW."""
    return model.fc_id_out(model.fc_id_in(calib.permute(0, 1, 3, 2)).mean(dim=1))


@torch.no_grad()
def predict(model, model_name, store, cfg, id_mode=None, calib_trials=None, batch_size=512):
    """Predict every window of `store` as n_trials x 100 x 2, reading only the last output step."""
    model.eval()
    n_trials = len(store.trials)
    preds = np.zeros((n_trials, 100, 2), dtype=np.float32)
    hook, embedding = None, {}
    if model_name == 'spint':
        n_neurons = store.calib.shape[-1]
        probe = torch.zeros(1, 1, cfg.max_trial_length, n_neurons, device=store.device)
        if id_mode == 'E0':
            shared = torch.zeros(1, n_neurons, cfg.window_size, device=store.device)
        elif id_mode == 'calib':
            shared = id_embedding(model, calib_trials.unsqueeze(0))
        elif id_mode == 'self':
            per_trial = id_embedding(model, store.calib.unsqueeze(1)) # the tested trial itself, M=1
        hook = model.fc_id_out.register_forward_hook(lambda module, inputs, output: embedding['E'])

    for trial_id in range(n_trials):
        indices = torch.from_numpy(np.where(store.trial_ids == trial_id)[0]).to(store.device)
        for chunk in indices.split(batch_size):
            if model_name == 'spint':
                embedding['E'] = per_trial[trial_id:trial_id + 1] if id_mode == 'self' else shared
                out = model(store.windows(chunk), calib_trialized_neural_features=probe)
            else:
                out = model(store.windows(chunk))
            preds[trial_id, store.positions[chunk.cpu().numpy()]] = out[:, -1, :].cpu().numpy()
    if hook is not None:
        hook.remove()
    return preds


class PrecomputedPredictions:
    """Presents saved predictions through the model interface compute_decoding_r2 expects."""

    def __init__(self, preds):
        self.preds = preds

    def eval(self):
        return self

    def __call__(self, mod_dict, masking_scheme):
        targets = mod_dict['velocity']['targets']
        return SimpleNamespace(mod_targets={'velocity': targets}, mod_preds={'velocity': self.preds.to(targets.device)})


def decoding_r2(preds, trials, device):
    """R2 from the UT+NEDS compute_decoding_r2, plus the same concat R2 without its trial filter."""
    if UT_ROOT not in sys.path:
        sys.path.insert(0, UT_ROOT)
    from metrics.stage2_compute_decoding_metrics import compute_decoding_r2

    velocity = torch.from_numpy(np.stack([t['velocity'] for t in trials]))
    mask = torch.from_numpy(np.stack([t['mask'] for t in trials])).long()
    batch = {
        'spike': torch.zeros_like(velocity), 'velocity': velocity, 'time_attn_mask': mask,
        'spike_timestamps': torch.arange(velocity.shape[1]).expand(velocity.shape[0], -1),
        'session_name': [t['session'] for t in trials],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        result = compute_decoding_r2(PrecomputedPredictions(torch.from_numpy(preds)), [batch], device)

    keep = mask.numpy().astype(bool)
    mu, sigma = np.array(result['zscore_mu']), np.array(result['zscore_sigma'])
    gt = (velocity.numpy()[keep] - mu) / sigma
    pred = (preds[keep] - mu) / sigma
    result['concat_r2_unfiltered'] = float(1.0 - ((gt - pred) ** 2).sum() / ((gt - gt.mean()) ** 2).sum())
    return result


def row(model_name, setting, variant, domain, session, seed, r2, unfiltered, n_trials, n_filtered):
    return {'model': model_name, 'setting': setting, 'variant': variant, 'ratio': '', 'domain': domain,
            'monkey': session[0].upper(), 'session': session, 'seed': seed, 'R2': r2,
            'R2_unfiltered': unfiltered, 'n_trials': n_trials, 'n_filtered': n_filtered}


def score(rows, preds_by_session, sessions, model_name, setting, variant, domain, seed, device):
    """Per-session rows, plus subject_task rows matching the Table 2 aggregation."""
    all_trials, all_preds = [], []
    for session, preds in preds_by_session.items():
        trials = sessions[session]
        result = decoding_r2(preds, trials, device)
        rows.append(row(model_name, setting, variant, domain, session, seed, result['concat_r2'],
                        result['concat_r2_unfiltered'], result['num_trials'], result['num_filtered_trials']))
        all_trials.extend(trials)
        all_preds.append(preds)
    result = decoding_r2(np.concatenate(all_preds), all_trials, device)
    for key, r2 in result['per_subject_task_concat_r2'].items():
        rows.append(row(model_name, setting, variant, domain, f'{key}_ALL', seed, r2, '', '', ''))


def evaluate(args):
    cfg = OmegaConf.load(ROOT / CONFIG[args.model])
    device = torch.device(f'cuda:{args.gpu}')
    cache = load_trials()
    domains = {'session': group_by_session(cache['val']), 'subject': group_by_session(cache['test'])}
    if args.max_sessions:
        domains = {k: dict(list(v.items())[:args.max_sessions]) for k, v in domains.items()}

    def load_model():
        model = build_model(cfg, device, calib_probe_shape(cfg) if args.model == 'spint' else None)
        model.load_state_dict(torch.load(checkpoint_path(args.model, args.seed, args.epoch), map_location=device))
        return model

    rows = []
    trained = load_model()
    for domain, sessions in domains.items():
        # zero-shot
        for variant, id_mode in ([] if args.few_only else
                                 [('E0', 'E0'), ('self-calib', 'self')] if args.model == 'spint' else [('', None)]):
            preds = {name: predict(trained, args.model, make_store(trials, args.model, cfg, device), cfg, id_mode=id_mode)
                     for name, trials in sessions.items()}
            score(rows, preds, sessions, args.model, 'zero', variant, domain, args.seed, device)

        # few-shot: the first K trials of a session adapt the decoder; the trials after the
        # first FEW_SHOT_TRIALS are evaluated, so every K shares one evaluation set
        for k in args.k:
            eval_sessions, preds = {}, {}
            for name, trials in sessions.items():
                few, rest = few_shot_split(trials, k=k)
                if not rest:
                    print(f'few-shot skips {name}: only {len(trials)} trials', flush=True)
                    continue
                eval_sessions[name] = rest
                store = make_store(rest, args.model, cfg, device)
                if args.model == 'spint' and k == 0:
                    # self-calibration on the same holdout: the K->0 reference point
                    preds[name] = predict(trained, args.model, store, cfg, id_mode='self')
                elif args.model == 'spint':
                    few_store = make_store(few, args.model, cfg, device)
                    preds[name] = predict(trained, args.model, store, cfg, id_mode='calib', calib_trials=few_store.calib)
                elif k == 0:
                    preds[name] = predict(trained, args.model, store, cfg) # no adaptation
                else:
                    set_seed(args.seed)
                    adapted = load_model()
                    fit(adapted, args.model, [make_store(few, args.model, cfg, device)], cfg, args.finetune_epochs or cfg.epochs, device)
                    preds[name] = predict(adapted, args.model, store, cfg)
            if preds:
                variant = f'K={k}' if k else ('K=0 (self)' if args.model == 'spint' else 'K=0 (none)')
                print(f'{args.model}/{args.seed} {domain} {variant}: scored {len(eval_sessions)} sessions', flush=True)
                score(rows, preds, eval_sessions, args.model, 'few', variant, domain, args.seed, device)

    # snapshots of unfinished runs stay out of raw/, which summarize reads
    suffix = f'_epoch{args.epoch}' if args.epoch else (f'_{args.tag}' if args.tag else '')
    out = RESULTS / ('interim' if args.epoch else 'raw') / f'{args.model}_seed{args.seed}{suffix}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f'wrote {out} ({len(rows)} rows)', flush=True)


def mean_std(values):
    return f'{np.mean(values):.4f} ± {np.std(values):.4f}' if len(values) else '-'


def summarize(args):
    import pandas as pd

    frame = pd.concat([pd.read_csv(path, keep_default_na=False) for path in sorted(glob.glob(str(RESULTS / 'raw' / '*.csv')))])
    frame.to_csv(RESULTS / 'summary.csv', index=False)
    frame['R2'] = frame['R2'].astype(float)

    # zero-shot averages subject-task rows, as Table 2 does; few-shot averages sessions, as Table 3 does
    use_all = frame['session'].str.endswith('_ALL')
    selected = frame[(frame['setting'] == 'zero') & use_all | (frame['setting'] == 'few') & ~use_all]
    order = {'zero': 0, 'few': 1}

    def condition_key(condition):
        model_name, setting, variant = condition[0], condition[1], condition[2]
        k = int(str(variant)[2:].split()[0]) if str(variant).startswith('K=') else -1
        return (model_name, order[setting], k, str(variant))

    conditions = sorted(selected[['model', 'setting', 'variant']].drop_duplicates().values.tolist(), key=condition_key)
    monkeys = ['C', 'J', 'M', 'T']

    def cell(rows):
        return mean_std(rows.groupby('seed')['R2'].mean().values) if len(rows) else '-'

    lines = ['# SPINT vs UT+SPINT', '',
             f'R² 为 mean ± std（{frame["seed"].nunique()} 个 seed，std 为 np.std，ddof=0）。zero-shot 对 subject×task 的 R² 取平均（同 Table 2），'
             'few-shot 对 session 的 R² 取平均（同 Table 3）。few-shot 用每个 session 的前 K 个 trial 适配，一律在第 50 个之后的 '
             'trial 上评估，所以不同 K 的评估集相同。', '',
             '| model | setting | variant | cross-session | cross-subject |', '|---|---|---|---|---|']
    for model_name, setting, variant in conditions:
        rows = selected[(selected['model'] == model_name) & (selected['setting'] == setting) & (selected['variant'] == variant)]
        lines.append(f"| {model_name} | {setting} | {variant or '-'} | {cell(rows[rows['domain'] == 'session'])} | {cell(rows[rows['domain'] == 'subject'])} |")
    lines += ['', '## 按猴子', '', '| model | setting | variant | ' + ' | '.join(monkeys) + ' |', '|---|---|---|' + '---|' * len(monkeys)]
    for model_name, setting, variant in conditions:
        rows = selected[(selected['model'] == model_name) & (selected['setting'] == setting) & (selected['variant'] == variant)]
        lines.append(f"| {model_name} | {setting} | {variant or '-'} | " + ' | '.join(cell(rows[rows['monkey'] == m]) for m in monkeys) + ' |')

    # R2 drops trials with R²<-1; show how many, since a high share leaves R2 meaningless
    sessions = frame[~use_all].astype({'R2_unfiltered': float, 'n_trials': float, 'n_filtered': float})
    lines += ['', '## 过滤情况', '',
              '`R2` 会丢弃单 trial R²<-1 的 trial，丢弃比例高时没有参考价值，应看 `R2_unfiltered`（不丢 trial，按 session 平均）。', '',
              '| model | setting | variant | domain | 丢弃 trial | R2_unfiltered |', '|---|---|---|---|---|---|']
    groups = sorted(sessions.groupby(['model', 'setting', 'variant', 'domain'], sort=False),
                    key=lambda item: condition_key(item[0]) + (item[0][3],))
    for (model_name, setting, variant, domain), rows in groups:
        kept = mean_std(rows.groupby('seed')['R2_unfiltered'].mean().values)
        lines.append(f"| {model_name} | {setting} | {variant or '-'} | {domain} | {rows['n_filtered'].sum():.0f}/{rows['n_trials'].sum():.0f} | {kept} |")
    (RESULTS / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'train', 'eval', 'summarize'])
    parser.add_argument('--model', choices=list(CONFIG), default='spint')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--epoch', type=int, default=None, help='eval: use this snapshot instead of the final model')
    parser.add_argument('--finetune_epochs', type=int, default=None)
    parser.add_argument('--max_sessions', type=int, default=None)
    parser.add_argument('--k', type=int, nargs='+', default=[FEW_SHOT_TRIALS],
                        help='eval: few-shot adaptation trial counts; the evaluation set stays trials[50:]')
    parser.add_argument('--few_only', action='store_true', help='eval: skip zero-shot')
    parser.add_argument('--tag', default='', help='eval: suffix for the output csv')
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.command == 'prepare':
        build_cache(CACHE_PATH)
    elif args.command == 'train':
        train(args)
    elif args.command == 'eval':
        evaluate(args)
    else:
        summarize(args)


if __name__ == '__main__':
    main()
