"""CO+RT data for the SPINT vs UT+SPINT comparison.

`build_cache` runs the UT+NEDS TrialLatentDataset once, so session splits, trial filters,
behavior processing and evaluation segments all come from that project. `TrialStore` then
serves sliding windows from the cached trials; both models read the same windows.
"""
import pickle
import random
import sys
import os
import logging
from collections import defaultdict

import numpy as np
import torch
from scipy.interpolate import interp1d

UT_ROOT = os.environ.get('UT_ROOT', '<path/to/UT_plus_neds>')
UT_CONFIG = os.environ.get('UT_CONFIG', f'{UT_ROOT}/<path/to/stage2_config.yaml>')
SEGMENT_SEED = 42
FEW_SHOT_TRIALS = 50


def trial_number(trial):
    return int(trial['trial_name'].rsplit('_', 1)[1])


def build_cache(cache_path):
    """Dump every filtered trial with its fixed 100-bin segment and z-scored targets."""
    cache_path = os.path.abspath(cache_path)
    sys.path.insert(0, UT_ROOT)
    os.chdir(UT_ROOT)
    from omegaconf import OmegaConf
    from stage2.utils.datasets import create_trial_latent_dataset_split

    logger = logging.getLogger('co_rt_cache')
    cfg = OmegaConf.load(UT_CONFIG)
    splits = dict(zip(['train', 'val', 'test'], create_trial_latent_dataset_split(cfg, logger, cfg.dataset.use_behavior_raw)))

    np.random.seed(SEGMENT_SEED)
    stats = splits['train'].zscore_stats
    cache = {'zscore_stats': stats}
    for name, dataset in splits.items():
        latents = dataset.latents_dataset
        trials = []
        for i in range(len(dataset)):
            sample = dataset[i]
            T = latents['trial_lengths'][i]
            n_neurons = latents['n_neurons'][i]
            z = np.nan_to_num(latents['neural_latents'][i][:T], nan=cfg.dataset.latent_pad_value)
            trials.append({
                'session': sample['session_name'],
                'trial_name': latents['trial_names'][i],
                'segment_start': int(sample['segment_start']),
                'mask': sample['time_attn_mask'].numpy().astype(bool), # 100
                'velocity': sample['velocity'].numpy(), # 100x2
                'fr': latents['gt_neural_trial'][i][:T, :n_neurons].astype(np.float32), # TxN
                'z': ((z - stats['neural_mu']) / stats['neural_sigma']).astype(np.float32), # Tx16
            })
        cache[name] = trials
    with open(cache_path, 'wb') as f:
        pickle.dump(cache, f, protocol=4)
    return cache


def group_by_session(trials):
    """Session name -> its trials in recording order."""
    sessions = defaultdict(list)
    for trial in trials:
        sessions[trial['session']].append(trial)
    return {name: sorted(items, key=trial_number) for name, items in sessions.items()}


def few_shot_split(trials, k=FEW_SHOT_TRIALS, holdout=FEW_SHOT_TRIALS):
    """Adapt on the first `k` trials, evaluate on the ones after the first `holdout`.

    `holdout` stays at FEW_SHOT_TRIALS for every K, so a K sweep is scored on one fixed
    evaluation set and only the number of adaptation trials changes.
    """
    return trials[:k], trials[holdout:]


def interpolate_trial(fr, length):
    x_original = np.linspace(0, 1, fr.shape[0])
    x_target = np.linspace(0, 1, length)
    return interp1d(x_original, fr, axis=0, kind='cubic', fill_value='extrapolate')(x_target).astype(np.float32)


class TrialStore:
    """All windows of one session's trials, held as tensors on `device`."""

    def __init__(self, trials, input_key, window_size, device, calib_length=None):
        self.trials = trials
        self.window_size = window_size
        self.device = device
        pre_history = window_size - 1

        inputs, starts, targets, trial_ids, positions = [], [], [], [], []
        offset = 0
        for trial_id, trial in enumerate(trials):
            x = trial[input_key]
            inputs.append(np.pad(x, ((pre_history, 0), (0, 0)), mode='constant'))
            for k in np.where(trial['mask'])[0]:
                t = trial['segment_start'] + k
                assert t < x.shape[0], f"{trial['trial_name']}: bin {t} outside trial"
                starts.append(offset + t) # window ending at bin t, in padded coordinates
                targets.append(trial['velocity'][k])
                trial_ids.append(trial_id)
                positions.append(k)
            offset += x.shape[0] + pre_history

        self.x = torch.from_numpy(np.concatenate(inputs)).float().to(device) # LxD
        self.starts = torch.tensor(np.array(starts), device=device) # n_windows
        self.targets = torch.from_numpy(np.stack(targets)).float().to(device) # n_windows x C
        self.trial_ids = np.array(trial_ids)
        self.positions = np.array(positions)
        self.offsets = torch.arange(window_size, device=device)

        self.calib = None
        if calib_length is not None:
            calib = np.stack([interpolate_trial(trial['fr'], calib_length) for trial in trials])
            self.calib = torch.from_numpy(calib).to(device) # MxTxN

    def __len__(self):
        return self.starts.shape[0]

    def windows(self, indices):
        return self.x[self.starts[indices].unsqueeze(1) + self.offsets] # BxWxD

    def random_calibration(self, n_trials):
        """A random contiguous block of trials shared by the batch, 1xMxTxN.

        FalconDataset draws one block per sample; one per batch is 3.5x faster here because the
        IDEncoder runs once, and SpintModel broadcasts the result over the batch.
        """
        total = self.calib.shape[0]
        n_trials = min(n_trials, total)
        first = random.randint(0, total - n_trials)
        return self.calib[first:first + n_trials].unsqueeze(0)


def session_batches(stores, batch_size):
    """Shuffled (store, window indices) pairs; every batch holds one session, last partial batch dropped."""
    batches = []
    for store in stores:
        order = torch.randperm(len(store))
        batches.extend((store, chunk) for chunk in order.split(batch_size) if len(chunk) == batch_size)
    random.shuffle(batches)
    return batches
