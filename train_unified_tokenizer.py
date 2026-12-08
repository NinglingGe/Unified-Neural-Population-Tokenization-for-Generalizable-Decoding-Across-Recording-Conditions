# import debugpy
# debugpy.listen(5678)
# print("Waiting for debugger attach")
# debugpy.wait_for_client()
# print("Debugger attached")

import argparse
import math
import matplotlib.pyplot as plt
import numpy as np
import os
import json
import logging
from pathlib import Path
from collections import OrderedDict
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from utils.scheduler import get_scheduler
from utils.plot_and_save import plot_losses, save_loss_data

from models import NeuralVAE, BehaviorVAE
from utils.dataset import create_data_splits, MultiSessionDataLoader
from utils.ema_model import EMAModel
from transforms.augmentation import create_augmentation_pipeline
from utils.losses import NeuralLoss
from utils.metrics import compute_pearson_correlation, compute_reconstruction_metrics, MetricsTracker
from utils.scaler import BehaviorScaler

# suppress accelerate logging
logging.getLogger("accelerate").setLevel(logging.WARNING)
# initialize custom logger
logger = logging.getLogger(__name__)

metrics_list = [
    'total_loss', 'recon_loss_n', 'kl_loss_n', 'recon_loss_b', 'kl_loss_b',
    'loss_n2b', 'loss_b2n', 'loss_decoding', 'smoothness_loss_n', 'autocorr_loss_n',
    'pearson_corr', 'mse_n', 'mae_n', 'rmse_n', 'r2_n', 'mse_b', 'mae_b', 'rmse_b', 'r2_b',
]

def has_behavior_labels(dataloader):
    """Check if dataset contains valid behavior labels"""
    try:
        session_name, sample_batch = next(iter(dataloader))
        behavior = sample_batch.get('behavior', None)
        
        if behavior is None:
            return False
        
        # Check if behavior is not all zeros
        if torch.all(behavior == 0):
            return False
        return True
    except:
        return False

def compute_val_loss(neural_ae, behavior_ae, n2b_mapper, b2n_mapper, 
                     dataloader, criterion_poisson, cfg, scaler,
                     behavior_decoder=None, device='cuda'):
    """
    Compute validation metrics including Reconstruction, KL, and Mapping alignment.
    """
    neural_ae.eval()
    behavior_ae.eval()
    n2b_mapper.eval()
    b2n_mapper.eval()
    if behavior_decoder is not None:
        behavior_decoder.eval()

    # Accumulators
    accum = {k: [] for k in metrics_list}
    
    with torch.no_grad():
        for _, batch in dataloader:
            # Data Prep
            signal = batch["neural"].to(device) / cfg.spike_scale
            behavior = batch.get("behavior", None)

            if behavior is not None:
                behavior = behavior.to(device)
                if cfg.behavior_z_score:
                    behavior = scaler.z_score(behavior)
                else:
                    behavior = scaler.scale(behavior)
                    if cfg.behavior_mult is not None:
                        behavior = behavior * cfg.behavior_mult
            else:
                logger.warning("[Validation/Test] No behavior data found in batch")
                continue # Skip if no behavior data for validation/test
            
            # --- 1. Forward VAEs ---
            recon_n, mean_n, log_var_n, z_n = neural_ae(signal)
            recon_b, mean_b, log_var_b, z_b = behavior_ae(behavior)
            
            # --- 2. VAE Losses ---
            # Neural
            recon_loss_n = criterion_poisson(recon_n, signal).mean()
            kl_loss_n = NeuralLoss.kl_loss(mean_n, log_var_n) if cfg.kl_weight > 0 else 0.0
            
            # Behavior
            recon_loss_b = F.mse_loss(recon_b, behavior).mean()
            kl_loss_b = NeuralLoss.kl_loss(mean_b, log_var_b) if cfg.kl_weight > 0 else 0.0

            # --- 3. Mapping Losses ---
            # Flatten latents: [B, T, C] -> [B*T, C]
            z_n_flat = rearrange(z_n, 'b t c -> (b t) c')
            z_b_flat = rearrange(z_b, 'b t c -> (b t) c')
            
            # N -> B
            z_b_pred = n2b_mapper(z_n_flat)
            loss_n2b = F.mse_loss(z_b_pred, z_b_flat)
            
            # B -> N
            z_n_pred = b2n_mapper(z_b_flat)
            loss_b2n = F.mse_loss(z_n_pred, z_n_flat)

            # --- 4. Optional Behavior Decoding ---
            beh_dec_loss = 0.0
            if behavior_decoder is not None:
                # Assuming simple decoding from z_n
                beh_pred_from_n = behavior_decoder(z_n) 
                if beh_pred_from_n.shape != behavior.shape:
                     beh_pred_from_n = rearrange(beh_pred_from_n, 'b t c -> b c t')
                beh_dec_loss = F.mse_loss(beh_pred_from_n, behavior).item()

            # --- 5. Metrics Calculation ---
            # Neural Quality
            pearson_n = compute_pearson_correlation(recon_n, signal)
            metrics_n = compute_reconstruction_metrics(recon_n, signal) # returns dict with r2, mse etc.

            # Behavior Quality
            metrics_b = compute_reconstruction_metrics(recon_b, behavior)

            # --- 5b. Latent Smoothness ---
            smoothness_loss_n = NeuralLoss.latent_smoothness(mean_n, cfg)
            autocorr_loss_n   = NeuralLoss.latent_autocorr_loss(mean_n)

            # --- 6. Aggregate Total Loss (for reference) ---
            # Note: We don't need weights here strictly for metrics, but helpful for comparison
            total_loss = (recon_loss_n + cfg.kl_weight * kl_loss_n +
                          recon_loss_b + cfg.kl_weight * kl_loss_b +
                          cfg.n2b_loss_weight * loss_n2b +
                          cfg.b2n_loss_weight * loss_b2n +
                          cfg.behavior_loss_weight * beh_dec_loss +
                          cfg.latent_smoothness_weight * smoothness_loss_n +
                          cfg.latent_autocorr_weight * autocorr_loss_n)

            # --- Record ---
            # Basic Losses
            accum['total_loss'].append(total_loss.item())
            accum['recon_loss_n'].append(recon_loss_n.item())
            accum['kl_loss_n'].append(kl_loss_n.item() if isinstance(kl_loss_n, torch.Tensor) else kl_loss_n)
            accum['recon_loss_b'].append(recon_loss_b.item())
            accum['kl_loss_b'].append(kl_loss_b.item() if isinstance(kl_loss_b, torch.Tensor) else kl_loss_b)
            
            # Mapping
            accum['loss_n2b'].append(loss_n2b.item())
            accum['loss_b2n'].append(loss_b2n.item())
            if behavior_decoder: accum['loss_decoding'].append(beh_dec_loss)
            accum['smoothness_loss_n'].append(smoothness_loss_n.item())
            accum['autocorr_loss_n'].append(autocorr_loss_n.item())

            # Performance Metrics
            accum['pearson_corr'].append(pearson_n)
            accum['mse_n'].append(metrics_n['mse'])
            accum['mae_n'].append(metrics_n['mae'])
            accum['rmse_n'].append(metrics_n['rmse'])
            accum['r2_n'].append(metrics_n['r2'])

            accum['mse_b'].append(metrics_b['mse'])
            accum['mae_b'].append(metrics_b['mae'])
            accum['rmse_b'].append(metrics_b['rmse'])
            accum['r2_b'].append(metrics_b['r2'])

    # Average everything
    results = {k: np.mean(v) for k, v in accum.items()}
    return results

def _compute_smoothness_snapshot(z):
    """
    z: [T, D] numpy array.
    Returns (masd_overall, lag1_autocorr_overall).
      masd  — mean absolute successive difference (lower = smoother)
      r1    — mean lag-1 autocorrelation across dims (higher = smoother)
    """
    diff = np.abs(np.diff(z, axis=0))   # [T-1, D]
    masd = float(diff.mean())
    autocorr = []
    for d in range(z.shape[1]):
        s = z[:, d]
        if s.std() < 1e-8:
            autocorr.append(1.0)
        else:
            autocorr.append(float(np.corrcoef(s[:-1], s[1:])[0, 1]))
    return masd, float(np.mean(autocorr))


def plot_training_snapshot(neural_ae, batch, cfg, device, save_path, n_examples=4):
    """
    Save side-by-side training diagnostic plots:
      Col 0: raw spikes  [N, T]  — grey cmap
      Col 1: recon rates [N, T]  — grey cmap
      Col 2: neural latents (mean_n) [D, T] heatmap with MASD / lag-1 r annotations

    Args:
        neural_ae : unwrapped NeuralVAE model
        batch     : dict with key 'neural' (raw spike tensor [B, N, T])
        cfg       : training config (needs spike_scale)
        device    : torch device
        save_path : full path to output PNG
        n_examples: number of batch samples to display (rows)
    """
    neural_ae.eval()
    with torch.no_grad():
        signal = batch['neural'][:n_examples].to(device) / cfg.spike_scale  # [B, N, T]
        recon_n, mean_n, _, _ = neural_ae(signal)

    signal_np = (signal * cfg.spike_scale).cpu().numpy()  # original spike counts [B, N, T]
    recon_np  = recon_n.cpu().numpy()                      # [B, N, T]
    mean_np   = mean_n.cpu().numpy()                       # [B, T, D]

    n_show = min(n_examples, signal_np.shape[0])
    fig, axes = plt.subplots(n_show, 3, figsize=(15, 3 * n_show))
    if n_show == 1:
        axes = axes[np.newaxis, :]

    for i in range(n_show):
        # --- Col 0: Raw spikes ---
        axes[i, 0].imshow(signal_np[i], aspect='auto', cmap='Greys', origin='upper')
        axes[i, 0].set_ylabel(f'Sample {i}\nNeuron', fontsize=7)
        if i == 0:
            axes[i, 0].set_title('Raw Spikes', fontsize=9, fontweight='bold')

        # --- Col 1: Reconstructed rates ---
        axes[i, 1].imshow(recon_np[i], aspect='auto', cmap='Greys', origin='upper')
        if i == 0:
            axes[i, 1].set_title('Reconstructed Rates', fontsize=9, fontweight='bold')

        # --- Col 2: Neural latents (mean_n) as overlaid line plots ---
        z = mean_np[i]           # [T, D]
        masd, r1 = _compute_smoothness_snapshot(z)
        cmap = plt.get_cmap('tab20', z.shape[1])
        time_ax = np.arange(z.shape[0])
        for d in range(z.shape[1]):
            axes[i, 2].plot(time_ax, z[:, d], linewidth=0.8, color=cmap(d), alpha=0.85)
        axes[i, 2].set_ylabel('Latent value', fontsize=7)
        if i == 0:
            axes[i, 2].set_title(
                f'Neural Latents (mean, {z.shape[1]} dims)\n'
                f'MASD={masd:.4f} (↓better)  lag-1 r={r1:.3f} (↑better)',
                fontsize=9, fontweight='bold'
            )
        else:
            axes[i, 2].set_title(f'MASD={masd:.4f}  lag-1 r={r1:.3f}', fontsize=7)
        axes[i, 2].grid(True, alpha=0.2)

        if i == n_show - 1:
            for col in range(3):
                axes[i, col].set_xlabel('Time bin', fontsize=7)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close(fig)
    neural_ae.train()


def create_neural_model_config(cfg):
    '''Create model configurations for the VAE model.'''

    if cfg.model.get("neural_vae", None) is None:
        cfg_model = cfg.model
    else:
        cfg_model = cfg.model.neural_vae

    proj_config = {
        'unified_n': cfg_model.unified_n,
        'base_channel': cfg_model.proj_channel,
        'kernel_size': 3,
        'num_blocks': cfg_model.num_blocks_proj,
        'dropout': cfg_model.dropout,
        'use_attention': cfg_model.use_attention_proj
    }
    
    encoder_config = {
        'ch': cfg_model.encoder_ch,
        'ch_mult': tuple(cfg_model.ch_mult),
        'num_res_blocks': tuple(cfg_model.num_res_blocks),
        'attn_resolutions': cfg_model.attn_resolutions,
        'dropout': cfg_model.dropout,
        'resamp_with_conv': True,
        'in_channels': cfg_model.proj_channel,
        'resolution': cfg_model.unified_n,
        'z_channels': cfg_model.latent_dim,
        'double_z': False
    }
    
    decoder_config = encoder_config.copy()
    
    reconstructor_config = {
        'base_channel': cfg_model.proj_channel,
        'out_channels': 1,
        'num_blocks': cfg_model.num_blocks_recon,
        'dropout': cfg_model.dropout,
        'use_attention': cfg_model.use_attention_recon
    }

    return {
        'proj_config': proj_config,
        'encoder_config': encoder_config,
        'decoder_config': decoder_config,
        'reconstructor_config': reconstructor_config,
        'gru_smooth': cfg_model.get('gru_smooth', False),
        'n_layers_gru': cfg_model.get('n_layers_gru', 1),
        'bidirectional': cfg_model.get('bidirectional', True),
    }

def create_behavior_model_config(cfg):
    '''Create model configurations for the behavior VAE model.'''
    # deprecated, before modified
    
    if cfg.model.get("behavior_vae", None) is None:
        cfg_model = cfg.model
    else:
        cfg_model = cfg.model.behavior_vae

    proj_config = {
        'unified_n': cfg_model.unified_n,
        'base_channel': cfg_model.proj_channel,
        'kernel_size': 3,
        'num_blocks': cfg_model.num_blocks_proj,
        'dropout': cfg_model.dropout,
        'use_attention': cfg_model.use_attention_proj
    }
    
    encoder_config = {
        'ch': cfg_model.encoder_ch,
        'ch_mult': tuple(cfg_model.ch_mult),
        'num_res_blocks': tuple(cfg_model.num_res_blocks),
        'attn_resolutions': cfg_model.attn_resolutions,
        'dropout': cfg_model.dropout,
        'resamp_with_conv': True,
        'in_channels': cfg_model.proj_channel,
        'resolution': cfg_model.unified_n,
        'z_channels': cfg_model.latent_dim,
        'double_z': False
    }
    
    decoder_config = encoder_config.copy()
    
    reconstructor_config = {
        'base_channel': cfg_model.proj_channel,
        'out_channels': 1,
        'num_blocks': cfg_model.num_blocks_recon,
        'dropout': cfg_model.dropout,
        'use_attention': cfg_model.use_attention_recon
    }

    return {
        'proj_config': proj_config,
        'encoder_config': encoder_config,
        'decoder_config': decoder_config,
        'reconstructor_config': reconstructor_config,
    }

def create_mapper(input_dim, output_dim, hidden_dims, dropout=0.0):
    layers = []
    in_dim = input_dim
    
    # 如果没有 hidden_dims，则是一个简单的线性层
    if not hidden_dims:
        return nn.Sequential(nn.Linear(in_dim, output_dim))

    for h_dim in hidden_dims:
        layers.append(nn.Linear(in_dim, h_dim))
        layers.append(nn.GELU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        in_dim = h_dim
    
    layers.append(nn.Linear(in_dim, output_dim))
    return nn.Sequential(*layers)

class BehaviorDecoder(nn.Module):
    """
    Behavior decoder mapping from neural latents to behavior.
    Supports 'linear' (MLP) and 'gru' (GRU + linear) types.
    Input:  [B, T, in_dim]
    Output: [B, T, out_dim]
    """
    def __init__(self, in_dim, out_dim, decoder_type='linear',
                 gru_n_layers=1, linear_n_layers=1):
        super().__init__()
        self.decoder_type = decoder_type

        if decoder_type == 'gru':
            self.gru = nn.GRU(
                in_dim, in_dim,
                num_layers=gru_n_layers, batch_first=True,
            )
            layers = []
            for _ in range(linear_n_layers - 1):
                layers.extend([nn.Linear(in_dim, in_dim), nn.ReLU()])
            layers.append(nn.Linear(in_dim, out_dim))
            self.proj = nn.Sequential(*layers)
        elif decoder_type == 'linear':
            layers = []
            for _ in range(linear_n_layers - 1):
                layers.extend([nn.Linear(in_dim, in_dim), nn.ReLU()])
            layers.append(nn.Linear(in_dim, out_dim))
            self.proj = nn.Sequential(*layers)
        else:
            raise ValueError(f"Unknown behavior decoder type: {decoder_type}, expected 'linear' or 'gru'")

    def forward(self, x):
        # x: [B, T, in_dim]
        if self.decoder_type == 'gru':
            out, _ = self.gru(x)
            return self.proj(out)  # [B, T, out_dim]
        else:
            return self.proj(x)    # [B, T, out_dim]

def train_step(neural_model, behavior_model, 
               n2b_mapper, b2n_mapper,
               neural_data, behavior_data, 
               optimizer, lr_scheduler, accelerator, cfg,
               device='cuda',
               ema_neural=None, ema_behavior=None,
               behavior_decoder=None):
    """
    Jointly train Neural VAE, Behavior VAE, and Latent Mappers.
    """
    # 确保模型处于训练模式
    neural_model.train()
    behavior_model.train()
    n2b_mapper.train()
    b2n_mapper.train()
    if behavior_decoder is not None:
        behavior_decoder.train()

    # 使用 accelerator 处理梯度累积 (通常绑定在一个主模型上即可，这里用 neural_model 为例)
    with accelerator.accumulate(neural_model):
        
        # --- 1. Forward Pass: Neural VAE ---
        # recon_n: [B, N, T], z_n: [B, T, latent_dim]
        recon_n, mean_n, log_var_n, z_n = neural_model(neural_data)
        
        # --- 2. Forward Pass: Behavior VAE ---
        # recon_b: [B, Beh, T], z_b: [B, T, latent_dim]
        recon_b, mean_b, log_var_b, z_b = behavior_model(behavior_data)

        # --- 3. Compute Basic VAE Losses ---
        # Neural Loss (Poisson)
        recon_loss_n = nn.PoissonNLLLoss(log_input=False, full=True)(recon_n, neural_data)
        kl_loss_n = torch.tensor(0.0, device=device)
        if cfg.kl_weight > 0:
            kl_loss_n = NeuralLoss.kl_loss(mean_n, log_var_n)
            
        # Behavior Loss (MSE)
        recon_loss_b = nn.MSELoss()(recon_b, behavior_data)
        kl_loss_b = torch.tensor(0.0, device=device)
        if cfg.kl_weight > 0:
            kl_loss_b = NeuralLoss.kl_loss(mean_b, log_var_b)

        # --- 4. Compute Latent Mapping Losses ---
        # 需要 rearrange 以匹配 mapper 的输入 (通常 MLP 作用于 channel 维度)
        # 假设 z 的形状是 [Batch, Time, latent_dim]
        z_n_flat = rearrange(z_n, 'b t c -> (b t) c')
        z_b_flat = rearrange(z_b, 'b t c -> (b t) c')

        # Constraint 1: Neural Latent -> Behavior Latent
        z_b_pred = n2b_mapper(z_n_flat)
        loss_n2b = F.mse_loss(z_b_pred, z_b_flat)

        # Constraint 2: Behavior Latent -> Neural Latent
        z_n_pred = b2n_mapper(z_b_flat)
        loss_b2n = F.mse_loss(z_n_pred, z_n_flat)

        # --- 5. Optional: Explicit Behavior Decoding from Neural Latent ---
        # (保留原本代码中的功能：直接从 z_n 解码到 behavior 原始数据)
        loss_decoding = torch.tensor(0.0, device=device)
        apply_decoding = False
        if behavior_decoder is not None and cfg.behavior_loss_weight > 0:
            if torch.rand(1).item() < cfg.behavior_loss_prob:
                apply_decoding = True
                beh_pred = behavior_decoder(z_n) # 假设 decoder 处理 [B, T, latent_dim]
                beh_pred = rearrange(beh_pred, 'b t c -> b c t')
                # 注意维度匹配，视具体 decoder 实现而定
                loss_decoding = F.mse_loss(beh_pred, behavior_data)  # [B, C, T]

        # --- 5b. Latent Smoothness Regularization ---
        smoothness_loss_n  = NeuralLoss.latent_smoothness(mean_n, cfg)
        autocorr_loss_n    = NeuralLoss.latent_autocorr_loss(mean_n)

        # --- 6. Total Loss Aggregation ---
        # 获取权重配置 (需要在 cfg 中添加 n2b_weight 和 b2n_weight)
        w_n2b = getattr(cfg, 'n2b_loss_weight', 1.0)
        w_b2n = getattr(cfg, 'b2n_loss_weight', 1.0)

        total_loss = (
            recon_loss_n + cfg.kl_weight * kl_loss_n +     # Neural VAE 部分
            recon_loss_b + cfg.kl_weight * kl_loss_b +     # Behavior VAE 部分
            w_n2b * loss_n2b +                             # Neural -> Behavior 约束
            w_b2n * loss_b2n +                             # Behavior -> Neural 约束
            (cfg.behavior_loss_weight * loss_decoding if apply_decoding else 0.0) +
            cfg.latent_smoothness_weight * smoothness_loss_n +  # TD smoothness
            cfg.latent_autocorr_weight * autocorr_loss_n        # Autocorr smoothness
        )

        # Compute metrics
        with torch.no_grad():
            pearson_corr_n = compute_pearson_correlation(recon_n, neural_data)
            recon_metrics_n = compute_reconstruction_metrics(recon_n, neural_data)
            recon_metrics_b = compute_reconstruction_metrics(recon_b, behavior_data)

        # --- 7. Backward & Optimization ---
        optimizer.zero_grad()
        accelerator.backward(total_loss)
        
        if accelerator.sync_gradients:
            # Clip gradients for all parameters
            params_list = (list(neural_model.parameters()) + 
                           list(behavior_model.parameters()) +
                           list(n2b_mapper.parameters()) + 
                           list(b2n_mapper.parameters()))
            if behavior_decoder is not None:
                params_list += list(behavior_decoder.parameters())
                
            accelerator.clip_grad_norm_(params_list, cfg.max_grad_norm)

        optimizer.step()
        lr_scheduler.step()

        # Update EMA
        if cfg.use_ema:
            if ema_neural is not None: ema_neural.update(accelerator.unwrap_model(neural_model))
            if ema_behavior is not None: ema_behavior.update(accelerator.unwrap_model(behavior_model))

    # --- 8. Return Logs ---
    if accelerator.sync_gradients:
        logs = {
            "total_loss": total_loss.detach().item(),
            "recon_loss_n": recon_loss_n.detach().item(),
            "recon_loss_b": recon_loss_b.detach().item(),
            "kl_loss_n": kl_loss_n.detach().item(),
            "kl_loss_b": kl_loss_b.detach().item(),
            "loss_n2b": loss_n2b.detach().item(),
            "loss_b2n": loss_b2n.detach().item(),
            "loss_decoding": loss_decoding.detach().item(),
            "smoothness_loss_n": smoothness_loss_n.detach().item(),
            "autocorr_loss_n": autocorr_loss_n.detach().item(),
            # metrics
            "pearson_corr": pearson_corr_n,
            "r2_n": recon_metrics_n['r2'],
            "mse_n": recon_metrics_n['mse'],
            "mae_n": recon_metrics_n['mae'],
            "rmse_n": recon_metrics_n['rmse'],

            "r2_b": recon_metrics_b['r2'],
            "mse_b": recon_metrics_b['mse'],
            "mae_b": recon_metrics_b['mae'],
            "rmse_b": recon_metrics_b['rmse'],
        }
        return logs
    return None

@hydra.main(config_path="config", config_name="defaults", version_base=None)
def main(cfg: DictConfig):
    # get hydra running directory
    hydra_run_dir = HydraConfig.get().run.dir   

    # Set accelerator for distributed training
    accelerator_project_config = ProjectConfiguration(
        project_dir=hydra_run_dir
    )

    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        mixed_precision=cfg.mixed_precision,
        project_config=accelerator_project_config,
    )

    if accelerator.is_main_process:
        # Create logger and log training arguments
        logger.info(f"Experiment directory created by hydra at {hydra_run_dir}")
        logger.info(f"Hydra job name: {HydraConfig.get().job.name}")
        
        # Make checkpoint directory
        checkpoint_dir = f"{hydra_run_dir}/checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger.info(f"Checkpoint directory created at {checkpoint_dir}")

        # Make image directories for training snapshots
        for split in ('train', 'val', 'test'):
            os.makedirs(os.path.join(hydra_run_dir, 'images', split), exist_ok=True)
        logger.info(f"Image directory created at {hydra_run_dir}/images")
        
        # Log training configurations
        logger.info("Training Configurations:")
        cfg_dict = vars(cfg)
        for key, value in sorted(cfg_dict.items()):
            logger.info(f"  {key}: {value}")

    device = accelerator.device
    if cfg.seed is not None:
        set_seed(cfg.seed)

    # Create datasets and dataloaders
    train_data, val_data, test_data = create_data_splits(
        pkl_file=cfg.dataset.pkl_file,
        train_subjects=cfg.dataset.train_subjects,
        test_subjects=cfg.dataset.test_subjects,
        val_sessions_per_train_subject=cfg.dataset.val_sessions_per_train_subject,
        val_sessions_per_test_subject=0, 
        train_sessions_per_train_subject=cfg.dataset.train_sessions_per_train_subject
    )
    
    train_loader = MultiSessionDataLoader(
        data_dict=train_data,
        time_bins=cfg.dataset.time_bins,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False
    )
    
    val_loader = MultiSessionDataLoader(
        data_dict=val_data,
        time_bins=cfg.dataset.time_bins,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False
    )
    
    test_loader = MultiSessionDataLoader(
        data_dict=test_data,
        time_bins=cfg.dataset.time_bins,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False
    )

    # Extract data dimensions
    session_name, sample_batch = next(iter(train_loader))
    signal_shape = sample_batch['neural'].shape  # [B, N, T]
    behavior_shape = sample_batch['behavior'].shape  # [B, behavior_dim, T]
    
    # Determine if behavior decoding should be used
    use_behavior_decoding = (cfg.enable_behavior_decoding and 
                            cfg.behavior_loss_weight > 0.0 and 
                            has_behavior_labels(train_loader))
    
    # Create data augmentation pipeline
    augmentation = create_augmentation_pipeline(cfg)
    
    if accelerator.is_main_process:
        logger.info(f"---- Example of a data sample ----")
        logger.info(f"A sample batch contains: {sample_batch.keys()}")
        logger.info(f"  Session name: {session_name}")
        logger.info(f"  Neural data shape [B, N, T]: {signal_shape}")
        logger.info(f"  Behavior data shape [B, behavior_dim, T]: {behavior_shape}")

        logger.info(f"---- Dataset information ----")
        logger.info(f"Training dataset batches: {len(train_loader)}")
        logger.info(f"Validation dataset batches: {len(val_loader)}")
        logger.info(f"Test dataset batches: {len(test_loader)}")

        logger.info(f"---- Behavior Decoder -----")
        logger.info(f"Use behavior decoding: {use_behavior_decoding}")
        logger.info(f"Behavior z-score: {cfg.behavior_z_score}")
        if cfg.get('behavior_scale', None) is not None:
            logger.info(f"Behavior scale: {cfg.behavior_scale}")
        if not cfg.behavior_z_score and cfg.get('behavior_mult', None) is not None:
            logger.info(f"Behavior mult factor: {cfg.behavior_mult}")
            logger.info(f"Behavior scaled range: [-{cfg.behavior_mult}, {cfg.behavior_mult}]")
        logger.info(f"Behavior loss weight: {cfg.behavior_loss_weight}")
        logger.info(f"Behavior loss prob: {cfg.behavior_loss_prob}")
        
        # Log augmentation settings
        if augmentation is not None:
            logger.info("\nData Augmentation Enabled:")
            if cfg.use_basic_augmentation:
                logger.info(f"  Basic Augmentation:")
                logger.info(f"    - Dropout: {cfg.enable_aug_dropout} (prob={cfg.aug_dropout_prob})")
                logger.info(f"    - Jitter: {cfg.enable_aug_jitter} (std={cfg.aug_jitter_std})")
                logger.info(f"    - Scale: {cfg.enable_aug_scale} (range={cfg.aug_scale_min}-{cfg.aug_scale_max})")
                logger.info(f"    - Shuffle: {cfg.enable_aug_shuffle} (prob={cfg.aug_shuffle_prob})")
                logger.info(f"    - Temporal Shift: {cfg.enable_aug_temporal_shift} (max={cfg.aug_temporal_shift_max})")
            if cfg.use_mixup:
                logger.info(f"  Mixup: alpha={cfg.mixup_alpha}, prob={cfg.mixup_prob}")
            if cfg.use_cutout:
                logger.info(f"  Cutout: n_holes={cfg.cutout_n_holes}, length={cfg.cutout_length}, prob={cfg.cutout_prob}")
        else:
            logger.info("\nData Augmentation: Disabled")
        
        # Log EMA settings
        if cfg.use_ema:
            logger.info(f"\nEMA Enabled: decay={cfg.ema_decay}")
        else:
            logger.info("\nEMA: Disabled")

    # ----------------------------------------------------------------
    # NEW: Initialize Normalizer using Training Data
    # ----------------------------------------------------------------
    
    # Use CPU for stats calculation to save GPU mem
    scaler = BehaviorScaler(dataset_loader=train_loader, device='cpu') 
    
    # Move normalizer stats to correct device (accelerator will handle model, but normalizer is a buffer container)
    scaler = scaler.to(device)

    if accelerator.is_main_process:
        logger.info("Behavior Scaler initialized and moved to device.")
        if cfg.behavior_z_score:
            logger.info(f"Behavior preprocessing: z-score normalization")
            logger.info(f"Behavior Mean: {scaler.mean.flatten().cpu().numpy()}")
            logger.info(f"Behavior Std:  {scaler.std.flatten().cpu().numpy()}")
        else:
            logger.info(f"Behavior preprocessing: max-scaling")
            logger.info(f"Behavior Scaler statistics: {scaler.max}")
            if cfg.get('behavior_mult', None) is not None:
                logger.info(f"Behavior mult factor: {cfg.behavior_mult}")
                logger.info(f"Behavior scaled range: [-{cfg.behavior_mult}, {cfg.behavior_mult}]")

    # ----------------------------------------------------------------
    # Create VAE models
    # ----------------------------------------------------------------
    
    # Create VAE model configurations
    neural_config = create_neural_model_config(cfg)
    
    # Create VAE model
    neural_ae = NeuralVAE(
        proj_config=neural_config['proj_config'],
        encoder_config=neural_config['encoder_config'],
        decoder_config=neural_config['decoder_config'],
        reconstructor_config=neural_config['reconstructor_config'],
        gru_smooth=neural_config['gru_smooth'],
        n_layers_gru=neural_config['n_layers_gru'],
        bidirectional=neural_config['bidirectional'],
    )
    
    assert cfg.model.behavior_vae is not None, "Behavior VAE configuration is not found"
    behavior_ae = BehaviorVAE(
        latent_dim=cfg.model.behavior_vae.latent_dim,
        behavior_dim=behavior_shape[1],
        num_res_blocks=cfg.model.behavior_vae.num_res_blocks,
        dropout=cfg.model.behavior_vae.dropout
    )
    
    neural_ae = neural_ae.to(device)
    behavior_ae = behavior_ae.to(device)

    # -------------------------------------------------------------
    # NEW: Initialize Mappers
    # -------------------------------------------------------------
    neural_latent_dim = cfg.model.neural_vae.latent_dim
    behavior_latent_dim = cfg.model.behavior_vae.latent_dim
    n2b_mapper = create_mapper(neural_latent_dim, behavior_latent_dim, cfg.model.n2b_mapper.hidden_dims, dropout=cfg.model.n2b_mapper.dropout).to(device)
    b2n_mapper = create_mapper(behavior_latent_dim, neural_latent_dim, cfg.model.b2n_mapper.hidden_dims, dropout=cfg.model.b2n_mapper.dropout).to(device)
    
    if accelerator.is_main_process:
        logger.info(f"N2B Mapper initialized with hidden: {cfg.model.n2b_mapper.hidden_dims}")
        logger.info(f"B2N Mapper initialized with hidden: {cfg.model.b2n_mapper.hidden_dims}")
    
    # Create EMA model if enabled
    ema_neural_ae = None
    if cfg.use_ema:
        ema_neural_ae = EMAModel(neural_ae, decay=cfg.ema_decay, device=device)
        if accelerator.is_main_process:
            logger.info(f"Created EMA Neural AE with decay={cfg.ema_decay}")
    
    ema_behavior_ae = None
    if cfg.use_ema:
        ema_behavior_ae = EMAModel(behavior_ae, decay=cfg.ema_decay, device=device)
        if accelerator.is_main_process:
            logger.info(f"Created EMA Behavior AE with decay={cfg.ema_decay}")
    
    # Add behavior decoder if needed
    behavior_decoder = None
    if use_behavior_decoding:
        beh_dec_cfg = cfg.model.behavior_decoder
        behavior_decoder = BehaviorDecoder(
            in_dim=neural_latent_dim,
            out_dim=behavior_shape[1],
            decoder_type=beh_dec_cfg.get('type', 'linear'),
            gru_n_layers=beh_dec_cfg.get('gru_n_layers', 1),
            linear_n_layers=beh_dec_cfg.get('linear_n_layers', 1),
        ).to(device)
        
        if accelerator.is_main_process:
            logger.info(f"Behavior decoder layers:\n{behavior_decoder}")
    
    if accelerator.is_main_process:
        neural_ae_params = sum(p.numel() for p in neural_ae.parameters())
        logger.info(f"Neural Model Parameters: {neural_ae_params:,} ({neural_ae_params/1e6:.2f}M)")
        
        behavior_ae_params = sum(p.numel() for p in behavior_ae.parameters())
        logger.info(f"Behavior Model Parameters: {behavior_ae_params:,} ({behavior_ae_params/1e6:.2f}M)")
        
        if behavior_decoder is not None:
            behavior_decoder_params = sum(p.numel() for p in behavior_decoder.parameters())
            logger.info(f"Behavior Decoder Parameters: {behavior_decoder_params:,} ({behavior_decoder_params/1e6:.2f}M)")

    # -------------------------------------------------------------
    # MODIFIED: Unified Optimizer for Joint Training
    # -------------------------------------------------------------
    # 收集所有需要优化的参数
    params_to_optimize = [
        {'params': neural_ae.parameters()},
        {'params': behavior_ae.parameters()},
        {'params': n2b_mapper.parameters()},
        {'params': b2n_mapper.parameters()}
    ]
    if behavior_decoder is not None:
        params_to_optimize.append({'params': behavior_decoder.parameters()})
    
    # 创建统一的优化器
    joint_optimizer = torch.optim.AdamW(
        params_to_optimize,
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    
    # 创建统一的 Scheduler
    num_batches = len(train_loader)
    joint_lr_scheduler = get_scheduler(
        name="cosine",
        optimizer=joint_optimizer,
        num_warmup_steps=num_batches * cfg.num_warmup_epochs,
        num_training_steps=num_batches * cfg.epochs * 1.1,
    )

    # -------------------------------------------------------------
    # MODIFIED: Prepare with Accelerator
    # -------------------------------------------------------------
    # 准备所有组件
    (neural_ae, behavior_ae, n2b_mapper, b2n_mapper, 
     joint_optimizer, joint_lr_scheduler, 
     train_loader, val_loader, test_loader) = accelerator.prepare(
        neural_ae, behavior_ae, n2b_mapper, b2n_mapper, 
        joint_optimizer, joint_lr_scheduler, 
        train_loader, val_loader, test_loader
    )
    
    if behavior_decoder is not None:
        behavior_decoder = accelerator.prepare(behavior_decoder)

    # Loss criterion
    criterion_poisson = nn.PoissonNLLLoss(log_input=False, full=True, reduction="none")

    # Metrics tracker
    tracker = MetricsTracker(logger)

    global_step = 0
    max_train_steps = cfg.epochs * len(train_loader)
    progress_bar = tqdm(
        range(max_train_steps),
        desc="Steps",
        disable=not accelerator.is_local_main_process,
    )

    # Main training loop
    for epoch in range(cfg.epochs):
            
        for session_name, batch in train_loader:
            signal = batch['neural'].to(device, non_blocking=True)/cfg.spike_scale  # [B, N, T]
            behavior = batch.get('behavior', None)
            
            if behavior is None:
                # behavior must exist
                logger.warning("Behavior data not found in batch")
                continue
            
            # Preprocess behavior
            if cfg.behavior_z_score:
                behavior = scaler.z_score(behavior)
            else:
                behavior = scaler.scale(behavior)
                if cfg.behavior_mult is not None:
                    behavior = behavior * cfg.behavior_mult
            behavior = behavior.to(device, non_blocking=True)
            
            # Apply data augmentation
            if augmentation is not None:
                signal = augmentation(signal)
                behavior = augmentation(behavior)

            # 调用新的 Joint Train Step
            step_logs = train_step(
                neural_model=neural_ae,
                behavior_model=behavior_ae,
                n2b_mapper=n2b_mapper,
                b2n_mapper=b2n_mapper,
                neural_data=signal,
                behavior_data=behavior,
                optimizer=joint_optimizer,
                lr_scheduler=joint_lr_scheduler,
                accelerator=accelerator,
                cfg=cfg,
                device=device,
                ema_neural=ema_neural_ae,
                ema_behavior=ema_behavior_ae,
                behavior_decoder=behavior_decoder
            )
            
            if step_logs:
                tracker.record_batch('train', step_logs)

            # Save checkpoints
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                # Simple progress bar update
                pbar_dict = {
                    key: f"{value:.4f}" if isinstance(value, torch.Tensor) else value
                    for key, value in step_logs.items()
                }
                progress_bar.set_postfix(pbar_dict)

                if global_step % cfg.checkpointing_steps == 0 and global_step > 0:
                    if accelerator.is_main_process:
                        accelerator.save_state(f"{hydra_run_dir}/checkpoints/epoch_{epoch}")
                        logger.info(f"Saved checkpoint to {hydra_run_dir}/checkpoints/epoch_{epoch}")
            
            if global_step >= max_train_steps:
                break

        # End of Epoch: Aggregate and Log Train Metrics
        train_results = tracker.aggregate_and_record('train', epoch)
        if accelerator.is_main_process:
            tracker.log_epoch('train', epoch, train_results)
        
        # Validation
        if ((epoch + 1) % cfg.validation_epoch_nums == 0 or epoch == cfg.epochs - 1 or epoch == 0):
            
            # 1. Standard Validation
            val_metrics = compute_val_loss(
                neural_ae, behavior_ae, n2b_mapper, b2n_mapper,
                val_loader, criterion_poisson, cfg,
                scaler=scaler,
                behavior_decoder=behavior_decoder, device=device
            )

            # Pre-fetch visualization batches on ALL ranks before entering
            # is_main_process block (required to avoid NCCL desync in DDP).
            _, vis_train_batch = next(iter(train_loader))
            _, vis_val_batch   = next(iter(val_loader))

            if accelerator.is_main_process:
                tracker.record_epoch_metrics('val', epoch, val_metrics)
                tracker.log_epoch('val', epoch, val_metrics)

                # Training snapshot visualization
                raw_neural = accelerator.unwrap_model(neural_ae)
                plot_training_snapshot(
                    raw_neural, vis_train_batch, cfg, device,
                    save_path=os.path.join(hydra_run_dir, 'images', 'train', f'epoch_{epoch + 1}.png'),
                )
                plot_training_snapshot(
                    raw_neural, vis_val_batch, cfg, device,
                    save_path=os.path.join(hydra_run_dir, 'images', 'val', f'epoch_{epoch + 1}.png'),
                )
            
            # EMA validation
            if cfg.use_ema and ema_neural_ae is not None:
                ema_neural_ae.apply_shadow(accelerator.unwrap_model(neural_ae))
                ema_behavior_ae.apply_shadow(accelerator.unwrap_model(behavior_ae))
                
                ema_val_metrics = compute_val_loss(
                    neural_ae, behavior_ae, n2b_mapper, b2n_mapper,
                    val_loader, criterion_poisson, cfg,
                    scaler=scaler,
                    behavior_decoder=behavior_decoder, device=device
                )
                
                if accelerator.is_main_process:
                    tracker.record_epoch_metrics('ema_val', epoch, ema_val_metrics)
                    tracker.log_epoch('val', epoch, ema_val_metrics, header="[EMA] ")
                
                ema_neural_ae.restore(accelerator.unwrap_model(neural_ae))
                ema_behavior_ae.restore(accelerator.unwrap_model(behavior_ae))

        if global_step >= max_train_steps:
            break

    # Test evaluation
    if accelerator.is_main_process:
        logger.info("="*60 + "\nEvaluating on Test Set...\n" + "="*60)
        
        # 1. Standard Test
        test_metrics = compute_val_loss(
            neural_ae, behavior_ae, n2b_mapper, b2n_mapper,
            test_loader, criterion_poisson, cfg,
            scaler=scaler,
            behavior_decoder=behavior_decoder, device=device
        )
        
        tracker.record_epoch_metrics('test', cfg.epochs-1, test_metrics)
        tracker.log_epoch('test', cfg.epochs-1, test_metrics)

        # Test snapshot visualization
        _, vis_test_batch = next(iter(test_loader))
        plot_training_snapshot(
            accelerator.unwrap_model(neural_ae), vis_test_batch, cfg, device,
            save_path=os.path.join(hydra_run_dir, 'images', 'test', 'final.png'),
        )

        final_metrics = test_metrics
        
        # EMA model test
        if cfg.use_ema and ema_neural_ae is not None:
            ema_neural_ae.apply_shadow(accelerator.unwrap_model(neural_ae))
            ema_behavior_ae.apply_shadow(accelerator.unwrap_model(behavior_ae))
            
            ema_test_metrics = compute_val_loss(
                neural_ae, behavior_ae, n2b_mapper, b2n_mapper,
                test_loader, criterion_poisson, cfg,
                scaler=scaler,
                behavior_decoder=behavior_decoder, device=device
            )
            
            tracker.record_epoch_metrics('ema_test', cfg.epochs-1, ema_test_metrics)
            tracker.log_epoch('test', cfg.epochs-1, ema_test_metrics, header="[EMA] ")

            # Decision: Keep EMA weights if Neural Pearson is better
            # Note: You might want to consider mapping loss in this decision too, but Pearson is usually king.
            if ema_test_metrics['pearson_corr'] > test_metrics['pearson_corr']:
                logger.info(f"EMA superior ({ema_test_metrics['pearson_corr']:.4f} > {test_metrics['pearson_corr']:.4f}). Saving EMA weights.")
                final_metrics = ema_test_metrics
                # Keep shadows applied for saving!
            else:
                # Restore if EMA was not better
                ema_neural_ae.restore(accelerator.unwrap_model(neural_ae))
                ema_behavior_ae.restore(accelerator.unwrap_model(behavior_ae))

    # Save final model
    if accelerator.is_main_process:
        neural_state = accelerator.unwrap_model(neural_ae).state_dict()
        behavior_state = accelerator.unwrap_model(behavior_ae).state_dict()
        b2n_state = accelerator.unwrap_model(b2n_mapper).state_dict()
        n2b_state = accelerator.unwrap_model(n2b_mapper).state_dict()
        final_checkpoint = {
            "neural_model": neural_state,
            "behavior_model": behavior_state,
            "b2n_mapper": b2n_state,
            "n2b_mapper": n2b_state,
            "optimizer": joint_optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "cfg": cfg,
            "step": global_step,
            "final_metrics": final_metrics
        }
        if behavior_decoder:
            final_checkpoint["behavior_decoder"] = accelerator.unwrap_model(behavior_decoder).state_dict()
        if cfg.use_ema and ema_neural_ae:
            final_checkpoint["ema_neural_shadow"] = ema_neural_ae.shadow_params
            final_checkpoint["ema_behavior_shadow"] = ema_behavior_ae.shadow_params
            
        torch.save(final_checkpoint, f"{hydra_run_dir}/final_model.pt")
        logger.info(f"Final model saved to {hydra_run_dir}/final_model.pt")
        
        # Plotting & Saving Data
        # Note: plot_losses expects metrics in format: {name: [(epoch, val),...]} which matches tracker.metrics
        plot_losses(hydra_run_dir, tracker, cfg.kl_weight, metrics_list, logger)
        
        # save_loss_data expects the final test metrics dict    
        save_loss_data(hydra_run_dir, tracker, final_metrics, use_behavior_decoding, logger)

    accelerator.end_training()
  

if __name__ == "__main__":
    main()