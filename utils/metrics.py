import torch
import torch.nn.functional as F
import numpy as np

class MetricsTracker:
    """
    Unified metrics tracker for Neural, Behavior, and Joint Mapping tasks.
    """
    def __init__(self, logger):
        self.logger = logger
        self.metrics = {} # History: {'train_total_loss': [(epoch, val), ...]}
        self.buffer = {}  # Current Epoch Buffer: {'train': {'total_loss': []}}

    def _init_buffer(self, phase):
        if phase not in self.buffer:
            self.buffer[phase] = {}

    def record_batch(self, phase, metrics_dict):
        """
        Record a dictionary of metrics for the current batch.
        metrics_dict: e.g., {'total_loss': 0.5, 'n2b_loss': 0.1, ...}
        """
        self._init_buffer(phase)
        for k, v in metrics_dict.items():
            if k not in self.buffer[phase]:
                self.buffer[phase][k] = []
            
            # Detach and float if tensor
            val = v.item() if isinstance(v, torch.Tensor) else v
            self.buffer[phase][k].append(val)

    def aggregate_and_record(self, phase, epoch):
        """
        Average the buffer for the epoch and save to history.
        """
        results = {}
        if phase in self.buffer:
            for k, values in self.buffer[phase].items():
                if len(values) > 0:
                    avg_val = np.mean(values)
                    results[k] = avg_val
                    
                    # Store history
                    full_key = f"{phase}_{k}"
                    if full_key not in self.metrics:
                        self.metrics[full_key] = []
                    self.metrics[full_key].append((epoch, avg_val))
            
            # Reset buffer
            del self.buffer[phase]
        return results

    def record_epoch_metrics(self, phase, epoch, metrics_dict):
        """
        Directly record pre-calculated metrics (e.g. from validation).
        """
        for k, v in metrics_dict.items():
            full_key = f"{phase}_{k}"
            if full_key not in self.metrics:
                self.metrics[full_key] = []
            self.metrics[full_key].append((epoch, v))

    def log_epoch(self, phase, epoch, metrics_dict, header=""):
        """
        Print a unified log line.
        """
        if not metrics_dict:
            return

        # Define display order and grouping for cleaner logs
        groups = {
            'Loss': ['total_loss', 'recon_loss_n', 'recon_loss_b'],
            'Decoding': ['loss_decoding'],
            'Latent Smoothing': ['smoothness_loss_n', 'autocorr_loss_n'],
            'Map': ['loss_n2b', 'loss_b2n'],
            'Neural Metrics': ['pearson_corr', 'mse_n', 'r2_n'], # Assume we renamed r2 to r2_n for clarity
            'Behavior Metrics': ['mae_b', 'r2_b']
        }
        
        msg = f"{header}Epoch {epoch} [{phase.upper()}]"
        msg = f"{msg:<20}"  # Force msg to occupy 20 characters (adjust as needed)
        
        # 1. Print grouped metrics first
        for group_name, keys in groups.items():
            group_str = []
            for k in keys:
                if k in metrics_dict:
                    val = metrics_dict[k]
                    # Format: short key name (e.g., recon_loss_n -> n_rec)
                    # simplified for display
                    fmt_key = k.replace('loss', '').replace('recon', 'rec').replace('_', '').replace('total', 'Tot')
                    group_str.append(f"{fmt_key}:{val:.4f}")
            
            if group_str:
                msg += f" | {group_name}: " + " ".join(group_str)

        # 2. Print any remaining metrics that weren't in groups
        all_group_keys = [k for sublist in groups.values() for k in sublist]
        others = [k for k in metrics_dict.keys() if k not in all_group_keys]
        if others:
            # Filter out some internal keys if necessary
            others_str = [f"{k}:{metrics_dict[k]:.4f}" for k in others if 'grad' not in k]
            if others_str:
                msg += " | Other: " + " ".join(others_str)

        self.logger.info(msg)

def compute_pearson_correlation(pred, target):
    """
    Compute Pearson correlation coefficient between predictions and targets
    
    Args:
        pred: [B, T, N] or [B, N, T] - predicted neural activity
        target: [B, T, N] or [B, N, T] - true neural activity
    
    Returns:
        correlation: scalar, Pearson correlation averaged over batch dimension
    """
    # Ensure consistent shape [B, N, T]
    if pred.dim() == 3:
        if pred.shape[1] > pred.shape[2]:  # Likely [B, T, N]
            pred = pred.permute(0, 2, 1)
            target = target.permute(0, 2, 1)
    
    # Flatten temporal and neural dimensions: [B, T*N]
    B = pred.shape[0]
    pred_flat = pred.reshape(B, -1)
    target_flat = target.reshape(B, -1)
    
    # Compute Pearson correlation for each batch sample
    correlations = []
    for i in range(B):
        pred_i = pred_flat[i]
        target_i = target_flat[i]
        
        # Compute mean
        pred_mean = torch.mean(pred_i)
        target_mean = torch.mean(target_i)
        
        # Center the data
        pred_centered = pred_i - pred_mean
        target_centered = target_i - target_mean
        
        # Compute covariance and standard deviations
        covariance = torch.sum(pred_centered * target_centered)
        pred_std = torch.sqrt(torch.sum(pred_centered ** 2))
        target_std = torch.sqrt(torch.sum(target_centered ** 2))
        
        # Pearson correlation coefficient
        correlation = covariance / (pred_std * target_std + 1e-8)
        correlations.append(correlation)
    
    # Average over batch dimension
    avg_correlation = torch.stack(correlations).mean()
    return avg_correlation.cpu().item()

def compute_reconstruction_metrics(pred, target):
    """
    Compute reconstruction metrics between predictions and targets
    
    Args:
        pred: [B, T, N] or [B, N, T] - predicted neural activity
        target: [B, T, N] or [B, N, T] - true neural activity
    
    Returns:
        dict with metrics: mse, mae, rmse, r2
    """
    # Ensure consistent shape [B, N, T]
    if pred.dim() == 3:
        if pred.shape[1] > pred.shape[2]:  # Likely [B, T, N]
            pred = pred.permute(0, 2, 1)
            target = target.permute(0, 2, 1)
    
    # MSE (Mean Squared Error)
    mse = F.mse_loss(pred, target).item()
    
    # MAE (Mean Absolute Error)
    mae = F.l1_loss(pred, target).item()
    
    # RMSE (Root Mean Squared Error)
    rmse = torch.sqrt(F.mse_loss(pred, target)).item()
    
    # R² Score
    ss_res = torch.sum((target - pred) ** 2)
    ss_tot = torch.sum((target - torch.mean(target)) ** 2)
    r2 = (1 - ss_res / (ss_tot + 1e-8)).item()
    
    # Explained Variance
    var_pred = torch.var(pred)
    var_target = torch.var(target)
    explained_var = (1 - torch.var(target - pred) / (var_target + 1e-8)).item()
    
    return {
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'explained_variance': explained_var
    }
