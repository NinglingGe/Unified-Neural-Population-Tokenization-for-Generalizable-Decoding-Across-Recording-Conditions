import torch
import torch.nn as nn
from einops import rearrange
from tqdm import tqdm

class BehaviorScaler(nn.Module):
    """
    Manages normalization for behavior data.
    Supports two modes:
      - max scaling: scale to [-1, 1] by dividing by global absolute max
      - z-score: subtract mean and divide by std (per channel)
    """
    def __init__(self, dataset_loader=None, device='cpu'):
        super().__init__()

        self.register_buffer('max', torch.zeros(1))
        # z-score buffers: shape [1, C, 1] for broadcasting with [B, C, T]
        self.register_buffer('mean', torch.zeros(1))
        self.register_buffer('std', torch.ones(1))
        if dataset_loader is not None:
            self.fit(dataset_loader, device)

    def fit(self, dataloader, device='cpu'):
        """Compute global statistics from the entire training dataset."""
        print("Computing global behavior statistics...")
        all_behavior = []

        # Iterate through loader to collect all behavior data
        # Note: This might be memory intensive for massive datasets.
        # If so, compute running mean/std. For Poyo/NLB, this is usually fine.
        for _, batch in tqdm(dataloader, desc="Calculating Stats"):
            if 'behavior' in batch and batch['behavior'] is not None:
                # Shape: [B, C, T] -> [B, T, C] -> Reshape to [N, C]
                beh = batch['behavior'].to(device) # [B, C, T]
                beh = rearrange(beh, 'b c t -> (b t) c')
                all_behavior.append(beh)

        if not all_behavior:
            raise ValueError("No behavior data found in dataloader to fit normalizer.")

        all_behavior = torch.cat(all_behavior, dim=0) # [Total_Time_Points, C]

        # Calculate absolute maximum (for max-scaling mode)
        max_val = torch.max(torch.abs(all_behavior)) # [1]
        print(f"  Global Max: {max_val.item()}")
        self.max = max_val

        # Calculate mean and std per channel (for z-score mode)
        mean = torch.mean(all_behavior, dim=0) # [C]
        std = torch.std(all_behavior, dim=0)   # [C]
        std[std < 1e-6] = 1.0  # prevent division by zero
        # Reshape for broadcasting with [B, C, T]: [C] -> [1, C, 1]
        self.mean = mean.view(1, -1, 1)
        self.std = std.view(1, -1, 1)
        print(f"  Global Mean: {mean.cpu().numpy()}")
        print(f"  Global Std:  {std.cpu().numpy()}")

    def scale(self, x):
        return x / self.max.to(x.device)

    def z_score(self, x):
        """Z-score normalize: (x - mean) / std. Input shape: [B, C, T]."""
        return (x - self.mean.to(x.device)) / self.std.to(x.device)

