import torch


class NeuralLoss:
    """
    Neural loss class
    """

    def latent_smoothness(z, cfg):
        """Temporal difference regularization for smooth latent dynamics.
        Penalizes abrupt changes in latents across consecutive timesteps.

        Args:
            z: [B, T, z_channels] latent tensor
            cfg: config with td_k (temporal window) and latent_td_beta (per-lag decay weight)

        Returns:
            smoothness_loss: scalar
        """
        z_diff = 0
        for i in range(1, min(cfg.td_k + 1, z.shape[1])):
            z_diff += ((z[:, :-i, :] - z[:, i:, :]) ** 2 * (1 / (1 + i))).mean()
        return z_diff * cfg.latent_td_beta

    def latent_autocorr_loss(z):
        """Lag-1 autocorrelation smoothness loss.

        Minimizing this loss maximizes temporal correlation between consecutive
        latent steps. Unlike the TD loss, this is scale-invariant and does NOT
        collapse to zero when latents become constant — making it robust to the
        TD loss's failure mode of flatlining the latent trajectory.

        Loss = 1 - mean_lag1_autocorr, range [0, 2]:
          0 = perfectly smooth (consecutive steps identical in direction)
          1 = uncorrelated (white noise)
          2 = perfectly anti-correlated (maximum jitter)

        Args:
            z: [B, T, z_channels] latent tensor (typically mean_n)

        Returns:
            loss: scalar in [0, 2], lower is smoother
        """
        z1 = z[:, :-1, :]   # [B, T-1, D]
        z2 = z[:, 1:,  :]   # [B, T-1, D]

        # Center each dim over time to compute correlation
        z1c = z1 - z1.mean(dim=1, keepdim=True)
        z2c = z2 - z2.mean(dim=1, keepdim=True)

        num   = (z1c * z2c).mean(dim=1)                                          # [B, D]
        denom = torch.sqrt((z1c ** 2).mean(dim=1) * (z2c ** 2).mean(dim=1) + 1e-8)  # [B, D]
        r1    = num / denom   # [B, D], in [-1, 1]

        return 1.0 - r1.mean()   # scalar

    def kl_loss(mean, log_var):
        """
        Compute KL divergence loss KL(q(z|x) || p(z))
        where p(z) = N(0, I)
        
        Args:
            mean: [B, T, z_channels] posterior mean
            log_var: [B, T, z_channels] posterior log variance
        
        Returns:
            kl_loss: scalar, averaged KL divergence
        """
        # KL(q||p) = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        # Sum over latent dimension (z_channels), then mean over batch and time
        kl = -0.5 * torch.sum(1 + log_var - mean.pow(2) - log_var.exp(), dim=-1)  # [B, T]
        return kl.mean() 
