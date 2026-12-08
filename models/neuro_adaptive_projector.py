import torch.nn as nn
import torch.nn.functional as F

from .modules import ResnetBlock, AttnBlock


class NeuroAdaptiveProjector(nn.Module):
    """
    Adaptive Neural Projector for handling variable-size neural populations.

    Corresponds to the Shared Temporal Encoder and Adaptive Symmetric Aggregator
    in the Unified Tokenizer (UT). Projects variable-size neural activity
    [B, N, T] into a fixed-size, permutation-invariant representation
    [B, base_channel, unified_n, T].

    Args:
        unified_n: Target output neuron dimension after adaptive average pooling.
        base_channel: Number of projection channels.
        kernel_size: Kernel size for 2D convolutions.
        num_blocks: Number of residual blocks.
        dropout: Dropout probability.
        use_attention: Whether to apply an attention block.
    """

    def __init__(
        self,
        unified_n=1024,
        base_channel=128,
        kernel_size=3,
        num_blocks=2,
        dropout=0.1,
        use_attention=True,
    ):
        super().__init__()
        self.unified_n = unified_n
        self.base_channel = base_channel
        self.use_attention = use_attention

        # Initial expansion: 1 channel -> base_channel
        self.neuron_expand = nn.Conv2d(
            in_channels=1,
            out_channels=base_channel,
            kernel_size=(kernel_size, kernel_size),
            stride=1,
            padding=(kernel_size // 2, kernel_size // 2),
            bias=True,
        )
        self.norm1 = nn.GroupNorm(
            num_groups=min(32, base_channel),
            num_channels=base_channel,
            eps=1e-6,
            affine=True,
        )
        self.act = nn.LeakyReLU()

        # Residual blocks for feature extraction
        self.res_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.res_blocks.append(
                ResnetBlock(
                    in_channels=base_channel,
                    out_channels=base_channel,
                    conv_shortcut=False,
                    dropout=dropout,
                )
            )

        # Optional attention block
        if use_attention:
            self.atten = AttnBlock(base_channel)

        # Final normalization
        self.norm_out = nn.GroupNorm(
            num_groups=min(32, base_channel),
            num_channels=base_channel,
            eps=1e-6,
            affine=True,
        )

    def forward(self, x):
        """
        Args:
            x: [B, N, T] neural activity where N can vary across samples.
        Returns:
            [B, base_channel, unified_n, T] standardized features.
        """
        B, N, T = x.shape

        # Add channel dimension: [B, N, T] -> [B, 1, N, T]
        x = x.unsqueeze(1)

        # Initial expansion
        x = self.neuron_expand(x)  # [B, base_channel, N, T]

        # Adaptive pooling to target height
        x = F.adaptive_avg_pool2d(x, output_size=(self.unified_n, T))  # [B, base_channel, unified_n, T]

        # Normalize and activate
        x = self.norm1(x)
        x = self.act(x)

        # Apply residual blocks
        for res_block in self.res_blocks:
            x = res_block(x)

        # Apply attention if enabled
        if self.use_attention:
            x = self.atten(x)

        # Final normalization
        x = self.norm_out(x)
        x = self.act(x)

        return x  # [B, base_channel, unified_n, T]
