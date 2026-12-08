import torch.nn as nn
import torch.nn.functional as F

from .modules import ResnetBlock, AttnBlock


class NeuroReconstructor(nn.Module):
    """
    Adaptive Neural Reconstructor with flexible output neuron counts.

    Maps standardized decoder features [B, C, H, T] back to target neural
    population activity [B, N, T] via adaptive interpolation, where N is
    specified at runtime. Discarded at inference time in the Unified Tokenizer (UT).

    Args:
        base_channel: Input channel dimension (consistent with projector output).
        out_channels: Output channels (typically 1 for neural activity).
        num_blocks: Number of residual blocks.
        dropout: Dropout probability.
        use_attention: Whether to use attention blocks.
    """

    def __init__(
        self,
        base_channel=128,
        out_channels=1,
        num_blocks=2,
        dropout=0.1,
        use_attention=False,
    ):
        super().__init__()
        self.base_channel = base_channel
        self.out_channels = out_channels
        self.use_attention = use_attention

        # Residual blocks for feature refinement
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

        # Feature processing layers
        self.process1 = nn.Conv2d(
            base_channel,
            base_channel,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.norm1 = nn.GroupNorm(
            num_groups=min(8, base_channel),
            num_channels=base_channel,
            eps=1e-6,
            affine=True,
        )
        self.act = nn.LeakyReLU()

        self.process2 = nn.Conv2d(
            base_channel,
            base_channel // 2,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.norm2 = nn.GroupNorm(
            num_groups=min(8, base_channel // 2),
            num_channels=base_channel // 2,
            eps=1e-6,
            affine=True,
        )

        # Output layer
        self.out = nn.Conv2d(
            base_channel // 2,
            out_channels,
            kernel_size=1,
        )

    def forward(self, x, target_neurons):
        """
        Args:
            x: [B, base_channel, H, T] features from decoder.
            target_neurons: int, desired output neuron count.
        Returns:
            output: [B, target_neurons, T] reconstructed neural activity.
        """
        B, C, H, T = x.shape

        # Adaptive interpolation to target neuron count
        x = F.interpolate(
            x,
            size=(target_neurons, T),
            mode="nearest",
        )  # [B, base_channel, target_neurons, T]

        # Apply residual blocks
        for res_block in self.res_blocks:
            x = res_block(x)

        # Apply attention if enabled
        if self.use_attention:
            x = self.atten(x)

        # Feature processing
        x = self.process1(x)
        x = self.norm1(x)
        x = self.act(x)

        x = self.process2(x)
        x = self.norm2(x)
        x = self.act(x)

        # Output projection
        x = self.out(x)  # [B, out_channels, target_neurons, T]

        # Apply ELU+1 activation and squeeze channel dimension
        output = F.elu(x).squeeze(1) + 1  # [B, target_neurons, T]

        return output
