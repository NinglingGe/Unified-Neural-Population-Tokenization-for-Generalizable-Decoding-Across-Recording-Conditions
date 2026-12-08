import torch
import torch.nn as nn

from .modules import nonlinearity, Normalize, ResnetBlock, Downsample, AttnBlock


class NeuralEncoder(nn.Module):
    """
    Universal / Variational Latent Encoder backbone for the Unified Tokenizer (UT).

    Compresses standardized neural population representations [B, in_channels, H, T]
    into low-dimensional latent feature maps [B, z_channels, H', T].
    """

    def __init__(
        self,
        *,
        ch=64,
        ch_mult=(1, 2, 4, 8),
        num_res_blocks=(2, 2, 2, 2),
        attn_resolutions=[],
        dropout=0.0,
        resamp_with_conv=True,
        in_channels=128,
        resolution=1024,
        z_channels=512,
        double_z=False,
        **ignore_kwargs,
    ):
        super().__init__()
        self.ch = ch
        self.num_resolutions = len(ch_mult)
        self.resolution = resolution
        self.in_channels = in_channels

        assert len(ch_mult) == len(num_res_blocks), "ch_mult and num_res_blocks must have the same length"
        self.num_res_blocks = num_res_blocks

        # downsampling
        self.conv_in = torch.nn.Conv2d(
            in_channels,
            self.ch,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        curr_res = resolution
        in_ch_mult = (1,) + tuple(ch_mult)
        self.down = nn.ModuleList()
        for i_level in range(self.num_resolutions):  # channel upsampling, every channel-level has num_res_block*(res_block+[attn_block]+downsample)
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks[i_level]):
                block.append(
                    ResnetBlock(
                        in_channels=block_in,
                        out_channels=block_out,
                        dropout=dropout,
                    )
                )
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(block_in))
            down = nn.Module()
            down.block = block
            down.attn = attn

            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resamp_with_conv)  # spatial downsampling
                curr_res = curr_res // 2
            self.down.append(down)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(
            in_channels=block_in,
            out_channels=block_in,
            dropout=dropout,
        )
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(
            in_channels=block_in,
            out_channels=block_in,
            dropout=dropout,
        )

        # end
        self.norm_out = Normalize(block_in)
        self.conv_out = torch.nn.Conv2d(
            block_in,
            2 * z_channels if double_z else z_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

    def forward(self, x):
        # downsampling
        hs = [self.conv_in(x)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks[i_level]):
                h = self.down[i_level].block[i_block](hs[-1])
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # middle
        h = hs[-1]
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)  # b c d t

        # end
        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        return h
