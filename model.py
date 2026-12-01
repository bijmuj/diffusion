import math

import torch
from torch import nn
from torch.nn import functional as F

from configs import BlockConfig, ModelConfig, TimeStepConfig


class TimeStepEmbedding(nn.Module):
    def __init__(self, config: TimeStepConfig):
        super().__init__()

        # sinusoidal_matrix shape: n_timesteps, matrix_dim
        self.register_buffer(
            "sinusoidal_matrix",
            self._generate_sinusoidal_matrix(
                config.n_timesteps, config.embedding_matrix_dim
            ),
        )

        self.mlp = nn.Sequential(
            nn.Linear(config.embedding_matrix_dim, config.embedding_dim),
            nn.SiLU(),
            nn.Linear(config.embedding_dim, config.embedding_dim),
            nn.SiLU(),
        )

    def _generate_sinusoidal_matrix(self, n_timesteps, dim):
        half_dim = dim // 2

        exponent = -math.log(10000) * torch.arange(
            half_dim, dtype=torch.float32
        )
        exponent = exponent / half_dim

        frequencies = torch.exp(exponent).reshape(1, -1)

        # shape: (n_timesteps, dim // 2)
        args = (
            torch.arange(n_timesteps).reshape(n_timesteps, 1).float()
            * frequencies
        )

        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(self, timesteps):
        sinusoidal_matrix = self.sinusoidal_matrix[timesteps]

        return self.mlp(sinusoidal_matrix)


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim**0.5
        self.g = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.g * self.scale


class Block(nn.Module):
    def __init__(self, config: BlockConfig, timestep_config: TimeStepConfig):
        super().__init__()
        self.resample_type = config.resample_type
        self.in_conv = nn.Conv2d(
            config.in_channels,
            config.out_channels,
            kernel_size=(3, 3),
            padding=(1, 1),
            bias=False,
        )
        self.norm = RMSNorm(config.out_channels)
        self.act = nn.SiLU()

        if config.resample_type == "down":
            # scaling down through convolutions instead of pooling or pixel shuffle
            self.resample = nn.Conv2d(
                config.out_channels,
                config.out_channels,
                kernel_size=(4, 4),
                stride=2,
                padding=(1, 1),
            )
        elif config.resample_type == "up_pixelshuffle":
            # using pixel shuffle to upsample
            self.resample = nn.Sequential(
                nn.Conv2d(
                    config.out_channels,
                    config.out_channels * 4,
                    kernel_size=(3, 3),
                    padding=(1, 1),
                ),
                nn.PixelShuffle(2),
            )
        elif config.resample_type == "up_deconv":
            # using deconv to upsample
            self.resample = nn.ConvTranspose2d(
                config.out_channels,
                config.out_channels,
                kernel_size=(4, 4),
                stride=2,
                padding=(1, 1),
            )
        elif config.resample_type == "identity":
            self.resample = nn.Identity()
        else:
            raise Exception("Unknown value in config.resample_type")

        self.time_mlp = nn.Linear(
            timestep_config.embedding_dim, config.out_channels * 2
        )
        self.dropout = nn.Dropout(config.dropout_p)

    def forward(self, x, timestep, skip=None):
        if skip is not None:
            x = torch.cat([x, skip], dim=1)

        x = self.in_conv(x)
        x = self.norm(x)

        time_emb = self.time_mlp(timestep).reshape(x.shape[0], -1, 1, 1)
        scale, shift = time_emb.chunk(2, dim=1)
        x = x * (scale + 1) + shift

        x = self.act(x)
        x = self.dropout(x)

        return self.resample(x)


class UNet(nn.Module):
    def __init__(self, config: ModelConfig, timestep_config: TimeStepConfig):
        super().__init__()

        self.timestep_embedding = TimeStepEmbedding(timestep_config)

        self.in_conv = nn.Conv2d(
            3, config.initial_dim, kernel_size=(3, 3), stride=1, padding=(1, 1)
        )

        self.encoders = nn.ModuleList([])
        for encoder_conf in config.encoders:
            self.encoders.append(Block(encoder_conf, timestep_config))

        self.mid_block = Block(config.mid_conf, timestep_config)

        self.decoders = nn.ModuleList([])
        for decoder_conf in config.decoders:
            self.decoders.append(Block(decoder_conf, timestep_config))

        self.out_conv = nn.Conv2d(
            config.final_dim, 3, kernel_size=(3, 3), stride=1, padding=(1, 1)
        )

    def forward(self, x, timestep):
        timestep = self.timestep_embedding(timestep)
        x = self.in_conv(x)

        skips = []
        for encoder in self.encoders:
            x = encoder(x, timestep)

            if encoder.resample_type == "identity":
                skips.append(x)

        for decoder in self.decoders:
            skip = None
            if decoder.resample_type == "identity":
                skip = skips.pop(-1)

            x = decoder(x, timestep, skip)

        x = self.out_conv(x)
        return x
