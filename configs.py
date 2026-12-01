from dataclasses import dataclass
from typing import List


@dataclass
class BlockConfig:
    in_channels: int
    out_channels: int
    resample_type: str
    norm_eps: float = 1e-5
    dropout_p: float = 0.2


@dataclass
class TimeStepConfig:
    n_timesteps: int = 1000
    embedding_matrix_dim: int = 256
    embedding_dim: int = 1024


@dataclass
class ModelConfig:
    initial_dim: int
    encoders: List[BlockConfig]
    mid_conf: BlockConfig
    decoders: List[BlockConfig]
    final_dim: int


ENCODERS = [
    BlockConfig(32, 32, "down"),
    BlockConfig(32, 128, "identity"),
    BlockConfig(128, 128, "down"),
    BlockConfig(128, 512, "identity"),
    BlockConfig(512, 512, "down"),
]
MID_CONF = BlockConfig(512, 512, "identity")
DECODERS = [
    BlockConfig(512, 512, "up_pixelshuffle"),
    BlockConfig(1024, 128, "identity"),
    BlockConfig(128, 128, "up_pixelshuffle"),
    BlockConfig(256, 32, "identity"),
    BlockConfig(32, 32, "up_pixelshuffle"),
]
MODEL_CONFIG = ModelConfig(32, ENCODERS, MID_CONF, DECODERS, 32)
TIMESTEP_CONFIG = TimeStepConfig()
