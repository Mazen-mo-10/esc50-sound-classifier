"""PANNs CNN14, vendored so the app does not import the `panns_inference` package.

The published `panns_inference` package reads a label csv at import time
(`panns_inference/config.py`), downloading it with `wget` if it is missing.
On a host where that download is blocked the import dies with FileNotFoundError,
which is exactly what happened on Streamlit Community Cloud. The architecture
below is the reference Cnn14 from
https://github.com/qiuqiangkong/audioset_tagging_cnn (the same code the package
ships), with the training-only parts removed, so the app can build the network
and load the AudioSet weights with nothing but torch and torchlibrosa.

Nothing here is retrained: the weights come from the AudioSet checkpoint and the
encoder stays frozen.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.stft import LogmelFilterBank, Spectrogram

PANNS_SAMPLE_RATE = 32_000
PANNS_WINDOW_SIZE = 1024
PANNS_HOP_SIZE = 320
PANNS_MEL_BINS = 64
PANNS_FMIN = 50
PANNS_FMAX = 14_000
PANNS_CLASSES = 527


def init_layer(layer) -> None:
    nn.init.xavier_uniform_(layer.weight)
    if hasattr(layer, "bias") and layer.bias is not None:
        layer.bias.data.fill_(0.0)


def init_bn(bn) -> None:
    bn.bias.data.fill_(0.0)
    bn.weight.data.fill_(1.0)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3),
                               stride=(1, 1), padding=(1, 1), bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=(3, 3),
                               stride=(1, 1), padding=(1, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        init_layer(self.conv1)
        init_layer(self.conv2)
        init_bn(self.bn1)
        init_bn(self.bn2)

    def forward(self, x, pool_size=(2, 2), pool_type="avg"):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if pool_type == "avg":
            x = F.avg_pool2d(x, kernel_size=pool_size)
        elif pool_type == "max":
            x = F.max_pool2d(x, kernel_size=pool_size)
        else:
            raise ValueError(pool_type)
        return x


class Cnn14(nn.Module):
    """PANNs CNN14 (AudioSet, mAP 0.431), inference only."""

    def __init__(self, sample_rate: int = PANNS_SAMPLE_RATE,
                 window_size: int = PANNS_WINDOW_SIZE,
                 hop_size: int = PANNS_HOP_SIZE,
                 mel_bins: int = PANNS_MEL_BINS,
                 fmin: int = PANNS_FMIN, fmax: int = PANNS_FMAX,
                 classes_num: int = PANNS_CLASSES):
        super().__init__()
        self.spectrogram_extractor = Spectrogram(
            n_fft=window_size, hop_length=hop_size, win_length=window_size,
            window="hann", center=True, pad_mode="reflect", freeze_parameters=True)
        self.logmel_extractor = LogmelFilterBank(
            sr=sample_rate, n_fft=window_size, n_mels=mel_bins, fmin=fmin, fmax=fmax,
            ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True)

        self.bn0 = nn.BatchNorm2d(mel_bins)
        self.conv_block1 = ConvBlock(in_channels=1, out_channels=64)
        self.conv_block2 = ConvBlock(in_channels=64, out_channels=128)
        self.conv_block3 = ConvBlock(in_channels=128, out_channels=256)
        self.conv_block4 = ConvBlock(in_channels=256, out_channels=512)
        self.conv_block5 = ConvBlock(in_channels=512, out_channels=1024)
        self.conv_block6 = ConvBlock(in_channels=1024, out_channels=2048)
        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, classes_num, bias=True)
        init_bn(self.bn0)
        init_layer(self.fc1)
        init_layer(self.fc_audioset)

    def forward(self, input: torch.Tensor) -> dict:
        """input: (batch, samples) at 32 kHz. Returns clipwise_output and embedding."""
        x = self.spectrogram_extractor(input)          # (b, 1, frames, freq)
        x = self.logmel_extractor(x)                   # (b, 1, frames, mels)
        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)

        x = self.conv_block1(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block2(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block3(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block4(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block5(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block6(x, pool_size=(1, 1), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = torch.mean(x, dim=3)

        x1, _ = torch.max(x, dim=2)
        x2 = torch.mean(x, dim=2)
        x = x1 + x2
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu_(self.fc1(x))
        embedding = F.dropout(x, p=0.5, training=self.training)
        clipwise_output = torch.sigmoid(self.fc_audioset(x))
        return {"clipwise_output": clipwise_output, "embedding": embedding}


def build_cnn14(state_dict: dict) -> Cnn14:
    """Build Cnn14 and load a checkpoint state dict (keys without a prefix)."""
    model = Cnn14()
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if len(missing) > 8:
        raise RuntimeError(f"checkpoint does not match Cnn14: missing {list(missing)[:8]}")
    model.eval()
    return model
