"""FP32 inference for the four AsymVQ-JSCC v1.0 SafeTensors checkpoints."""

import hashlib
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn import functional as F


# Fixed transmit amplitudes from power calibration, shared across images and SNRs.
# Each calibration belongs to one specific checkpoint.
CHECKPOINTS = {
    "f16": (16, 1.0232352495578392, "8496b12aebe38af1a0b6d2c5cdd83d1f2cd949a70ca5c678f4636d5d0975c908"),
    "f8": (8, 1.0438307772102478, "a4b49ab442eb8937db69f743bc3f541f10d19c86a3e5f40758d0b1687b20c10f"),
    "f4": (4, 1.0428561214824623, "630a6d9d0090fa7a5a618099db6ef6871cc8ee827087e52e033fc987747a42bf"),
    "matched_f4": (4, 1.0757772430432624, "1f2655bf4d64bb71f224c815270b929b29f4ce750c4b02f1be37eeb0084903a9"),
}


def _swish(x):
    return x * torch.sigmoid(x)


class AsymVQ:
    """A single-image codec. encode() has no channel or SNR argument."""

    def __init__(self, path: Path, device: torch.device):
        path = Path(path).expanduser()
        with safe_open(str(path), framework="pt", device="cpu") as header:
            self.variant = (header.metadata() or {}).get("variant")
        if self.variant not in CHECKPOINTS:
            raise ValueError("Expected an AsymVQ-JSCC v1.0 checkpoint.")
        factor, self.amplitude, expected = CHECKPOINTS[self.variant]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {path}. Check the v1.0 download.")
        self.device = torch.device(device)
        self.side = 256 // factor
        self.levels = range(factor.bit_length())
        self.weights = load_file(str(path), device=str(self.device))
        self.codebook = self.weights["quantize.embedding.weight"]
        prior = self.weights["quantize.prior"]
        prior = prior / prior.sum().clamp_min(1e-8)
        points = self._linear(self.codebook, "quantize.down_mapper.proj")
        points = points - (prior[:, None] * points).sum(dim=0)
        energy = (prior * points.square().sum(dim=-1)).sum()
        self.constellation = points * torch.rsqrt(energy + 1e-8)
        self.power = (prior * self.constellation.square().sum(dim=-1)).sum()

    def _linear(self, x, name):
        return F.linear(x, self.weights[name + ".weight"], self.weights[name + ".bias"])

    def _conv(self, x, name, stride=1):
        weight = self.weights[name + ".weight"]
        # Strided convolutions use explicit right and bottom padding in encode().
        pad = weight.shape[-1] // 2 if stride == 1 else 0
        return F.conv2d(x, weight, self.weights[name + ".bias"], stride, pad)

    def _norm(self, x, name, latent):
        norm = name if latent is None else name + ".norm_layer"
        y = F.group_norm(x, 32, self.weights[norm + ".weight"],
                         self.weights[norm + ".bias"], eps=1e-6)
        if latent is None:
            return y
        z = F.interpolate(latent, size=x.shape[-2:], mode="nearest")
        return y * self._conv(z, name + ".conv_y") + self._conv(z, name + ".conv_b")

    def _block(self, x, name, latent):
        y = x
        for j in (1, 2):
            y = _swish(self._norm(y, f"{name}.norm{j}", latent))
            y = self._conv(y, f"{name}.conv{j}")
        if x.shape[1] != y.shape[1]:
            x = self._conv(x, name + ".nin_shortcut")
        return x + y

    def _attention(self, x, name, latent):
        y = self._norm(x, name + ".norm", latent)
        q, k, v = (self._conv(y, f"{name}.{key}").flatten(2) for key in "qkv")
        logits = torch.bmm(q.transpose(1, 2), k) * x.shape[1] ** -0.5
        y = torch.bmm(v, logits.softmax(dim=2).transpose(1, 2)).reshape_as(x)
        return x + self._conv(y, name + ".proj_out")

    def _middle(self, x, name, latent=None):
        x = self._block(x, name + ".block_1", latent)
        x = self._attention(x, name + ".attn_1", latent)
        return self._block(x, name + ".block_2", latent)

    def _stage(self, x, name, count, latent=None):
        for i in range(count):
            x = self._block(x, f"{name}.block.{i}", latent)
            attention = f"{name}.attn.{i}"
            if attention + ".q.weight" in self.weights:
                x = self._attention(x, attention, latent)
        return x

    @torch.inference_mode()
    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """Map an RGB image in [-1, 1] to a sequence of discrete I/Q points."""
        if image.shape != (1, 3, 256, 256):
            raise ValueError("Expected [1, 3, 256, 256] RGB input.")
        x = self._conv(image, "encoder.conv_in")
        for i in self.levels:
            stage = f"encoder.down.{i}"
            x = self._stage(x, stage, 2)
            if i < self.levels[-1]:
                x = self._conv(F.pad(x, (0, 1, 0, 1)), stage + ".downsample.conv", stride=2)
        x = self._middle(x, "encoder.mid")
        x = _swish(self._norm(x, "encoder.norm_out", None))
        x = self._conv(self._conv(x, "encoder.conv_out"), "quant_conv")
        tokens = x.permute(0, 2, 3, 1).contiguous().reshape(-1, 4)
        indices = torch.cdist(tokens, self.codebook).square().argmin(dim=-1)
        return self.constellation[indices]

    @torch.inference_mode()
    def decode(self, observations: torch.Tensor) -> torch.Tensor:
        """Project equalized I/Q pairs into continuous features and decode RGB."""
        if observations.shape != (self.side**2, 2):
            raise ValueError(f"Expected {self.side**2} received I/Q pairs.")
        x = self._linear(observations, "quantize.up_mapper")
        x = x.reshape(1, self.side, self.side, 4).permute(0, 3, 1, 2).contiguous()
        z = self._conv(x, "post_quant_conv")
        x = self._middle(self._conv(z, "decoder.conv_in"), "decoder.mid", z)
        for i in reversed(self.levels):
            stage = f"decoder.up.{i}"
            x = self._stage(x, stage, 3, z)
            if i:
                x = self._conv(F.interpolate(x, scale_factor=2, mode="nearest"),
                               stage + ".upsample.conv")
        x = _swish(self._norm(x, "decoder.norm_out", z))
        return self._conv(x, "decoder.conv_out")
