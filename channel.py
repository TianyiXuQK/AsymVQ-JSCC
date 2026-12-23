"""Reproducible complex AWGN and block-Rayleigh channels with receiver CSI."""

import math

import torch


OFFSETS = {"custom": 0, "kodak": 1_000_000, "div2k": 2_000_000,
           "clic": 3_000_000, "tecnick": 4_000_000}


def normalized_path(variant, channel, snr):
    """Preserve the paper's two FP32 implementations of the same power scaling."""
    return variant == "matched_f4" or (
        channel == "rayleigh" and (variant != "f4" or snr == 10)
    )


def _noise_scale(snr, amplitude, power):
    # Divide the channel equation by the fixed transmit amplitude.
    db = power.new_tensor(snr + 20 * math.log10(amplitude))
    return torch.sqrt(power / (2 * torch.pow(power.new_tensor(10.0), db / 10)))


def _rayleigh_iq(symbols, h, noise):
    """One complex gain per image. Equalize by conj(h) / |h|^2."""
    a, b = h.unbind()
    x, y = symbols.unbind(-1)
    faded = torch.stack((a * x - b * y, a * y + b * x), dim=-1)
    u, v = (faded + noise).unbind(-1)
    denom = h.square().sum().clamp_min(1e-8)
    return torch.stack(((a * u + b * v) / denom, (a * v - b * u) / denom), dim=-1)


@torch.inference_mode()
def transmit(symbols, model, dataset, index, channel, snr, repeat):
    """Return equalized real I/Q pairs. Images are 1-based, repeats are 0-based."""
    device = symbols.device
    if channel not in ("awgn", "rayleigh"):
        raise ValueError(f"Unknown channel: {channel}")
    if model.variant == "matched_f4":
        if channel != "awgn" or repeat != 0:
            raise ValueError("The matched protocol uses one AWGN draw per image and SNR.")
        seed = 2027111400 + index * 100 + snr
        rng = torch.Generator(device=device).manual_seed(seed)
        noise = torch.randn(symbols.shape, generator=rng, device=device)
        return symbols + _noise_scale(snr, model.amplitude, model.power) * noise

    # Use a common prefix of the same two 4096-sample draws at every rate.
    offset = OFFSETS[dataset]
    seed = 2026121500 + offset + index * 1000 + repeat * 100 + snr
    rng = torch.Generator(device="cpu").manual_seed(seed)
    real = torch.randn(4096, generator=rng)
    imag = torch.randn(4096, generator=rng)
    noise = torch.complex(real, imag)[:len(symbols)].to(device)
    h = torch.tensor(1 + 0j, device=device)
    if channel == "rayleigh":
        rng.manual_seed(2026121400 + offset + index * 100 + repeat)
        gain = (torch.randn(2, generator=rng) / math.sqrt(2)).to(device)
        if normalized_path(model.variant, channel, snr):
            scale = _noise_scale(snr, model.amplitude, model.power)
            return _rayleigh_iq(symbols, gain, scale * torch.view_as_real(noise))
        h = torch.view_as_complex(gain)

    tx = torch.view_as_complex(symbols.contiguous())
    gain = h * model.amplitude
    received = gain * tx + noise * math.sqrt(10 ** (-snr / 10) / 2)
    return torch.view_as_real(received / gain)
