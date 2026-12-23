"""Validate one AsymVQ-JSCC checkpoint on a single image or a flat directory."""

import argparse
import csv
import math
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from PIL import Image

from channel import OFFSETS, normalized_path, transmit
from inference import AsymVQ
from validation_data import load_crop, records


def configure():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False


class Metrics:
    def __init__(self, device, psnr_only):
        self.psnr_only = psnr_only
        if not psnr_only:
            import lpips
            from DISTS_pytorch import DISTS

            self.alex = lpips.LPIPS(net="alex", version="0.1", lpips=True).eval().to(device)
            self.dists = DISTS(load_weights=True).eval().to(device)

    @torch.inference_mode()
    def __call__(self, source, reconstruction):
        mse = float((source - reconstruction).square().mean()) / 4
        values = {"psnr_db": -10 * math.log10(mse) if mse else math.inf}
        if not self.psnr_only:
            with torch.backends.cudnn.flags(allow_tf32=False):
                values["lpips_alex"] = float(self.alex(reconstruction, source).mean())
            # Keep the reference RGB8-to-DISTS conversion order on both layouts.
            x = (source.clamp(-1, 1) + 1) / 2
            y = (reconstruction.clamp(-1, 1) + 1) / 2
            values["dists"] = float(self.dists(y, x).mean())
        return values


def _prepare(rgb, device, normalized):
    # Preserve the original input layout and FP32 operation order for each path.
    x = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).unsqueeze(0)
    if normalized:
        return (x.contiguous().float() / 255 * 2 - 1).to(device)
    return x.to(device).float() / 127.5 - 1


@torch.inference_mode()
def reconstruct(model, rgb, dataset, index, channel, snr, repeat, cache):
    """Reuse the fixed transmitter output within an image, then score in RGB8."""
    normalized = normalized_path(model.variant, channel, snr)
    if normalized not in cache:
        source = _prepare(rgb, model.device, normalized)
        cache[normalized] = source, model.encode(source)
    source, symbols = cache[normalized]
    received = transmit(symbols, model, dataset, index, channel, snr, repeat)
    decoded = model.decode(received).clamp(-1, 1)
    if model.variant == "matched_f4":
        # Match float-to-PIL truncation and CPU normalization on RGB8 readback.
        pixels = ((decoded + 1) / 2 * 255).byte()
        recon = (pixels.cpu().float() / 255 * 2 - 1).to(model.device)
    else:
        pixels = ((decoded + 1) * 127.5).round().byte()
        recon = pixels.float() / 127.5 - 1
    return source, recon, pixels


def mean_scores(rows):
    return {key: fmean(row[key] for row in rows) for key in rows[0]}


def evaluate(model, data, args, metrics):
    matched = model.variant == "matched_f4"
    repeats = args.repeats if args.repeats is not None else (1 if matched else 5)
    channels = ["awgn", "rayleigh"] if args.channel == "both" else [args.channel]
    if matched and model.device.type != "cuda":
        print("Note: matched_f4 uses device-specific noise. The paper used CUDA.")
    groups = {(ch, snr): [] for ch in channels for snr in args.snr}
    mismatches = []
    print(f"{model.variant} | {model.side**2} uses | {model.device} | "
          f"{len(data)} images | {repeats} draw(s) per setting")
    for number, (index, path) in enumerate(data, start=1):
        rgb = load_crop(path)
        cache = {}
        for (channel, snr), results in groups.items():
            trials = []
            for repeat in range(repeats):
                source, recon, pixels = reconstruct(
                    model, rgb, args.dataset, index, channel, snr, repeat, cache
                )
                trials.append(metrics(source, recon))
                if args.save_dir or args.check_examples:
                    array = pixels[0].permute(1, 2, 0).contiguous().cpu().numpy()
                if args.check_examples:
                    example = Path(__file__).parent / "assets" / f"tecnick-{index:03d}.png"
                    with Image.open(example) as image:
                        expected = np.array(image.convert("RGB"), dtype=np.int16)
                    if expected.shape != array.shape:
                        raise ValueError(f"Unexpected image size in {example}")
                    delta = np.abs(expected - array)
                    print(f"{example.name} | max RGB8 difference = {delta.max()}")
                    if delta.any():
                        mismatches.append(index)
                if args.save_dir:
                    folder = args.save_dir / model.variant / args.dataset / channel / f"{snr}dB"
                    folder.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(array).save(folder / f"{index:03d}_r{repeat}.png")
            results.append(mean_scores(trials))
        if number % 10 == 0 or number == len(data):
            print(f"Processed {number}/{len(data)}", flush=True)

    rows = []
    for (channel, snr), results in groups.items():
        scores = mean_scores(results)
        print(f"{channel:8s} {snr:2d} dB  " +
              "  ".join(f"{key}={value:.6f}" for key, value in scores.items()))
        rows.append(dict(variant=model.variant, dataset=args.dataset, channel=channel,
                         snr_db=snr, images=len(data), repeats=repeats,
                         complex_uses=model.side**2, **scores))
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        with args.summary.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if mismatches:
        raise SystemExit(f"Pixel mismatch at {mismatches}. Check input images, CUDA and package versions.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help="v1.0 SafeTensors file")
    parser.add_argument("--input", required=True, type=Path, help="RGB image or flat image folder")
    parser.add_argument("--dataset", choices=list(OFFSETS), default="custom")
    parser.add_argument("--index", type=int, help="1-based original image index for a single file")
    parser.add_argument("--channel", choices=["awgn", "rayleigh", "both"], default="awgn")
    parser.add_argument("--snr", type=int, nargs="+", default=[10], help="Integer SNRs in dB, 0 to 20")
    parser.add_argument("--repeats", type=int, choices=range(1, 6),
                        help="Defaults to 5 for system models and 1 for matched_f4")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--psnr-only", action="store_true", help="Skip LPIPS and DISTS model downloads")
    parser.add_argument("--check-examples", action="store_true",
                        help="Check the three Tecnick reconstructions against the README images")
    parser.add_argument("--save-dir", type=Path, help="Save RGB8 reconstructions as PNG files")
    parser.add_argument("--summary", type=Path, help="Save mean scores to a CSV file")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or install CUDA-enabled PyTorch.")
    if any(s < 0 or s > 20 for s in args.snr) or len(set(args.snr)) != len(args.snr):
        parser.error("--snr expects distinct integers between 0 and 20.")
    if args.summary and args.summary.suffix.lower() != ".csv":
        parser.error("--summary must be a .csv path.")
    configure()
    try:
        data = records(args.input, args.dataset, args.index)
        model = AsymVQ(args.weights, torch.device(args.device))
        if model.variant == "matched_f4" and (args.channel != "awgn" or args.repeats not in (1, None)):
            parser.error("Use --channel awgn and --repeats 1 with matched_f4.")
        if args.check_examples:
            if args.dataset != "tecnick" or model.variant != "matched_f4" or args.snr != [10]:
                parser.error("--check-examples requires matched_f4, --dataset tecnick and --snr 10.")
            data = [(i, p) for i, p in data if i in (21, 51, 90)]
            if len(data) != 3:
                parser.error("Provide the original Tecnick images 021, 051 and 090 in one folder.")
        metrics = Metrics(model.device, args.psnr_only)
        evaluate(model, data, args, metrics)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
