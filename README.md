<h1 align="center">AsymVQ-JSCC</h1>

<p align="center">
  <strong>Constellation Shaping for Continuous Reconstruction:<br>
  A Paradigm for Vector-Quantized JSCC</strong>
</p>

<p align="center">
  Tianyi Xu, Jialing Zhao, Longying Hong, Fu Zou, Jialiang Wu, Mingming Ma, Yi Niu<sup>†</sup><br>
  Xidian University &nbsp;·&nbsp; <sup>†</sup>Corresponding author
</p>

<p align="center">
  <a href="#main-results">Results</a> ·
  <a href="#reconstructions">Reconstructions</a> ·
  <a href="#model-weights">Model weights</a> ·
  <a href="#validation">Validation</a> ·
  <a href="#evaluation-environment">Environment</a>
</p>

**Discrete transmission, continuous reconstruction.** AsymVQ-JSCC connects a vector-quantized image codec to a wireless channel. The transmitter maps each selected codeword to a learned I/Q point. The receiver projects noisy I/Q observations directly into continuous features for the image decoder. At each rate, the same model handles changes in SNR and fading without SNR feedback to the transmitter.

**Code availability.** This repository includes inference and validation code for the four [pretrained models](https://github.com/TianyiXuQK/AsymVQ-JSCC/releases/tag/v1.0). We will release the training code upon acceptance.

![The AsymVQ-JSCC encoder, learned constellation, wireless channel, continuous receiver and spatial decoder](assets/architecture.png)

## Main results

| Comparison | Evaluation | Result |
|---|---|---|
| Matched VQ backbone vs. CAVQ | Tecnick · 10 dB AWGN · CBR 1/48 | **58.3% lower AlexNet-LPIPS** and **43.1% lower DISTS** |
| Single-scale model vs. EF-LIC + LDPC | Four datasets · 0–20 dB · CBR 1/192 | **Lower LPIPS** at every tested SNR on both AWGN and block Rayleigh channels |
| Channel use vs. EF-LIC + LDPC | Four datasets · 10 dB block Rayleigh | **Over 87% fewer channel uses** on each dataset by LPIPS BD-rate |

We evaluate 256 × 256 center crops from Kodak, Tecnick, DIV2K and CLIC 2020 Professional. The channel bandwidth ratio (CBR) is the number of complex channel uses divided by the number of RGB values. BD-rate compares channel use over the range of perceptual quality shared by both methods.

## Reconstructions

The matched VQ model reconstructs these three Tecnick crops at 10 dB AWGN and CBR 1/48. Select an image to inspect it at its original 256 × 256 resolution.

| Petal texture · 051 | Lettering · 090 | Window grid · 021 |
|:---:|:---:|:---:|
| [![Red and white petals](assets/tecnick-051.png)](assets/tecnick-051.png) | [![Blue lettering on a pale background](assets/tecnick-090.png)](assets/tecnick-090.png) | [![Fine window frames beneath a sloping roof](assets/tecnick-021.png)](assets/tecnick-021.png) |

## Model weights

Download the FP32 SafeTensors files below into `weights/`. The validator checks the SHA-256 digest and selects the corresponding power calibration automatically. Start with `f8` for the SNR sweep in Figure 5.

| Experiment | Complex uses per image | CBR | Checkpoint |
|---|---:|---:|---|
| System · low rate | 256 | 1/768 | [`asymvq_f16.safetensors`](https://github.com/TianyiXuQK/AsymVQ-JSCC/releases/download/v1.0/asymvq_f16.safetensors) |
| System · medium rate | 1,024 | 1/192 | [`asymvq_f8.safetensors`](https://github.com/TianyiXuQK/AsymVQ-JSCC/releases/download/v1.0/asymvq_f8.safetensors) |
| System · high rate | 4,096 | 1/48 | [`asymvq_f4.safetensors`](https://github.com/TianyiXuQK/AsymVQ-JSCC/releases/download/v1.0/asymvq_f4.safetensors) |
| Matched VQ comparison | 4,096 | 1/48 | [`asymvq_matched_f4.safetensors`](https://github.com/TianyiXuQK/AsymVQ-JSCC/releases/download/v1.0/asymvq_matched_f4.safetensors) |

The two `f4` checkpoints share an architecture but use different training objectives. Use the matched checkpoint for Figures 3 and 4 and the three system checkpoints for Figure 6.

## Validation

Use Python 3.11 or later. Install PyTorch and torchvision for your hardware, then run the following commands from the repository root. Replace `data/example.png` with an image at least 256 pixels wide and tall.

```bash
python -m pip install -r requirements.txt
python validate.py --weights weights/asymvq_f8.safetensors --input data/example.png --snr 10 --repeats 1 --psnr-only --save-dir outputs
```

This runs a single AWGN transmission and writes a reconstruction to `outputs/f8/custom/awgn/10dB/001_r0.png`. Omit `--psnr-only` to include AlexNet-LPIPS and DISTS. The first full evaluation may download the pretrained AlexNet and VGG16 weights. CUDA is selected when available. Use `--device cpu` for a CPU run.

### Reproduce the paper's AsymVQ-JSCC curves

Use the original RGB images in a flat folder per dataset. The loader takes the central 256 × 256 pixels without resizing. Image indices determine the random draws, so keep the original filenames.

| Dataset flag | Images | Expected files |
|---|---:|---|
| `kodak` | 24 | `kodim01.png` through `kodim24.png` or numbered files `01.png` through `24.png` |
| `tecnick` | 100 | `RGB_OR_1200x1200_001.png` through `RGB_OR_1200x1200_100.png` |
| `div2k` | 100 | DIV2K validation, `0801.png` through `0900.png` |
| `clic` | 41 | CLIC 2020 Professional validation, sorted by filename |

For a single benchmark image, `--index` can supply its original 1-based position. Use `--dataset custom` for your own images. The three PNGs in `assets/` are reconstructed outputs. Use the original Tecnick images as inputs.

**Figures 3 and 4 · matched VQ.** Run the Tecnick sweep with one AWGN draw per image and SNR. The second command selects images 021, 051 and 090 and compares their reconstructed RGB pixels with the examples above.

```bash
python validate.py --weights weights/asymvq_matched_f4.safetensors --input data/tecnick --dataset tecnick --snr 0 5 10 15 20 --summary outputs/matched.csv
python validate.py --weights weights/asymvq_matched_f4.safetensors --input data/tecnick --dataset tecnick --check-examples --psnr-only
```

**Figure 5 · SNR sweep.** The system models average five channel draws per image, then weight each image equally. Repeat with the corresponding input folder and dataset flag for each benchmark.

```bash
python validate.py --weights weights/asymvq_f8.safetensors --input data/kodak --dataset kodak --channel both --snr 0 5 10 15 20 --summary outputs/kodak_f8.csv
```

**Figure 6 · rate sweep.** Run the three system checkpoints at 10 dB. Each CSV contains the mean RGB PSNR, AlexNet-LPIPS and DISTS for each channel, along with the number of complex channel uses.

```bash
python validate.py --weights weights/asymvq_f16.safetensors --input data/kodak --dataset kodak --channel both --snr 10 --summary outputs/kodak_f16_10.csv
python validate.py --weights weights/asymvq_f8.safetensors --input data/kodak --dataset kodak --channel both --snr 10 --summary outputs/kodak_f8_10.csv
python validate.py --weights weights/asymvq_f4.safetensors --input data/kodak --dataset kodak --channel both --snr 10 --summary outputs/kodak_f4_10.csv
```

### Evaluation protocol

- The transmitter uses fixed checkpoint-specific power calibration. Block Rayleigh draws one complex gain per image and repeat. The receiver equalizes with the known gain. [channel.py](channel.py) defines the seeds and noise draws.
- All metrics use 8-bit RGB reconstructions. The matched comparison truncates to 8 bits and the system sweeps round to the nearest integer. PSNR uses RGB mean squared error, LPIPS uses inputs in [−1, 1] and DISTS uses [0, 1].
- For pixel-level checks, use the reference CUDA setup below. The matched protocol draws noise on the compute device, so CPU and CUDA produce different noise samples. The system protocols draw noise on the CPU.
- The evaluator covers the four released AsymVQ-JSCC checkpoints. Comparisons with other methods and BD-rate calculations also require the corresponding baseline results.

## Evaluation environment

| Component | Reference setup |
|---|---|
| Inference hardware | NVIDIA GeForce RTX 4090 · FP32 · batch size 1 |
| Runtime | Python 3.13.9 · PyTorch 2.12.0+cu132 · torchvision 0.27.0+cu132 |
| Image and tensor libraries | NumPy 2.3.5 · Pillow 12.0.0 · safetensors 0.8.0 |
| Perceptual metrics | lpips 0.1.4 (AlexNet, v0.1) · DISTS-pytorch 0.1 |

## Image credits

The three reconstructions adapt photographs © Nicola Asuni from [TESTIMAGES](https://testimages.org/), [1200-pixel SAMPLING archive](https://sourceforge.net/projects/testimages/files/OLD/). We center-cropped images 051, 090 and 021 and reconstructed them with AsymVQ-JSCC. These three adaptations are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The image license applies only to the three reconstructions.
