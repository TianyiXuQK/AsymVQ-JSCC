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
  <a href="#evaluation-environment">Environment</a>
</p>

**Discrete transmission, continuous reconstruction.** AsymVQ-JSCC connects a vector-quantized image codec to a wireless channel. The transmitter maps each selected codeword to a learned I/Q point. The receiver projects noisy I/Q observations directly into continuous features for the image decoder. At each rate, the same model handles changes in SNR and fading without SNR feedback to the transmitter.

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

Open **Releases → v1.0 → Assets** to download the FP32 inference weights in SafeTensors format. Check each download against `SHA256SUMS.txt` in the same release. For the SNR sweep in Figure 5, choose `asymvq_f8.safetensors`.

| Experiment | Complex uses per image | CBR | Checkpoint |
|---|---:|---:|---|
| System · low rate | 256 | 1/768 | `asymvq_f16.safetensors` |
| System · medium rate | 1,024 | 1/192 | `asymvq_f8.safetensors` |
| System · high rate | 4,096 | 1/48 | `asymvq_f4.safetensors` |
| Matched VQ comparison | 4,096 | 1/48 | `asymvq_matched_f4.safetensors` |

The two `f4` checkpoints share an architecture but use different training objectives. Use the matched checkpoint for Figures 3 and 4 and the three system checkpoints for Figure 6.

**Code availability.** We will release the training and evaluation code upon acceptance.

## Evaluation environment

| Component | Reference setup |
|---|---|
| Inference hardware | NVIDIA GeForce RTX 4090 · FP32 · batch size 1 |
| Runtime | Python 3.13.9 · PyTorch 2.12.0+cu132 · torchvision 0.27.0+cu132 |
| Image and tensor libraries | NumPy 2.3.5 · Pillow 12.0.0 · safetensors 0.8.0 |
| Perceptual metrics | lpips 0.1.4 (AlexNet, v0.1) · DISTS-pytorch 0.1 |

## Image credits

The three reconstructions adapt photographs © Nicola Asuni from [TESTIMAGES](https://testimages.org/), [1200-pixel SAMPLING archive](https://sourceforge.net/projects/testimages/files/OLD/). We center-cropped images 051, 090 and 021 and reconstructed them with AsymVQ-JSCC. These three adaptations are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The image license applies only to the three reconstructions.
