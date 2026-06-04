# VariableCAPTCHA-KAN (VL-KAN)

**Variable-Length CAPTCHA Recognition using Kolmogorov–Arnold Networks for Security Vulnerability Assessment.**

This repository contains the official PyTorch implementation of VL-KAN. Unlike traditional OCR baselines that rely on rigid MLPs, VL-KAN utilizes **learnable B-spline activations on computational edges** (Kolmogorov-Arnold Networks) to smoothly invert the extreme geometric distortions found in modern bot-mitigation challenges.

## 1. Environment Setup

Clone the repository and install the locked dependencies using Conda:

```bash
git clone [https://github.com/anonymous/vl-kan.git](https://github.com/anonymous/vl-kan.git)
cd vl-kan
conda env create -f environment.yml
conda activate vl_kan_env