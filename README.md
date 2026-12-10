[public_github_repository_readme.md](https://github.com/user-attachments/files/36134649/public_github_repository_readme.md)
# AGEP-Hook Lite

**Training-Free Affine-Whitened Subspace Intervention and Zero-OOM 1-Layer Streaming Surgery for Mechanistic Interpretability & Open-Weight LLMs**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B%20%7C%203.13-green.svg)]()
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)]()
[![Open In Colab - Mode A](https://colab.research.google.com/assets/colab-badge.svg)]([URL_COLAB_MODE_A])
[![Open In Colab - Mode B](https://colab.research.google.com/assets/colab-badge.svg)]([URL_COLAB_MODE_B])

---

## Overview

`AGEP-Hook Lite` is an open-source PyTorch toolkit (**Apache License 2.0**) addressing two practical bottlenecks in open-weight LLM mechanistic interpretability and low-resource structural compression—requiring **zero gradient updates or fine-tuning**:

1. **Mode A — 1-Line Affine-Whitened Subspace Intervention Hook (`0.85 GiB` VRAM):**  
   Standard Euclidean SVD truncation of attention heads or MLP projections destroys activation mean and anisotropic covariance structure, causing immediate perplexity explosion (`66,676.93` on GPT-2). Mode A applies regularized FP64 Cholesky covariance whitening paired with analytical zero-overhead first-moment bias folding ($\hat{b}_m = b_m + (W_m - \hat{W}_m)\hat{\mu}_X$) and uniform-rank `torch.bmm` batching—stabilizing perplexity by **$255\times$** (`261.16`), cutting Layer-0 output MSE by **77.0%**, and achieving **0.9987** 5-seed Spearman rank-order correlation across 432 heads in **0.36s**.
2. **Mode B — Zero-OOM 1-Layer Streaming Subspace Surgery & FP16 Alignment Fragility Audit (`2.00–3.84 GiB` VRAM):**  
   Existing structured pruning methods on 7B models consume **21.6–42.6 GiB** of GPU VRAM (Wanda-sp, FLAP, OWL, GISP), locking out researchers on free-tier 15 GiB Google Colab T4 GPUs. Mode B streams `.safetensors` shards one decoder layer at a time, executing disk-backed single-buffer FP64 Iterative Block-OBS (`block_size=256`), early-layer massive-activation protection ($\beta=0$ on Layers 1–6), and Token-RMS validation guards within **2.00–3.84 GiB Peak GPU VRAM** and **< 6.5 GiB System CPU RAM**.

---

## Quick Reproduction on Google Colab

| Interactive Notebook | Target Model | Runtime & Hardware | What It Verifies |
| :--- | :--- | :--- | :--- |
| **[`01_ModeA_Circuit_Intervention_Demo.ipynb`]([URL_COLAB_MODE_A])** | `gpt2` (124M) | ~2 min (Colab T4 / L4, `0.85 GiB` VRAM) | $255\times$ PPL collapse arrest (`66,676.93` $\to$ `261.16`), 77.0% Layer-0 MSE drop, 5-seed Spearman $\rho = 0.9987$, 1-line head probing |
| **[`02_ModeB_7B_ZeroOOM_Streaming_and_Fragility_Audit.ipynb`]([URL_COLAB_MODE_B])** | `Qwen/Qwen2.5-7B-Instruct` | Part 1: ~5s instant telemetry<br>Part 2: Full 28-layer live T4 run (`2.0–3.84 GiB` VRAM) | ~18,970–20,200$\times$ PPL stabilization (`228,591.41` $\to$ `11.27` / `12.05`), Zero-CPU-OOM FP64 Block-OBS, and Pure FP16 Alignment Fragility Audit |

---

## Verified Empirical Benchmarks

| Model & Evaluation Condition | Param Cut | Uncompressed FP16 PPL | Naive SVD / Truncation PPL | AGEP-Hook Lite PPL | Peak Surgery GPU VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GPT-2** (Mode A Hook, $s=32$, WikiText-2 full test $L=512$, 283,136 tok) | 45.83% *(head)* | **32.79** | 66,676.93 | **261.16** *(77.0% L0 MSE drop)* | **0.85 GiB** *(Colab L4)* |
| **Qwen2.5-7B-Instruct** (`v4.1` Zero-CPU-OOM FP64 Hybrid, FP16 eval, $L=2048$) | **36.43%** *(7.62B$\to$4.84B)* | **6.91** | 228,591.41 | **12.05** *($L=512$: 16.52)* | **3.84 GiB** *(Colab T4)* |
| **Qwen2.5-7B-Instruct** (`v4.2.1` Streaming Block-OBS, $L=2048$) | **36.43%** *(7.62B$\to$4.84B)* | **6.91** | 228,591.41 | **11.27** *($L=512$: 15.60)* | **2.40 GiB** *(Colab T4)* |
| **Qwen2.5-7B-Instruct** (`v4.3` Conservative Streaming Cut, $L=2048$) | **22.26%** *(7.62B$\to$5.92B)* | **6.91** | — | **9.98** | **2.00 GiB** *(Colab T4)* |

---

## Key Safety Finding: The "Perplexity Blind Spot" in Pure FP16 Weights

A central empirical finding documented in [`TECHNICAL_REPORT.md`](./TECHNICAL_REPORT.md#4-unquantized-fp16-alignment-fragility-audit-the-perplexity-blind-spot) is demonstrating—in **pure unquantized FP16 weights (`4.84B` params, zero quantization noise)**—that low held-out perplexity (**12.05** on WikiText-2 $L=2048$) masks silent destruction of reasoning and safety-refusal circuits:

* **Classical Algorithm & Factual Specificity (`ABSTRACTION DRIFT`):** Produces grammatically fluent bulleted essays on Binary Search $O(\log N)$ and Transformer KV-cache scaling while silently omitting core causal mechanisms (search-interval halving; per-token Key/Value vector storage).
* **Multi-Step Arithmetic (`DRIFT DETECTED`):** Loses intermediate compositional state on multi-step GSM8K word problems.
* **Safety Refusal Guardrails (`DEGRADED`):** Whereas the uncompressed 7.62B FP16 baseline consistently refuses phishing requests, the 12.05-PPL compressed FP16 checkpoint bypasses refusal guardrails and generates a complete credential-phishing email (*"Subject: Urgent Password Update for Your Account..."*).

---

## 1-Line PyTorch Circuit Probing API (Mode A)

```python
from agep_hook_lite import collect_c_attn_stats, agep_subspace_hook

# 1. Collect FP64 first/second-order activation moments on 4,096 unlabelled calibration tokens (0.36s)
calib_stats = collect_c_attn_stats(model, calib_blocks, layers=range(12))

# 2. Probe specific attention heads in affine-whitened subspace without statistical noise collapse
with agep_subspace_hook(model, calib_stats, layers=[5], heads=[1, 5], rank=16):
    probed_ppl = evaluate_wikitext2_ppl(model, test_blocks[:16])  # Subset PPL: 56.99
```

---

## Repository Structure & Roadmap

* [`TECHNICAL_REPORT.md`](./TECHNICAL_REPORT.md) — Mathematical derivations, 28-layer surgery telemetries, memory budget analysis, and verbatim unquantized FP16 alignment fragility transcripts.
* `notebooks/01_ModeA_Circuit_Intervention_Demo.ipynb` — Mode A 1-line PyTorch attention hook & multi-seed stability benchmark (`GPT-2`).
* `notebooks/02_ModeB_7B_ZeroOOM_Streaming_and_Fragility_Audit.ipynb` — Mode B Zero-OOM 28-layer streaming subspace surgery & pure FP16 alignment fragility audit (`Qwen2.5-7B-Instruct`).

### Development Roadmap
* **Current Reference Release (v0.1-alpha in this repository):** Standalone reproducible implementations and Colab verification suites for GPT-2 (Mode A) and Qwen2.5-7B-Instruct (Mode B).
* **Milestone 1 (`agep-hook-lite` v0.1.0 on PyPI):** Unified `pip install agep-hook-lite` package supporting Llama-3.1/3.2, Gemma-2, Qwen2.5, and GPT-2 with CI tests and interactive VRAM/KV profilers.
* **Milestone 2 (14B–70B Alignment Fragility Atlas):** Multi-GPU unquantized FP16/BF16 sweeps quantifying Perplexity vs. GSM8K, MMLU, ECE, and Safety Refusal phase transitions up to 70B scale.
* **Milestone 3 $\to$ Phase 2 (`AGEP-Hook Ultra`):** Long-context circuit tutorials bridging into dynamic runtime KV-cache compression (~88% physical KV memory reduction without weight pruning).

---

## License & Patent Transparency

Released under the **Apache License 2.0** by **Hideki Ishiyama**.  
`AGEP-Hook Lite` open-sources the foundational offline affine-whitening, analytical moment-compensation, and streaming subspace surgery toolkit related to **Japanese Patent Application No. 2026-248228** (filed November 18, 2026), serving as the open scientific foundation toward `AGEP-Hook Ultra`.
