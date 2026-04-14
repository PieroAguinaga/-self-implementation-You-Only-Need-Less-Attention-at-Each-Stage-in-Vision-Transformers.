# LaViT — Less-Attention Vision Transformer

> A from-scratch PyTorch implementation of **LaViT** (Zhang et al., 2024), a hierarchical Vision Transformer that reduces the quadratic cost of self-attention by reusing previously computed attention matrices instead of recalculating them at every layer.

---

## Why I Built This

Self-attention is the backbone of modern Vision Transformers — and also their biggest bottleneck. Its computational cost grows **quadratically** with the number of image tokens, making high-resolution inputs prohibitively expensive. Most approaches to this problem either prune tokens (risking loss of critical information) or design specialized sparse patterns that are hard to generalize.

Reading the LaViT paper, I found the core idea surprisingly elegant: *if attention matrices barely change between consecutive layers in deep ViTs (the "attention saturation" problem), why compute them from scratch every time?* The answer proposed by the authors is to compute full self-attention only in the first few layers of each stage, then **transform** those matrices linearly for subsequent layers — replacing an O(N²D) operation with an O(N²) one.

I implemented this paper end-to-end to:

- Deepen my understanding of how hierarchical ViTs work (PVT-style pyramid architectures)
- Translate non-trivial mathematical operations (the Θ/Ψ attention transformation, the Diagonality Preserving loss) into clean, testable PyTorch code
- Practice building modular, well-documented deep learning systems that others can read and extend

---

## What Problem Does LaViT Solve?

Standard Vision Transformers (ViT, DeiT, PVT) compute Multi-Head Self-Attention at **every layer**:

```
A_h = Softmax( Q_h · K_hᵀ / √d )   ∈ ℝᴺˣᴺ
```

This is O(N²D) per layer — for a 224×224 image with patch size 4, N = 3136 at the first stage. Doing this dozens of times per forward pass is expensive.

LaViT makes two key observations:

1. **Attention saturation**: in deep ViTs, attention maps in later layers are nearly identical to those in earlier layers (cosine similarity > 0.9). You are paying full price for almost no new information.
2. **Redundancy is exploitable**: if the attention map barely changes, a learned linear transformation of the previous map is a faithful — and far cheaper — approximation.

The solution is a two-phase architecture per stage:

| Phase | Layers | What happens |
|---|---|---|
| **Vanilla Attention (VA)** | First `L_m^VA` layers | Standard MHSA — computes Q, K, V and produces the reference attention matrix |
| **Less Attention (LA)** | Remaining layers | Skips Q·Kᵀ entirely; transforms the stored attention via Θ and Ψ |

The LA transformation (Eq. 5 of the paper):

```
A^l_m = Ψ( Θ(A^{l-1}_m)ᵀ )ᵀ
```

The double transposition is intentional: a single linear layer operates row-wise, which destroys the diagonal structure of the attention matrix. Transposing before and after Ψ preserves it.

A third component, the **Attention Residual (AR) module**, compresses the final attention map of each stage and injects it as a residual into the first VA layer of the next stage — maintaining global context across the hierarchical boundary.

---

## Architecture Overview

```
Input image (B, 3, 224, 224)
        │
   ┌────▼────┐
   │ Stage 1 │  patch_size=4 → 56×56 tokens, C=64,  heads=1  [2 VA, 0 LA]
   └────┬────┘
        │ feature map (B, 64, 56, 56)
        │ a_init → AR module → downsampled attention
   ┌────▼────┐
   │ Stage 2 │  patch_size=2 → 28×28 tokens, C=128, heads=2  [2 VA, 0 LA]
   └────┬────┘
        │ feature map (B, 128, 28, 28)
        │ a_init → AR module → downsampled attention
   ┌────▼────┐
   │ Stage 3 │  patch_size=2 → 14×14 tokens, C=320, heads=5  [0 VA, 2 LA]
   └────┬────┘
        │ feature map (B, 320, 14, 14)
        │ a_init → AR module → downsampled attention
   ┌────▼────┐
   │ Stage 4 │  patch_size=2 →  7×7 tokens,  C=512, heads=8  [0 VA, 2 LA]
   └────┬────┘
        │
   Global Avg Pool → Linear → class logits
```

---


The notebook is organized into self-contained sections:

| Section | Contents |
|---|---|
| **EmbeddingConvolutionalLayer** | Patch tokenization via strided convolution + positional embeddings |
| **VanillaAttentionLayer** | Standard MHSA block; stores and returns the attention matrix |
| **LessAttentionLayer** | Core LaViT block: Θ/Ψ attention transformation, V-only projection |
| **AttentionDownsamplingLayer** | AR module: DWConv + Conv1×1 + LayerScale for cross-stage residuals |
| **LaViTStage** | Composes one full stage (patch emb → VA layers → LA layers → AR) |
| **LaViTBackbone** | 4-stage pyramid; wires stages together with attention handoffs |
| **LaViTClassifier** | Backbone + global average pool + linear head for classification |
| **Test suite** | Shape-correctness checks for all intermediate tensors |
| **Training loop** | AdamW + cosine LR + linear warmup on CIFAR-100 |

---

## Key Implementation Details

### The Θ/Ψ Transformation

```python
# prev_attention: (B, H, N, N)
A = self.theta(prev_attention)   # row-wise linear: (B, H, N, N)
A = A.transpose(-2, -1)          # swap rows ↔ columns
A = self.psi(A)                  # row-wise linear (effectively column-wise on original)
A = F.softmax(A, dim=-1)         # normalize → valid attention distribution
```

The transposition between Θ and Ψ is the subtle but critical piece. Without it, both transforms operate purely row-wise and the diagonal dominance of the attention matrix — which encodes "each token attends most strongly to itself" — collapses. The paper proves this mathematically via the Diagonality Preserving loss.

### The AR Module

```python
# A_prev: (B, H_curr, N_curr, N_curr)
A = self.dwconv(A_prev)   # two stride-2 DWConvs → 4× spatial reduction
A = self.norm(A)
A = self.head_proj(A)     # Conv1×1: adapt head count for next stage
return A * self.layer_scale
```

Two stride-2 DWConvs are used sequentially (rather than one stride-4) because a single large stride discards intermediate spatial relationships in the attention map.

### Complexity Reduction

| Operation | Standard MHSA | LA layer |
|---|---|---|
| Attention computation | O(N²D) | O(N²) |
| QKV projection | O(3ND²) | O(ND²) — V only |
| **Reduction factor** | — | **D× on attention, 3× on projection** |

---

## Results (Paper)

LaViT-T/S/B consistently outperform their PVT, Swin, and DeiT counterparts at equal or lower FLOP budgets:

| Model | Params | FLOPs | ImageNet Top-1 |
|---|---|---|---|
| Swin-T | 28.3M | 4.5G | 81.2% |
| PVT-S | 24.5M | 3.8G | 79.8% |
| **LaViT-S** | **22.4M** | **3.3G** | **82.6%** |
| Swin-S | 49.6M | 8.7G | 83.1% |
| **LaViT-B** | **39.6M** | **6.1G** | **83.1%** |

---

## Citation

```bibtex
@article{zhang2024lavit,
  title   = {You Only Need Less Attention at Each Stage in Vision Transformers},
  author  = {Zhang, Shuoxi and Liu, Hanpeng and Lin, Stephen and He, Kun},
  journal = {arXiv preprint arXiv:2406.00427},
  year    = {2024}
}
```

Paper: [arXiv:2406.00427](https://arxiv.org/abs/2406.00427)

