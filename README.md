# Robustness Analysis of Cascaded Group Attention (CGA) in EfficientViT

**Author:** Abhi Ram Reddy Pasam  
**Affiliation:** Indian Institute of Science (IISc), B.Tech Mathematics and Computing  
**Project Category:** Computer Vision / Robustness / Ablation Study

---

## 🔬 Project Overview
This repository contains the official ablation study for **Direction 1** of our AIML research project. We investigate the intrinsic contribution of the **Cascaded Group Attention (CGA)** mechanism to the Out-of-Distribution (OOD) robustness of the EfficientViT architecture.

### The "Diversity Paradox"
Our research disproved the common hypothesis that CGA improves robustness by enforcing head diversity. Through quantitative analysis and Grad-CAM interpretability, we discovered that while standard MHSA exhibits higher head diversity, it lacks **Spatial Coherence**. CGA's robustness stems from its ability to mathematically anchor attention heads, preventing them from scattering under image corruptions.

---

## 🚀 The Surgery-Recovery Pipeline
To ensure a fair comparison between architectural variants, we utilized a **Surgery-Recovery** methodology rather than zero-shot evaluation:

1.  **Weight Surgery**: Using custom scripts to preserve 489 pretrained CNN tensors while re-initializing divergent attention layers to maintain tensor shape compatibility.
2.  **Recovery Fine-Tuning**: Training the ablated variants on a subset of ImageNet-1K to allow the newly initialized attention weights to align with the frozen backbone.
3.  **Robustness Evaluation**: Benchmarking performance across distribution shifts.

---

## 📊 Quantitative Results

We evaluate robustness using the **Relative Accuracy Drop** ($\Delta_{rel}$):
$$\Delta_{rel} = \frac{acc_{clean} - acc_{robust}}{acc_{clean}}$$

| Variant | Clean Acc | IN-A (Adv) | IN-R (Ren) | IN-C (Blur) | Mean Similarity ($\overline{sim}$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Standard (CGA)** | 79.10% | **5.29%** | **36.56%** | **35.21%** | 0.5989 |
| **MHSA (Recovered)** | 71.63% | 4.85% | 35.76% | 30.93% | **0.5438 (Higher Diversity)** |
| **Reduced (Recovered)**| 65.84% | 2.73% | 28.70% | 22.89% | 0.6248 |

### Key Discovery
Despite having **higher diversity** (lower similarity scores), the MHSA variant suffered a **4.3% absolute drop** in robustness compared to CGA, proving that **Coherence > Diversity** for surviving image corruptions.

---

## 🖼️ Interpretability (Grad-CAM)
![Attention Comparison](attention_gradcam_comparison.png)
*Visual proof: Standard CGA (left) maintains a tight spatial anchor on the primary object, while the "diverse" MHSA variant (middle) bleeds attention into background noise.*

---

## 📂 Repository Structure

| File | Description |
| :--- | :--- |
| `surgery_mhsa.py` | Removes cascade logic and splices weights for the MHSA variant. |
| `surgery_reduced_group.py` | Architecture surgery for the 2-head capacity ablation. |
| `train_surgery_recovery.py` | Recovery training loop with AMP and dataset splitting logic. |
| `eval_direction1_master.py` | Master evaluation engine for ImageNet-A/R/C benchmarks. |
| `visualize_gradcam.py` | Generates Class Activation Maps to visualize spatial focus. |

---

## 🛠️ Usage

### 1. Installation
```bash
git clone [https://github.com/yourusername/EfficientViT-Robustness.git](https://github.com/yourusername/EfficientViT-Robustness.git)
cd EfficientViT-Robustness
pip install -r requirements.txt

