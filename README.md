# DST-AD: Dual-Stream Spatio-Temporal Representation Learning for Anomaly Detection in Dynamic Graphs

[![Conference](https://img.shields.io/badge/ICME-2026-brightgreen)](https://2026.ieeeicme.org/)
[![Status](https://img.shields.io/badge/Status-Accepted-blue)](https://2026.ieeeicme.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)

---

> ### 📢 **Official Algorithmic Pseudocode Release (Accepted at ICME 2026)**
>
> This repository provides the official algorithm-level pseudocode release for **DST-AD**, as presented at **ICME 2026**.
>
> Since we are continuing follow-up research based on DST-AD, the complete executable implementation is not publicly released at this stage. Instead, this repository provides the main algorithmic framework, including the temporal stream, spatial stream, dynamic memory update, time-constrained random walk encoding, hybrid spatial representation, and dual-stream anomaly scoring procedure.
>
> The released files are intended to help readers understand the core methodology of DST-AD, rather than to serve as a one-click reproducible codebase.
>
> If you need access to the complete implementation for academic research or reproduction purposes, please contact us via institutional email at **lemon12138@qfnu.edu.cn** or personal email at **lemon10182020@163.com**. We will provide the corresponding code upon reasonable request.
>
> **Credits & Adaptations:**
> * Our core data loading and neighbor sampling infrastructure is adapted from [SLADE](https://github.com/jhsk777/SLADE).
> * Our evolutionary pattern modeling is inspired by the [MHisCL](https://github.com/Yun-Fu/MHisCL) framework.
>
> The algorithmic design of the Adaptive Log-Linear ODE and Hybrid Spatial Encoder is described in the released pseudocode files.

---

### 📜 **Abstract**

DST-AD is a self-supervised representation learning framework designed for anomaly detection in continuous-time dynamic graphs. To address the limitations of existing methods that often couple spatio-temporal features—thereby obscuring the distinct properties of different anomaly types—this project introduces an architectural decoupling mechanism:

* **⏳ Temporal Stream**: Utilizes Variational Neural ODEs to capture continuous evolutionary trajectories and the inherent uncertainty of node behaviors over time.
* **🌐 Spatial Stream**: Constructs multi-scale topological representations by fusing Local Temporal Attention with Global Time-Constrained Random Walks.
* **🎯 Detection Mechanism**: Identifies anomalies by measuring the cross-view inconsistency between temporal predictions and actual spatial observations.

---

### 📂 **Project Overview**

This repository provides an algorithmic pseudocode version of DST-AD. It focuses on the main methodological components rather than engineering-level reproducibility.

* **Core Algorithm**: The released pseudocode describes the temporal stream, spatial stream, memory update mechanism, time-constrained random walk encoding, hybrid spatial fusion, and anomaly scoring workflow.
* **Implementation Scope**: Dataset preprocessing scripts, dataset-specific hyperparameter configurations, training logs, checkpoints, and one-click reproduction scripts are not included in this public release.
* **Full Implementation Access**: For the complete executable implementation or additional reproduction details, please contact the authors by email.

---

### ⚙️ **Implementation Note on Time Encoding**

In Eq. (3) of the paper, the time encoding function is formulated as:

$$
\Phi(\Delta t)_p =
\begin{cases}
\omega_p \Delta t + b_p, & p = 1, \\\\
\cos(\omega_p \Delta t + b_p), & 1 < p \le d,
\end{cases}
$$

where $\omega_p$ and $b_p$ denote the frequency and phase parameters, respectively.

In our experimental implementation, we adopt a fixed multi-scale cosine time encoding, where the frequency bases are initialized with exponentially decayed scales and kept frozen during training. This fixed configuration corresponds to the reported experimental setting and provides more stable training behavior on the evaluated dynamic graph anomaly detection datasets.

For transparency and further study, the learnable time encoding formulation in Eq. (3) can be used as an optional variant for ablation analysis. To reproduce the reported results, the default fixed time encoding configuration is recommended.

---

### 🧩 **Additional Notes on Reproducibility**

DST-AD is a self-supervised dynamic graph anomaly detection framework. The self-supervised training loss and the final anomaly detection AUC may not always improve monotonically at the same time, because the training objectives do not directly optimize anomaly labels.

The reported results in the paper are obtained using dataset-specific hyperparameter configurations. This is common in dynamic graph anomaly detection, since different datasets may have different temporal densities, interaction patterns, graph structures, and anomaly distributions.

When using the default configuration without additional dataset-level tuning, DST-AD may not always reproduce the best reported score on every dataset. Nevertheless, it still retains competitive performance and demonstrates the effectiveness of dual-stream spatio-temporal representation learning.

For more details about training stability and conflict-aware optimization, please refer to [REPRODUCIBILITY_NOTES.md](REPRODUCIBILITY_NOTES.md).

---

### 🤝 **Acknowledgements**

The infrastructure of this repository refers to and adapts the following research works:

* **MHisCL**: [https://github.com/Yun-Fu/MHisCL](https://github.com/Yun-Fu/MHisCL)  
  Evolutionary pattern modeling in our framework is inspired by this work.

* **SLADE**: [https://github.com/jhsk777/SLADE](https://github.com/jhsk777/SLADE)  
  Our data loading and neighbor sampling strategies are adapted from this repository.

---

### 📝 **Citation**

If you find this work useful for your research, please consider citing our paper:

```bibtex
@inproceedings{dst_ad_icme2026,
  title={DST-AD: Dual-Stream Spatio-Temporal Representation Learning for Anomaly Detection in Dynamic Graphs},
  author={Dai, Lin and et al.},
  booktitle={Proceedings of the IEEE International Conference on Multimedia and Expo (ICME)},
  year={2026}
}
```
