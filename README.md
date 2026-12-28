# Symmetrix-XL-SOG

High-throughput C++/Kokkos **Symmetrix-XL** execution of equivariant MACE models
coupled with **[SOG 2.0](https://github.com/Johnsonjz/sog)** real-space
sum-of-Gaussians long-range electrostatics (`symmetrix.sog`:
`export_mace_sog_bundle`, `SymmetrixSOGEvaluator`, `SymmetrixSOGCalculator`,
and `SymmetrixSOGLAMMPSDriver`).

While upstream Symmetrix-XL supports short-range MACE (MH-0 / MH-1), `MACE-POLAR-1`,
and single-Gaussian ASE-only `MACELES` (no LAMMPS support), **Symmetrix-XL-SOG**
brings multi-Gaussian **SOG 2.0** (`sogkspace::latent_charge_sum`, `midtown`
CubeS₂ / `quads` / `bspline`, `ad`/`ik` forces) onto Symmetrix-XL's fastest SM90
`staged` CUDA pipeline and unlocks **real LAMMPS NVE/NVT/NPT MD** on prebuilt
wheels with zero C++ recompilation.

> **Single-Training & Weight Sharing with [`mace-sog`](https://github.com/Johnsonjz/mace-sog):**
> We train **only one** converged `MACE-OMAT-0-medium + SOG 2.0` model per
> dataset (`LinearReadoutBlock` + `NonLinearReadoutBlock(64x0e)`, +0.09%
> parameters) and export it via `export_mace_sog_bundle(..., species=...)` into
> a compact format-4 Symmetrix-XL bundle (`mace_sr.json`, `mace_q.json`,
> `sog_kernel.json`). Both `mace-sog` and `symmetrix-xl-sog` share the **exact
> same converged weights** (verified parity on `mace-omat-0-medium`: FP64
> `ΔE = 3.41e-08 eV`, `max|ΔF| = 1.31e-06 eV/Å`, `max|Δσ| = 2.52e-08 eV/Å³`;
> FP32 `staged` `ΔE = 4.68e-07 eV`; triclinic central FD force error
> `2.96e-08 eV/Å`, stress error `1.71e-11 eV/Å³`).

## Architecture: Route 1 (Zero-Recompile) & Route 2 (Native C++ 1F+1B)

- **Route 1 (`symmetrix.sog`, active on prebuilt wheels)**: exports `mace_sr.json`
  and `mace_q.json` (preserving `sog_output_scale` in `atomic_inter_scale`),
  computes exact charge-response forces and full 3×3 periodic virials on the
  native Kokkos device via shifted nonnegative node weights
  $w_i^+ = \mathrm{dq}_i + c \ge 1$ ($c = -\min_i \mathrm{dq}_i + 1$) through
  `_set_alchemical_weights`:
  $$F_{\text{resp}} = F_q(w^+) - c\,F_q(1), \qquad W_{\text{resp}} = W_q(w^+) - c\,W_q(1)$$
  and wraps the evaluator in `SymmetrixSOGLAMMPSDriver` (`fix external pf/callback`,
  `units metal`) for NVE/NVT/NPT LAMMPS production runs.
- **Route 2 (native C++ 1F+1B projection)**: folding `sog_readouts` +
  `sogkspace::latent_charge_sum` inside `MACEKokkos` (mirroring
  `mace_les_kokkos.{hpp,cpp}`) eliminates the two extra Kokkos passes, reducing
  the long-range overhead to just the standalone `sogkspace` op (`0.23–0.27 ms/step`).

## Converged Benchmark Results (`MACE-OMAT-0-medium` Shared Weights)

### Held-out Test Accuracy (Shared with `mace-sog`)

| Dataset | Model | Params | E MAE (meV/at) | E RMSE (meV/at) | F MAE (meV/Å) | F RMSE (meV/Å) | S MAE (GPa) | V RMSE (meV/at) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **H2O-SCAN0** *(E+F)* | `mace-omat-0-medium` (SR) | 9.06M | **0.140** | **0.175** | 26.05 | 44.06 | — | — |
| **H2O-SCAN0** *(E+F)* | **`Symmetrix-XL-SOG`** | 9.07M | 0.151 | 0.187 | **25.89 (-0.6%)** | **43.96 (-0.2%)** | — | — |
| **LGPS-PBE** *(all)* | `mace-omat-0-medium` (SR) | 9.06M | 0.285 | 0.439 | 16.53 | 23.25 | 0.0380 | 5.866 |
| **LGPS-PBE** *(all)* | **`Symmetrix-XL-SOG`** | 9.07M | **0.236 (-17.3%)** | **0.374 (-14.7%)** | **13.43 (-18.8%)** | **19.16 (-17.6%)** | **0.0351 (-7.6%)** | **5.423 (-7.6%)** |
| **LGPS-PBE** *(400-atom)* | `mace-omat-0-medium` (SR) | 9.06M | 0.219 | 0.283 | 17.15 | 23.85 | 0.0364 | 5.434 |
| **LGPS-PBE** *(400-atom)* | **`Symmetrix-XL-SOG`** | 9.07M | **0.160 (-27.0%)** | **0.197 (-30.6%)** | **13.83 (-19.3%)** | **19.52 (-18.1%)** | **0.0335 (-7.8%)** | **5.016 (-7.7%)** |
| **LGPS-PBEsol** *(all)* | `mace-omat-0-medium` (SR) | 9.06M | 0.250 | 0.370 | 18.01 | 25.57 | 0.0329 | 4.894 |
| **LGPS-PBEsol** *(all)* | **`Symmetrix-XL-SOG`** | 9.07M | **0.224 (-10.3%)** | **0.332 (-10.1%)** | **14.92 (-17.1%)** | **21.31 (-16.6%)** | **0.0324 (-1.7%)** | **4.779 (-2.4%)** |

### MD Speed & Overhead (1× NVIDIA H20 SM90, FP32 `staged`)

| System (`dt`) | Symmetrix-XL SR (ms/step) | Route 1 `Symmetrix-XL-SOG` (ms/step) | Route 2 Native 1F+1B Floor *(SR + `sogkspace` op)* | LAMMPS NVE SR → SOG (ms/step) | Speedup vs PyTorch `MACE-SOG` (Direct / LAMMPS NVE) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **H2O 192** (0.5 fs) | 0.824 | 3.640 | **1.065 (+29.3%)** *(op=0.241 ms)* | 7.20 → 15.86 | **5.3×** / **4.1×** |
| **H2O 1,536** (0.5 fs) | 2.284 | 9.299 | **2.516 (+10.2%)** *(op=0.232 ms)* | 6.77 → 17.72 | **15.0×** / **24.6×** |
| **LGPS 400** (1.0 fs) | 0.865 | 3.711 | **1.136 (+31.3%)** *(op=0.271 ms)* | 2.90 → 7.02 | **6.6×** / **10.0×** |
| **LGPS 3,200** (1.0 fs) | 2.867 | 11.014 | **3.133 (+9.3%)** *(op=0.266 ms)* | 5.51 → 15.03 | **16.5×** / **34.7×** |

## Quick Start

```bash
# Container overlayfs note for NVRTC JIT publication:
export SYMMETRIX_JIT_CACHE=/tmp/symmetrix_jit_cache
export SYMMETRIX_JIT_PUBLISH=lock-fallback

# Export a converged MACE-SOG checkpoint & evaluate on Kokkos CUDA SM90
python3 -c '
import torch
from symmetrix.sog import export_mace_sog_bundle, SymmetrixSOGCalculator
m = torch.load("best_model.pt", map_location="cpu", weights_only=False)
export_mace_sog_bundle(m, "bundle_lgps", species=["Li", "Ge", "P", "S"])
calc = SymmetrixSOGCalculator("bundle_lgps", dtype="float32", execution_pipeline="staged")
'

# Run integration test (FP64/FP32 staged parity + triclinic central FD)
pytest tests/test_symmetrix_sog.py -q
```

See [`examples/train_and_export_symmetrix_sog.py`](examples/train_and_export_symmetrix_sog.py)
and [`examples/bench_symmetrix_sog_md.py`](examples/bench_symmetrix_sog_md.py).

## References

```bibtex
@article{ji2025sognet,
  author  = {Ji, Yajie and Liang, Jiuyang and Xu, Zhenli},
  title   = {Machine-learning interatomic potentials for long-range systems},
  journal = {Phys. Rev. Lett.},
  volume  = {135},
  number  = {17},
  pages   = {178001},
  year    = {2025},
  doi     = {10.1103/ssp9-7s81},
}

@article{ji2026sognet,
  author  = {Ji, Yajie and Liang, Jiuyang and Xu, Zhenli},
  title   = {Accurate learning of long-range interatomic potentials by coupling
             {C}artesian atomic cluster expansion and sum-of-{G}aussians neural
             networks},
  journal = {J. Chem. Phys.},
  volume  = {164},
  number  = {2},
  pages   = {024109},
  year    = {2026},
  doi     = {10.1063/5.0303312},
}

@misc{fu2026symmetrix_xl,
  author        = {Fu, L. and Feng, Z. and Li, Y. and Du, H. and He, X. and
                   Wu, J. and Bao, K. and Zhang, Y. and Deng, Z. and Lu, Z. and
                   Zhu, B.},
  title         = {Train for Accuracy, Execute at Scale: Architecture-Preserving
                   Inference for Equivariant Atomistic Foundation Models},
  year          = {2026},
  eprint        = {2610.01036},
  archivePrefix = {arXiv},
  url           = {https://github.com/bonan-group/symmetrix-xl},
}

@inproceedings{mace,
  author    = {Batatia, Ilyes and Kov\'acs, D\'avid P\'eter and Simm, Gregor N.
               C. and Ortner, Christoph and Cs\'anyi, G\'abor},
  title     = {{MACE}: Higher order equivariant message passing neural networks
               for fast and accurate force fields},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {35},
  pages     = {11423--11436},
  year      = {2022},
}

@article{trott2022kokkos,
  author  = {Trott, Christian R. and Lebrun-Grandi\'e, Damien and Arndt, Daniel
             and Ciesko, Jan and Dang, Vinh and Ellingwood, Nathan and
             Gayatri, Rahulkumar and Harvey, Evan and Hollman, Daisy S. and
             Ibanez, Dan and others},
  title   = {Kokkos 3: Programming model extensions for the exascale era},
  journal = {IEEE Trans. Parallel Distrib. Syst.},
  volume  = {33},
  number  = {4},
  pages   = {805--817},
  year    = {2022},
  doi     = {10.1109/TPDS.2021.3097283},
}

@article{zhang2021scan0,
  author  = {Zhang, Chunyi and Tang, Fujie and Chen, Mohan and Xu, Jianhang and
             Zhang, Linfeng and Qiu, Diana Y. and Perdew, John P. and
             Klein, Michael L. and Wu, Xifan},
  title   = {Modeling liquid water by climbing up {J}acob's ladder in density
             functional theory facilitated by using deep neural network potentials},
  journal = {J. Phys. Chem. B},
  volume  = {125},
  number  = {41},
  pages   = {11444--11456},
  year    = {2021},
  doi     = {10.1021/acs.jpcb.1c03884},
}

@article{huang2021lgps,
  author  = {Huang, Jianxing and Zhang, Linfeng and Wang, Han and Zhao, Jinbao and
             Cheng, Jun and E, Weinan},
  title   = {Deep potential generation scheme and simulation protocol for the
             {Li$_{10}$GeP$_2$S$_{12}$}-type superionic conductors},
  journal = {J. Chem. Phys.},
  volume  = {154},
  number  = {9},
  pages   = {094703},
  year    = {2021},
  doi     = {10.1063/5.0041849},
}

@article{lammps,
  author  = {Thompson, Aidan P. and Aktulga, H. Metin and Berger, Richard and
             Bolintineanu, Dan S. and Brown, W. Michael and Crozier, Paul S.
             and in 't Veld, Pieter J. and Kohlmeyer, Axel and Moore, Stan G.
             and Nguyen, Trung Dac and others},
  title   = {{LAMMPS}---a flexible simulation tool for particle-based materials
             modeling at the atomic, meso, and continuum scales},
  journal = {Comput. Phys. Commun.},
  volume  = {271},
  pages   = {108171},
  year    = {2022},
  doi     = {10.1016/j.cpc.2021.108171},
}
```
