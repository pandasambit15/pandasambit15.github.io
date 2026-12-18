---
layout: page
title: Physics-guided ML for atmospheric turbulence
description: Neural subgrid-scale closures for large-eddy simulation in the Met Office NERC Cloud Model (PhD)
img: assets/img/projects/sgs_turbulence.jpg
importance: 1
category: research
related_publications: true
---

**The problem.** Large-eddy simulation (LES) resolves the energy-containing eddies of a turbulent flow and leaves the smallest motions to a subgrid-scale (SGS) parameterization. Dynamic SGS schemes are more faithful to the physics, but they cost several times more to run than static ones such as the Smagorinsky–Lilly closure used in the Met Office NERC Cloud Model (MONC). My PhD asks whether a neural network can give the fidelity of a dynamic scheme at the cost of a static one, while staying physically consistent and stable inside the model.

**What I built.**

- A **physics-guided multi-task learning** framework in which the network predicts the SGS terms together with physically meaningful auxiliary targets, compared against conditioning the architecture itself on flow physics (for example, the Richardson number) {% cite panda2026pasc %}.
- A design-space comparison of **six physics-integration strategies** {% cite panda2026ijcnn %}.
- A benchmark of **54 model configurations** covering MLP, ResMLP and TabTransformer architectures, three task-weighting schemes (manual, uncertainty weighting, GradNorm/DWA) and two atmospheric regimes from MONC: radiative–convective equilibrium (RCE) and the ARM case.
- A 54-feature engineering pipeline and a suite of physical-consistency diagnostics for checking realism, robustness and generalization beyond plain error scores.
- Training and inference pipelines at scale: streaming preprocessing, distributed multi-GPU training with PyTorch DDP, and full-domain 3D inference on the JASMIN and RACC clusters.

**Results.** Physics-guided multi-task learning raised offline emulation skill from **R² = 0.36** (CNN baseline) to **R² = 0.86**, validated on more than **130 million samples** drawn from over **50 TB** of LES output.

**Now.** I am coupling the neural closures **online** into MONC through FTorch, so that they run inside the Fortran model during a simulation, and I am planning follow-up work on explainability (SHAP, LRP, CKA and probing classifiers) to understand what the networks learn.

**Code.** [pasc26-sgs-ml](https://github.com/pandasambit15/pasc26-sgs-ml) · [mtl-ml-sgs-ieee-wcci-ijcnn2026](https://github.com/pandasambit15/mtl-ml-sgs-ieee-wcci-ijcnn2026)

**Supervisors.** Todd R. Jones, Muhammad Shahzad (University of Reading), Bryan N. Lawrence (NCAS) and Anna-Louise Ellis (Met Office).
