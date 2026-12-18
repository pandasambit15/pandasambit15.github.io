---
layout: page
title: NeuralSURF
description: Physics-guided machine learning for solar-wind forecasting (FDL BenchLab tournament entry)
img: assets/img/projects/neuralsurf.jpg
importance: 1
category: side-projects
---

**NeuralSURF** is my AI/ML-focused University of Reading entry to the **FDL BenchLab Solar Wind Prediction AI Tournament**, run by FDL.ai with CU Boulder's SWx-TREC and Queen Mary University of London.

**Task.** Forecast the ambient solar-wind speed 72 hours ahead at hourly resolution, scored against in-situ ACE observations at L1. Entries run in an operational format: a frozen Docker container makes a stateless, CPU-only forecast every six hours and fetches its own live heliophysics data.

**Approach.** A neural correction layer on top of a physics model. NeuralSURF learns to correct the SURF-hydro forecast from Reading's space-physics group, trained on SURF-hydro's 12-year retrospective archive against OMNI/ACE observations. Inputs include recent near-Earth solar wind, the interplanetary magnetic field, density and temperature history, and CME features from NASA DONKI.

**Method.** I benchmarked LightGBM, MLP, 1D-CNN, LSTM and DeepONet (neural operator) models under strict walk-forward, expanding-window cross-validation, and derived a closed-form sample weighting that matches the tournament's evaluation metric.

The code is private for now; access can be granted for review on request.
