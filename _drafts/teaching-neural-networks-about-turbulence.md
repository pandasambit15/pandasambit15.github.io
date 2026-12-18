---
layout: post
title: Why I'm teaching neural networks about turbulence
description: A short introduction to my PhD research on physics-guided machine learning for subgrid-scale turbulence
tags: turbulence machine-learning les
categories: research
related_posts: false
---

<!--
  DRAFT. Files in _drafts/ are not published.
  To publish: edit the text, then move this file to _posts/ and rename it with a date,
  e.g. _posts/2027-01-10-teaching-neural-networks-about-turbulence.md
-->

Weather and climate models cannot resolve every swirl of air. Even a large-eddy simulation (LES) with grid boxes a few tens of metres across leaves the smallest turbulent motions unresolved, and their effect on the flow has to be represented by a **subgrid-scale (SGS) parameterization**.

## The closure problem

The workhorse SGS scheme in the Met Office NERC Cloud Model (MONC) is the Smagorinsky–Lilly closure. It models the unresolved stresses with an eddy viscosity built from the resolved strain rate:

$$
\nu_t = (C_s \Delta)^2 \, |\bar{S}|, \qquad |\bar{S}| = \sqrt{2\,\bar{S}_{ij}\bar{S}_{ij}}
$$

where $$\Delta$$ is the grid scale and $$C_s$$ is a constant, with stability corrections that depend on the Richardson number. It is cheap and robust, but a single constant cannot capture how turbulence actually behaves across regimes. Dynamic schemes do better, but they cost several times more to run.

## Why not just train a bigger network?

A neural network can learn the SGS terms from high-resolution data. The catch is that a network trained only to minimise error can be accurate offline yet unphysical: it can violate constraints the real closure respects, or behave badly once it runs inside the model.

## Physics as extra tasks

My approach is **physics-guided multi-task learning**. Alongside the SGS terms, the network also predicts physically meaningful auxiliary quantities, so the shared representation is pushed towards the physics of the flow. I compare this with conditioning the architecture directly on flow physics, and with several other ways of building physics in.

## What we found so far

Across 54 configurations of architectures, task-weighting schemes and atmospheric regimes, physics-guided multi-task learning raised emulation skill from R² = 0.36 for a CNN baseline to R² = 0.86, validated on more than 130 million samples. The details are in our [PASC 2026](https://doi.org/10.1145/3815572.3815750) and [IJCNN 2026](https://centaur.reading.ac.uk/129190/) papers.

## What's next

Offline skill is only half the story. I am now coupling these closures **online** into MONC through FTorch, so they run inside the Fortran model as it simulates. Next, I want to open the black box and find out what the networks have actually learned about turbulence.

More soon.
