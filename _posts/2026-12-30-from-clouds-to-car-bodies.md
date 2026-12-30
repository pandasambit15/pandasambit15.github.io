---
layout: post
title: "From clouds to car bodies: taking a physics-guided network to FluidsBench"
date: 2026-12-30 10:00:00+0000
description: How the multi-task design from my PhD on turbulence in a cloud model became a set of FluidsBench entries for 2D aerofoils and a 3D car-like body, and which of its ideas survived the move.
tags: machine-learning cfd benchmarks
categories: research
thumbnail: assets/img/blog/2026-12-fluidsbench/thumbnail.png
featured: true
related_posts: false
---

<div class="fn-lede">
  <p>
    In my PhD I train neural networks to stand in for the turbulence formula inside a cloud model. The design that worked best there learns a helper
    physical quantity alongside its real targets and lets the rest of the network lean on it. This autumn I wanted to know whether that idea travels
    beyond the atmosphere. FluidsBench, a new open benchmark for AI models of fluid flow, was a good place to find out: two very different flow
    problems, one scoring rule, and test sets that each entry is scored on once. This post explains the idea, how I rebuilt it for aerofoils and then
    for a 3D car-like body, and which parts survived the trip.
  </p>
</div>

<div class="fn-keynums">
  <div class="fn-kn">
    <span class="fn-kn-num">97.76</span><span class="fn-kn-lab">official AirfRANS score out of 100 (91.49 with a quarter of the data, 85.36 at unseen angles)</span>
  </div>
  <div class="fn-kn">
    <span class="fn-kn-num">+16 / +33</span><span class="fn-kn-lab">points added by a 1960s panel-method solve, on held-out aerofoils and at unseen angles</span>
  </div>
  <div class="fn-kn">
    <span class="fn-kn-num">12–31%</span><span class="fn-kn-lab">larger velocity and pressure errors once the eddy-viscosity helper task is removed</span>
  </div>
  <div class="fn-kn">
    <span class="fn-kn-num">80.38 → 86.00</span><span class="fn-kn-lab">official AhmedML score, before and after swapping in an attention trunk</span>
  </div>
  <div class="fn-kn">
    <span class="fn-kn-num">11</span><span class="fn-kn-lab">current entries across 7 splits of 2 datasets, all approved by the maintainers</span>
  </div>
  <div class="fn-kn">
    <span class="fn-kn-num">0.94 M</span><span class="fn-kn-lab">parameters per AirfRANS network; four of them trained in about 5 hours on one-seventh of a GPU</span>
  </div>
</div>

<nav class="fn-toc" aria-label="In this post">
  <span class="fn-toc-label">In this post</span>
  <a href="#benchmark">The benchmark</a>
  <a href="#idea">The idea from my PhD</a>
  <a href="#network">The network</a>
  <a href="#prior">A 1960s solver as input</a>
  <a href="#helper">The helper task</a>
  <a href="#threed">Into 3D</a>
  <a href="#scorecard">What carried over</a>
  <a href="#lessons">Five lessons</a>
  <a href="#next">Links and next steps</a>
</nav>

## <span class="fn-num">01</span> The benchmark {#benchmark}

[FluidsBench](https://fluidsbench.org) compares machine-learning surrogates for computational fluid dynamics (CFD) on public datasets, using the maintainers' own evaluation code. A surrogate takes a shape and the flow conditions and returns the flow field that a CFD solver would have produced, in seconds instead of hours. Each entry submits its predicted flow fields on the original simulation mesh, point by point. The evaluator then works out the forces and boundary-layer profiles itself and folds everything into one score out of 100: errors in the surface pressure, the wall shear stress and the flow around the body, how well drag and lift are predicted from case to case, and a set of profile diagnostics.

I entered two datasets that could hardly be more different.

<div class="fn-table-wrap">
<table class="fn-table fn-table-left">
  <thead>
    <tr>
      <th>Dataset</th>
      <th>What it holds</th>
      <th>Splits entered (training simulations)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>AirfRANS</strong> (Bonnet et al., 2022)</td>
      <td>1,000 two-dimensional steady RANS simulations of NACA aerofoils, at Reynolds numbers of 2–6 million and angles of attack from −5° to 15°</td>
      <td>Full (800), Scarce (200), angle-of-attack extrapolation (804, tested at angles outside the training range)</td>
    </tr>
    <tr>
      <td><strong>AhmedML</strong> (Ashton et al., 2024)</td>
      <td>500 scale-resolving 3D simulations (hybrid RANS–LES) of the Ahmed body, a simplified car shape, varied through 8 geometry parameters</td>
      <td>Full (400), Medium (133), Scarce (67), Super scarce (11)</td>
    </tr>
  </tbody>
</table>
</div>
<p class="fn-table-note">Test sets: 200, 200 and 196 aerofoils for AirfRANS; 50 bodies for each AhmedML split.</p>

<div class="fn-callout">
  <p class="fn-callout-title">House rules I kept for every entry</p>
  <ul>
    <li>
      All model choices were made on simulations that sit in no test set of any split: <strong>645</strong> AirfRANS cases and <strong>184</strong>
      AhmedML cases, scored locally with the official evaluator code.
    </li>
    <li>The final networks were trained once, on a fixed schedule, and the last checkpoint was kept.</li>
    <li>Every published entry was scored on its test set once, after its configuration was frozen.</li>
    <li>The scored predictions are public on Hugging Face, so anyone can re-run the evaluation.</li>
  </ul>
</div>

## <span class="fn-num">02</span> The idea I brought from my PhD {#idea}

In [the previous post](/blog/2026/a-month-in-the-loop/) I described two networks that replace the subgrid mixing scheme of the Met Office NERC Cloud model. The physics-guided one, the Ri-MLP, does more than predict the mixing coefficients. It also learns the gradient Richardson number Ri, a measure of atmospheric stability, and passes its own estimate of Ri to the output heads that produce the coefficients. Given identical states, it tracked the reference scheme more closely than the purely data-driven network in all twelve comparisons.

The bridge to engineering CFD is a single quantity. Reynolds-averaged (RANS) solvers model turbulence through an **eddy viscosity**, ν<sub>t</sub>, the same kind of quantity as the eddy viscosity K<sub>m</sub> that my cloud-model networks predict. AirfRANS stores ν<sub>t</sub> at every mesh node, but FluidsBench never scores it. That makes it free physical information, and an obvious helper task. In the cloud model the eddy viscosity was the target and Ri was the helper; here velocity and pressure are the targets, and the eddy viscosity becomes the helper.

<div class="fn-table-wrap">
<table class="fn-table fn-table-left">
  <thead>
    <tr>
      <th></th>
      <th>Cloud model (PhD)</th>
      <th>FluidsBench surrogates</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Main targets</td>
      <td>Eddy viscosity K<sub>m</sub> and diffusivity K<sub>h</sub> at each grid point</td>
      <td>Velocity and pressure at each mesh node (plus wall shear in 3D)</td>
    </tr>
    <tr>
      <td>Helper learned alongside</td>
      <td>Richardson number Ri and the stability regime</td>
      <td>Turbulent eddy viscosity ν<sub>t</sub> from the simulation</td>
    </tr>
    <tr>
      <td>How the helper is used</td>
      <td>Its estimate feeds the heads for K<sub>m</sub> and K<sub>h</sub></td>
      <td>Its estimate feeds the velocity and pressure heads</td>
    </tr>
    <tr>
      <td>Balancing the tasks</td>
      <td>Learned uncertainty weights (Kendall et al., 2018)</td>
      <td>The same</td>
    </tr>
    <tr>
      <td>Physics built into the output</td>
      <td>Coefficients kept non-negative</td>
      <td>Velocity exactly zero at the wall</td>
    </tr>
    <tr>
      <td>Context for each prediction</td>
      <td>A grid point and its six neighbours (54 features)</td>
      <td>The node's position plus a cheap physics solution there; the case's parameters through FiLM</td>
    </tr>
  </tbody>
</table>
</div>

<figure class="fn-figure">
  <div
    class="fn-flow"
    role="img"
    aria-label="Diagram: the Ri-MLP in the MONC cloud model passes the helper-task design to the AirfRANS entries, which add a panel-method prior, FiLM conditioning and a hard wall constraint; these pass to the AhmedML entries, which add a 3D panel prior, a wall-shear head and later an attention trunk."
  >
    <div class="fn-flow-row">
      <div class="fn-node">
        <span class="fn-node-kicker">PhD, since 2023</span>
        <strong>Ri-MLP in MONC</strong>
        <span>Learns K<sub>m</sub> and K<sub>h</sub>, with Ri as the helper task</span>
      </div>
      <div class="fn-arrow"><span>helper task, conditioned heads, uncertainty weights</span></div>
      <div class="fn-node fn-node-net">
        <span class="fn-node-kicker">November 2026</span>
        <strong>AirfRANS, 2D aerofoils</strong>
        <span class="fn-pills"><em>ν<sub>t</sub> helper</em><em>panel prior</em><em>FiLM</em><em>no-slip</em></span>
      </div>
      <div class="fn-arrow"><span>3D panel prior, wall-shear head, then an attention trunk</span></div>
      <div class="fn-node">
        <span class="fn-node-kicker">December 2026</span>
        <strong>AhmedML, 3D car-like body</strong>
        <span>Same heads, helper and constraints; new trunk</span>
      </div>
    </div>
  </div>
  <figcaption>
    <span class="fn-fignum">Figure 1</span> How the design moved from the cloud model to the two FluidsBench datasets, and what was added at each step.
    <span class="fn-credit">Diagram drawn for this post.</span>
  </figcaption>
</figure>

## <span class="fn-num">03</span> The network {#network}

The AirfRANS model is deliberately small and simple. One network is applied at every mesh node on its own, about 180,000 nodes per aerofoil, with no mesh connections, graph or attention. Everything it knows about the case as a whole arrives through **FiLM** (Perez et al., 2018): a small side network turns the case parameters into a scale and a shift for every layer, so the network for one aerofoil at one angle is a modulated copy of a single shared network.

<figure class="fn-figure">
  <div
    class="fn-flow"
    role="img"
    aria-label="Architecture diagram: nine inputs per mesh node go into a shared trunk of four FiLM-modulated blocks; the eddy-viscosity head runs first and its estimate joins the trunk features in the velocity and pressure heads. Case parameters drive the FiLM generator. Velocity is multiplied by a wall function so it is exactly zero at the wall, and four networks are averaged."
  >
    <div class="fn-flow-row">
      <div class="fn-node">
        <span class="fn-node-kicker">Inputs per node</span>
        <strong>9 numbers</strong>
        <span>Position, wall distance (and its log), wall normal, and the panel-method velocity and pressure at that point</span>
      </div>
      <div class="fn-arrow"><span>every node, independently</span></div>
      <div class="fn-node fn-node-net">
        <span class="fn-node-kicker">Shared trunk</span>
        <strong>4 blocks × 256 units</strong>
        <span>Each block scaled and shifted by FiLM; residual or plain variant</span>
      </div>
      <div class="fn-arrow"><span>features</span></div>
      <div class="fn-node">
        <span class="fn-node-kicker">Heads</span>
        <strong>ν<sub>t</sub> first, then U and p</strong>
        <span>The velocity and pressure heads read the trunk features plus the ν<sub>t</sub> estimate</span>
      </div>
    </div>
    <div class="fn-flow-loop">
      <span class="fn-node-kicker">FiLM: what the network knows about the case</span>
      <span>Reynolds number, angle of attack, four NACA shape numbers, 4- or 5-digit family, panel-method lift</span><span class="fn-loop-arrow"
        >→</span
      ><span>small generator network</span><span class="fn-loop-arrow">→</span><span>a scale γ and shift β for each trunk block</span>
    </div>
    <div class="fn-flow-loop">
      <span class="fn-node-kicker">Built in, not learned</span>
      <span>velocity multiplied by h(d) = d/(d + δ), so it is exactly zero on the wall</span><span class="fn-loop-arrow">·</span
      ><span>task weights learned during training</span><span class="fn-loop-arrow">·</span><span
        >four networks averaged: two residual and two plain trunks, two seeds each</span
      >
    </div>
  </div>
  <figcaption>
    <span class="fn-fignum">Figure 2</span> The AirfRANS network. Each of the four networks has about 0.94 million parameters; ν<sub>t</sub> is
    predicted only to help and is never submitted. <span class="fn-credit">Diagram drawn for this post.</span>
  </figcaption>
</figure>

Two details carry lessons from the cloud model. The eddy-viscosity head runs first and its estimate is handed to the velocity and pressure heads, just as the Ri-MLP hands its Ri estimate to the coefficient heads. And the wall condition is built into the output rather than encouraged by the loss:

$$
\frac{U}{U_\infty} = h(d)\,N, \qquad h(d) = \frac{d}{d+\delta}, \qquad \delta = 10^{-4}\ \text{chord}
$$

Here $$d$$ is the distance to the aerofoil and $$N$$ is what the network actually predicts. On the wall $$d = 0$$, so the velocity is exactly zero there, whatever the network says. The previous post ended with the lesson that when a target is often exactly zero, the output layer has to produce that zero by construction; this is the same lesson applied to the no-slip condition.

## <span class="fn-num">04</span> A 1960s solver as an input {#prior}

The ingredient that turned a decent surrogate into a good one was not inside the network at all. The Hess–Smith panel method (Hess and Smith, 1967) covers the aerofoil surface with flat panels carrying sources, adds one vortex strength fixed by the condition that the flow leaves the trailing edge smoothly, and solves one small linear system for the inviscid flow everywhere. It knows nothing about viscosity, boundary layers or wakes, but it does capture the suction peak near the leading edge and the way lift changes with shape and angle. On development cases its lift correlates with the RANS lift at 0.9955, and its wall pressure with the RANS wall pressure at a median of 0.994.

<figure class="fn-figure fn-wide">
  <div class="fn-frame">
    <img
      src="{{ '/assets/img/blog/2026-12-fluidsbench/panel-prior.png' | relative_url }}"
      alt="Two panels: (a) colour map of inviscid flow speed with streamlines around a NACA 2412 aerofoil at 6 degrees, fastest over the front of the upper surface; (b) surface pressure along the chord, with a suction peak of about 2.5 near the leading edge on the upper surface"
      loading="lazy"
      data-zoomable
    >
  </div>
  <figcaption>
    <span class="fn-fignum">Figure 3</span> What the panel method supplies, shown for a NACA 2412 aerofoil at 6°. (a) Speed of the inviscid flow
    relative to the freestream, with streamlines. (b) Pressure along the upper and lower surfaces; the sharp suction peak near the leading edge is
    what a purely data-driven model finds hardest to generalise. The inviscid lift coefficient is 0.98. This is potential flow only: no boundary layer,
    no wake and no turbulence.
    <span class="fn-credit">Computed for this post with the panel-method code used in the entries; not an AirfRANS case.</span>
  </figcaption>
</figure>

The panel solution enters as three extra numbers per node (its velocity and pressure) and one per case (its lift). The network then only has to learn the correction from inviscid to viscous flow. The solve took 14–19 seconds per case on one CPU core, which is nothing next to the CFD it replaces.

<figure class="fn-figure">
  <div class="fn-frame">
    <img
      src="{{ '/assets/img/blog/2026-12-fluidsbench/airfrans-ladder.png' | relative_url }}"
      alt="Dot plot of overall score. On held-out development aerofoils: plain MLP 28, adding FiLM, the no-slip constraint and the eddy-viscosity task 77 to 79, adding the panel prior 96, an ensemble of four 97.6, and the official Full test 97.76. At unseen angles of attack the prior lifts the score from 47 to 79."
      loading="lazy"
      data-zoomable
    >
  </div>
  <figcaption>
    <span class="fn-fignum">Figure 4</span> What each ingredient is worth on AirfRANS. (a) Development runs trained on 545 aerofoils and scored on
    100 others; each dot is one trained network, and two dots are two training seeds. The ensemble mixes two residual and two plain trunks. The last
    row is the submitted ensemble on the 200-aerofoil Full test. (b) A check trained between 0° and 10° and scored on 219 cases outside that range,
    one seed each. <span class="fn-credit">Chart drawn for this post from the development-run tables and the official record.</span>
  </figcaption>
</figure>

A plain MLP, with no FiLM and no wall constraint, scored 28: it left the velocity non-zero on the wall, which wrecked the wall shear stress, and it memorised its training cases. FiLM, the wall constraint and the helper task took it to 77–79. The panel prior then added 16 points, and the **33 points** it added at unseen angles matter most: there the drag prediction went from worse than useless (an R² of −7.6) to 0.64. The four-network ensemble reached 97.64 on the development cases and 97.76 on the official test, so the development estimate held to within about a tenth of a point.

<div class="fn-callout fn-callout-insight">
  <p class="fn-callout-title">Why the prior matters most when extrapolating</p>
  <p>
    A network that has never seen a 14° angle of attack cannot invent the suction peak it produces. The panel method can, because it is physics rather
    than a pattern learned from examples. Giving the network that solution turns an extrapolation problem into a correction problem, which is a far
    easier thing to learn from a few hundred cases.
  </p>
</div>

## <span class="fn-num">05</span> What the helper task is worth {#helper}

With the prior in place, I went back to the multi-task design and tested it the way I test the cloud-model networks: change one thing at a time, train on the same development cases, and compare against the spread of four repeat runs of the reference recipe.

<figure class="fn-figure fn-wide">
  <div class="fn-frame">
    <img
      src="{{ '/assets/img/blog/2026-12-fluidsbench/mtl-ablation.png' | relative_url }}"
      alt="Dot plot of the change in four field errors against the reference, for residual and plain trunks. Dropping the eddy-viscosity task raises surface pressure, velocity and pressure errors by 12 to 31 percent, outside the spread of the reference runs; adding a reversed-flow label task raises every error by 8 to 38 percent."
      loading="lazy"
      data-zoomable
    >
  </div>
  <figcaption>
    <span class="fn-fignum">Figure 5</span> Change in each field error compared with the reference recipe (eddy-viscosity helper, uncertainty weights),
    on AirfRANS development cases with the panel prior. Grey bands: spread of four reference runs. Violet: the same network without the ν<sub>t</sub>
    task (two seeds). Amber: the reference plus a task that labels each node as reversed flow or not (one seed). Higher means worse.
    <span class="fn-credit">Chart drawn for this post from the development-run tables.</span>
  </figcaption>
</figure>

Four things came out of this.

1. **The helper task pays for itself.** Without it, the errors in surface pressure, velocity and pressure rise by 12 to 31 per cent on both trunk types, well outside the spread of the reference runs. Wall shear barely moves, because the wall constraint already controls it.
2. **Handing the helper's estimate to the heads adds nothing further.** Networks whose heads ignore the ν<sub>t</sub> estimate, but still learn ν<sub>t</sub>, land inside the reference spread on every field. On AirfRANS, the gain comes from learning the helper in the shared trunk, not from the extra input to the heads. Auxiliary tasks versus architectural conditioning is a distinction I have also studied in the cloud model (Panda et al., 2026b).
3. **A helper computed from the targets hurts.** I tried a label marking each node as reversed flow, where the velocity points against the freestream: the network learned it almost perfectly (balanced accuracy 0.99), yet every field error grew by 8 to 38 per cent. The label is a function of the velocity it is meant to help with, so it adds no information and only competes for the network's attention. The eddy viscosity, by contrast, is a separate quantity that the targets do not contain.
4. **Task weighting is a second-order choice here.** In the cloud model, learned uncertainty weights beat every alternative. On AirfRANS, equal weights did as well or slightly better with the residual trunk and slightly worse with the plain one. The choice of helper task mattered much more than how the tasks were weighted.

<div class="fn-callout fn-callout-caveat">
  <p class="fn-callout-title">Read the small differences with care</p>
  <p>
    Repeat runs of the same recipe differ by up to 1.4 points overall, almost entirely through how well drag is predicted, and individual field errors
    differ by 10–15 per cent. I only claim effects that fall outside the spread of four reference runs, and these are development results, not
    official scores.
  </p>
</div>

## <span class="fn-num">06</span> Into three dimensions: AhmedML {#threed}

The Ahmed body is a box with a rounded nose and a slanted rear, a standard stand-in for a car. Its wake separates and rolls up into vortices, which makes it a much harder test of a pointwise network than an aerofoil. I kept the recipe and changed what the third dimension demanded:

- **A 3D panel prior.** A source-panel solve on about 6,000 panels per body, with a mirror image for the ground. On the first development body I checked, its surface pressure tracked the simulation well over the front 30% of the body (correlation 0.93) and not at all over the rear 30% (−0.04), where the real flow separates and no inviscid model can follow.
- **FiLM on the 8 geometry parameters** that define each body.
- **Five tasks:** velocity, pressure (shared between the surface and the surrounding flow), wall shear stress, and the ν<sub>t</sub> helper, here the time-averaged eddy viscosity of the hybrid RANS–LES model.
- **The same wall constraint**, with δ = 10<sup>−4</sup> m.

The MLP ensemble scored 75.92 on the 34 development bodies and **80.38** on the official Full test. The prior still helped, by 3.2 points at the ensemble level, but far less than on aerofoils, and none of the multi-task ablations improved on the reference recipe. The weak link was the network itself. A pointwise network sees the body only through eight numbers, while the flow at a point in a 3D wake depends on the whole shape upstream of it.

So I swapped the trunk for a Transolver-style attention trunk (Wu et al., 2024), which learns a set of soft "slices" that summarise each case and lets every point read them back. Everything else stayed: inputs, panel prior, FiLM, helper task, heads and wall constraint. On the development bodies the ensemble went from 75.92 to **81.98**, and every single attention network beat the old four-network ensemble.

<figure class="fn-figure fn-wide">
  <div class="fn-frame">
    <img
      src="{{ '/assets/img/blog/2026-12-fluidsbench/official-scores.png' | relative_url }}"
      alt="Two panels. (a) Official overall score against the number of training simulations: AirfRANS scores 91 to 98, AhmedML with the attention trunk 48 to 86 and with the MLP 40 to 80, falling as training data shrinks. (b) The attention trunk's gain on each AhmedML split is mostly in the field score, 10 to 17 points, and less in the force score, 2 to 8 points."
      loading="lazy"
      data-zoomable
    >
  </div>
  <figcaption>
    <span class="fn-fignum">Figure 6</span> Official results of the latest published version of each entry, each test set scored once. (a) Overall
    score against the number of training simulations; the open diamond is AirfRANS at unseen angles of attack. (b) Points gained on each AhmedML
    split by replacing the MLP trunk with the attention trunk, split into the benchmark's field and force scores. AhmedML entries below Full with the
    MLP, and all attention-trunk entries, include a per-case drag and lift correction.
    <span class="fn-credit">Chart drawn for this post from the FluidsBench submission records.</span>
  </figcaption>
</figure>

The attention trunk lifted every AhmedML split, by 5.6 to 9.7 points, and nearly all of the gain was in the flow fields rather than the forces. Panel (a) also shows the hard part plainly: with 200 training aerofoils the 2D model still scores 91, but with 11 training bodies the 3D model scores 48.

<div class="fn-callout">
  <p class="fn-callout-title">Two ideas borrowed from other entries, with credit</p>
  <ul>
    <li>
      <strong>A per-case drag and lift correction.</strong> A small regression on the geometry parameters nudges the surface pressure so that the
      integrated forces match it. Adapted from the entries of a participant from the National University of Singapore (FluidsBench PRs #52–54),
      whose own AirfRANS entries were built on mine. It lifted the MLP's Scarce score from 52.87 to 56.87 and Super scarce from 34.05 to 40.17,
      and lowered Medium slightly, from 76.52 to 76.42; I published all three.
    </li>
    <li>
      <strong>A loss measured per case, as the metric is.</strong> For the two smallest splits, the attention networks were retrained with a
      relative error computed case by case, after reading NVIDIA PhysicsNeMo's ISLA hybrid entries. It added 0.76 points on Scarce and 0.39 on
      Super scarce, much less than the development runs suggested.
    </li>
  </ul>
  <p>Each was adopted on development evidence, under a rule written down before its first result.</p>
</div>

## <span class="fn-num">07</span> What carried over, and what did not {#scorecard}

<div class="fn-table-wrap">
<table class="fn-table fn-table-left fn-carry">
  <thead>
    <tr>
      <th>Ingredient</th>
      <th>AirfRANS (2D aerofoils)</th>
      <th>AhmedML (3D body)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Cheap physics solve as input</td>
      <td><span class="fn-verdict fn-v-yes">Biggest gain</span> +16 points, +33 at unseen angles</td>
      <td><span class="fn-verdict fn-v-yes">Helped</span> +3.2; blind where the flow separates</td>
    </tr>
    <tr>
      <td>ν<sub>t</sub> helper task</td>
      <td><span class="fn-verdict fn-v-yes">Helped</span> 12–31% lower field errors</td>
      <td><span class="fn-verdict fn-v-mixed">No clear effect</span> within single-run noise</td>
    </tr>
    <tr>
      <td>Helper estimate fed to the heads</td>
      <td><span class="fn-verdict fn-v-mixed">No clear effect</span> beyond learning the task</td>
      <td><span class="fn-verdict fn-v-mixed">No clear effect</span></td>
    </tr>
    <tr>
      <td>Label computed from the targets</td>
      <td><span class="fn-verdict fn-v-no">Hurt</span> 8–38% higher field errors</td>
      <td><span class="fn-verdict fn-v-no">Hurt</span> worst single run of the sweep</td>
    </tr>
    <tr>
      <td>Learned task weights</td>
      <td><span class="fn-verdict fn-v-mixed">Optional</span> equal weights as good</td>
      <td><span class="fn-verdict fn-v-yes">Kept</span> equal weights worst on pressure</td>
    </tr>
    <tr>
      <td>Velocity fixed to zero at the wall</td>
      <td><span class="fn-verdict fn-v-yes">Essential</span> fixed the wall shear</td>
      <td><span class="fn-verdict fn-v-mixed">Unresolved</span> effect within the noise</td>
    </tr>
    <tr>
      <td>Averaging differently built networks</td>
      <td><span class="fn-verdict fn-v-yes">Helped</span> +1.1 over the best single network</td>
      <td><span class="fn-verdict fn-v-yes">Helped</span> +2.4 over the best single network</td>
    </tr>
    <tr>
      <td>Pointwise MLP trunk</td>
      <td><span class="fn-verdict fn-v-yes">Enough</span> 97.76 with 0.94 M parameters per network</td>
      <td><span class="fn-verdict fn-v-no">The limit</span> attention trunk +6.1 on development bodies</td>
    </tr>
  </tbody>
</table>
</div>
<p class="fn-table-note">All differences are on development cases except where official scores are quoted. AhmedML ablations used one or two seeds each.</p>

The ideas that travelled best were the ones that bring in outside knowledge: a physics solution as an input, outputs that obey the wall condition, and averaging networks whose errors differ. The helper task travelled less well. It was clearly worth having on aerofoils and lost in the noise on the 3D body, where the network's view of the geometry was the bottleneck. One negative result held everywhere: a helper derived from the targets does harm.

The highest scores on both datasets come from much larger attention models and neural operators trained with far more compute. These entries were about something else: a small model, an honest development protocol and a clear account of which ingredients matter.

## <span class="fn-num">08</span> Five lessons {#lessons}

<ol class="fn-lessons">
  <li>
    <strong>Put cheap physics in the inputs before reaching for a bigger network.</strong> A panel method from 1967 was worth more than any change to
    the network, above all outside the training range.
  </li>
  <li>
    <strong>Choose helper tasks that carry information the targets do not.</strong> The eddy viscosity helped; a label computed from the velocity
    hurt, on both datasets.
  </li>
  <li>
    <strong>Build hard constraints into the output.</strong> A wall condition imposed by construction fixed a whole family of metrics that the loss
    alone could not.
  </li>
  <li>
    <strong>Trust a development estimate only as far as its split resembles the test.</strong> Development cases drawn from no test set kept the big
    decisions honest: on AirfRANS Full the estimate landed within 0.12 points of the official score. Small effects measured on small proxies did not
    hold up: a loss change worth 5.4 points on 11 development bodies was worth 0.4 on the official test.
  </li>
  <li>
    <strong>Know when the backbone is the limit.</strong> A pointwise MLP was enough for aerofoils and not for a 3D wake. Swapping only the trunk, and
    keeping everything else, showed exactly what the new trunk was worth.
  </li>
</ol>

## <span class="fn-num">09</span> Links and next steps {#next}

<div class="fn-links">
  <a href="https://fluidsbench.org">FluidsBench</a>
  <a href="https://github.com/FluidsBench/fluidsbench-submission/pulls?q=author%3Apandasambit15">My submissions</a>
  <a href="https://huggingface.co/datasets/sambit15/fluidsbench-airfrans-panel-mtl-ens4">AirfRANS predictions</a>
  <a href="https://huggingface.co/datasets/sambit15/fluidsbench-ahmedml-panel-mtl-ens4">AhmedML predictions</a>
</div>

Next on the list is DrivAerNet++, a dataset of industrial car shapes, where the question is whether the recipe holds when the geometry varies far more than eight parameters can describe. If you work on CFD surrogates, physics-guided learning or benchmarks, I would be glad to [hear from you on LinkedIn](https://www.linkedin.com/in/sambit-kumar-panda-jarvis15).

<aside class="fn-credits">
  <p class="fn-callout-title">Credits and notes</p>
  <ul>
    <li>
      Datasets: AirfRANS (Bonnet et al., 2022) and AhmedML (Ashton et al., 2024). Benchmark, evaluation code and reviews: the FluidsBench
      maintainers.
    </li>
    <li>
      Ideas adopted from other entries, as credited in each submission: the drag and lift correction (FluidsBench PRs #52–54, National University
      of Singapore), the attention backbone (NVIDIA PhysicsNeMo Transolver and GeoTransolver entries, PRs #84–90 and #194–201) and the per-case
      loss (PhysicsNeMo ISLA hybrid entries, PRs #158–165).
    </li>
    <li>Training ran on JASMIN and on the University of Reading's RACC2 cluster.</li>
    <li>
      All six figures were made for this post: Figures 1 and 2 are diagrams; Figure 3 was computed with the panel-method code from the entries;
      Figures 4 and 5 use the development-run tables of my technical report; Figure 6 uses the official FluidsBench submission records.
    </li>
    <li>No third-party or stock images are used on this page.</li>
  </ul>
</aside>

## References

<ul class="fn-refs">
  <li>
    Ashton, N., Maddix, D. C., Gundry, S. and Shabestari, P. M. (2024). AhmedML: high-fidelity computational fluid dynamics dataset for
    incompressible, low-speed bluff body aerodynamics. <a href="https://doi.org/10.48550/arXiv.2407.20801">arXiv:2407.20801</a>
  </li>
  <li>
    Bonnet, F., Mazari, J. A., Cinnella, P. and Gallinari, P. (2022). AirfRANS: high fidelity computational fluid dynamics dataset for approximating
    Reynolds-averaged Navier–Stokes solutions. <em>NeurIPS 2022 Datasets and Benchmarks</em>.
    <a href="https://doi.org/10.48550/arXiv.2212.07564">arXiv:2212.07564</a>
  </li>
  <li>
    Hess, J. L. and Smith, A. M. O. (1967). Calculation of potential flow about arbitrary bodies. <em>Progress in Aerospace Sciences</em> 8, 1–138.
    <a href="https://doi.org/10.1016/0376-0421%2867%2990003-6">doi:10.1016/0376-0421(67)90003-6</a>
  </li>
  <li>
    Kendall, A., Gal, Y. and Cipolla, R. (2018). Multi-task learning using uncertainty to weigh losses for scene geometry and semantics.
    <em>Proceedings of CVPR 2018</em>, 7482–7491. <a href="https://doi.org/10.1109/CVPR.2018.00781">doi:10.1109/CVPR.2018.00781</a>
  </li>
  <li>
    Panda, S. K., Jones, T. R., Shahzad, M., Lawrence, B. N. and Ellis, A.-L. (2026a). Physics-guided multi-task learning for subgrid-scale turbulence
    parameterization: a comparative study of physics integration strategies. <em>Proceedings of IJCNN 2026</em>, IEEE.
    <a href="https://doi.org/10.1109/IJCNN69854.2026.11728747">doi:10.1109/IJCNN69854.2026.11728747</a>
  </li>
  <li>
    Panda, S. K., Jones, T. R., Shahzad, M., Lawrence, B. N. and Ellis, A.-L. (2026b). Physics-aware multi-task learning for atmospheric turbulence
    parameterization: auxiliary tasks versus architectural conditioning. <em>Proceedings of PASC '26</em>, ACM.
    <a href="https://doi.org/10.1145/3815572.3815750">doi:10.1145/3815572.3815750</a>
  </li>
  <li>
    Perez, E., Strub, F., de Vries, H., Dumoulin, V. and Courville, A. (2018). FiLM: visual reasoning with a general conditioning layer.
    <em>Proceedings of AAAI 2018</em>. <a href="https://doi.org/10.1609/aaai.v32i1.11671">doi:10.1609/aaai.v32i1.11671</a>
  </li>
  <li>
    Wu, H., Luo, H., Wang, H., Wang, J. and Long, M. (2024). Transolver: a fast transformer solver for PDEs on general geometries.
    <em>Proceedings of ICML 2024</em>. <a href="https://doi.org/10.48550/arXiv.2402.02366">arXiv:2402.02366</a>
  </li>
</ul>
