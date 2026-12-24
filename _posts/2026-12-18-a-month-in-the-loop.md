---
layout: post
title: "A month in the loop: neural turbulence closures inside a cloud model"
date: 2026-12-18 01:00:00+0000
description: What happened when a sparsely trained, physics-guided neural network took over the subgrid mixing in the Met Office NERC Cloud model and was left to run for thirty simulated days.
tags: turbulence machine-learning les
categories: research
thumbnail: assets/img/blog/2026-12-month-in-the-loop/thumbnail.jpg
featured: true
related_posts: false
---

<div class="fn-lede">
  <p>
    Weather and climate models capture the big swirls of the atmosphere and miss the small ones. Anything smaller than a grid box, including most of
    the turbulent eddies that stir heat, moisture and momentum, has to be supplied by a formula. For the past three years I have been testing whether
    a neural network can stand in for that formula and, more to the point, whether it keeps behaving once it is wired into a running model and left
    alone for a month. This post is a plain-language tour of what we found.
  </p>
</div>

<div class="fn-keynums">
  <div class="fn-kn"><span class="fn-kn-num">&lt;5%</span><span class="fn-kn-lab">of the available grid points were used for training</span></div>
  <div class="fn-kn"><span class="fn-kn-num">30 days</span><span class="fn-kn-lab">numerically stable in every coupled run, on two different clusters</span></div>
  <div class="fn-kn"><span class="fn-kn-num">0.70–0.71</span><span class="fn-kn-lab">subgrid Prandtl number recovered, although it was never a training target</span></div>
  <div class="fn-kn"><span class="fn-kn-num">12 of 12</span><span class="fn-kn-lab">test combinations in which the physics-guided network tracked the reference more closely</span></div>
  <div class="fn-kn"><span class="fn-kn-num">2.0–2.8× → 0.8–1.3×</span><span class="fn-kn-lab">mixing in stable air relative to the reference, before and after online fine-tuning</span></div>
  <div class="fn-kn"><span class="fn-kn-num">32 vs 26</span><span class="fn-kn-lab">simulated days per wall-clock day, physics-guided network against the alternatives</span></div>
</div>

<nav class="fn-toc" aria-label="In this post">
  <span class="fn-toc-label">In this post</span>
  <a href="#mixing">The mixing a model cannot see</a>
  <a href="#data">Learning from a sliver</a>
  <a href="#design">Two networks</a>
  <a href="#coupling">Wiring it in</a>
  <a href="#month">Thirty days later</a>
  <a href="#physics">Physics guidance</a>
  <a href="#drift">The remaining drift</a>
  <a href="#lessons">Five lessons</a>
  <a href="#next">What comes next</a>
</nav>

## <span class="fn-num">01</span> The mixing a model cannot see {#mixing}

Turbulence is the atmosphere's main way of moving heat, moisture and momentum around. It is strongest in the lowest kilometre or two, the boundary layer, and inside convective clouds. Higher up, in stably layered air, it comes in weaker bursts, set off by wind shear around jet streams and the tropopause or by breaking gravity waves. A large share of this stirring is done by eddies smaller than a model's grid boxes. The model cannot simulate them, so their combined effect is estimated by a _parameterisation_, and that estimate matters: it helps decide where clouds form and how heat and moisture are spread up and down the column.

<figure class="fn-figure">
  <div class="fn-frame">
    <img
      src="{{ '/assets/img/blog/2026-12-month-in-the-loop/grid-view.jpg' | relative_url }}"
      alt="Three panels: a synthetic turbulent field, its average on an 8 by 8 grid, and the leftover small-scale part that the grid cannot see"
      loading="lazy"
      data-zoomable
    >
  </div>
  <figcaption>
    <span class="fn-fignum">Figure 1</span> Splitting a flow into what a grid keeps and what it misses. A coarse grid holds one value per box (centre).
    Everything else (right), including all the small eddies, has to be represented by a subgrid-scale scheme.
    <span class="fn-credit">Graphic made for this post from a synthetic field, not model output.</span>
  </figcaption>
</figure>

Large-eddy simulation, or LES, uses grids fine enough (from tens of metres to about a kilometre) to resolve the eddies that carry most of the turbulent energy. Even then, the smallest scales stay unresolved and still need a subgrid-scale (SGS) scheme. My work uses the Met Office NERC Cloud model, MONC (Brown et al., 2015), whose standard SGS scheme is the Smagorinsky–Lilly closure (Smagorinsky, 1963; Lilly, 1962). Written schematically, it sets two coefficients at every grid point and every time step:

$$
K_m = \lambda^2\,\lvert S\rvert\,f_m(\mathrm{Ri}), \qquad K_h = \lambda^2\,\lvert S\rvert\,f_h(\mathrm{Ri})
$$

The eddy viscosity $$K_m$$ controls how momentum is mixed, and the eddy diffusivity $$K_h$$ does the same for heat and moisture. $$\lambda$$ is a mixing length tied to the grid spacing, $$\lvert S\rvert$$ measures how hard the resolved flow is being strained, and the stability functions $$f_m$$ and $$f_h$$ depend on the gradient Richardson number $$\mathrm{Ri}$$, which weighs the calming effect of stratification against the stirring effect of shear. Once Ri passes a critical value of 0.25, both functions drop to zero and the scheme stops mixing altogether.

The scheme is cheap and trusted, but its assumptions about how mixing responds to strain and stability are simple ones. My PhD, part of the AFESP programme with the Met Office, asks two linked questions. Can a neural network learn this closure? And how should it be built and tested so that it stays physically sensible while running inside the model, not just on a test set?

## <span class="fn-num">02</span> Learning from a sliver of the data {#data}

I trained on very little, on purpose. The samples come from 36 three-dimensional snapshots taken in the first few hours of two very different MONC simulations: tropical deep convection over a warm sea in radiative–convective equilibrium (RCE) on a 1 km grid, and continental shallow cumulus from the ARM case on a 50 m grid. Rather than keeping every grid point, I sampled by stability, drawing similar numbers of points from three classes that run from unstable to strongly stable, so that no single regime could dominate.

<div class="fn-callout">
  <p class="fn-callout-title">The training set at a glance</p>
  <ul>
    <li>About <strong>4 million</strong> points out of the 84 million available, or <strong>4.8%</strong>.</li>
    <li>Only <strong>1.9%</strong> of the shallow-cumulus points were used.</li>
    <li>
      Each prediction sees a grid point and its six neighbours, the same seven-point stencil the Smagorinsky–Lilly scheme uses, which gives
      <strong>54 input features</strong>.
    </li>
    <li>The outputs are the two coefficients, K<sub>m</sub> and K<sub>h</sub>.</li>
  </ul>
</div>

## <span class="fn-num">03</span> Two networks, one design question {#design}

The question running through the project is how much physics to build into the network. I compared two answers that share the same inputs, the same training data and the same backbone.

<div class="fn-versus">
  <div class="fn-vcard fn-vcard-ri">
    <span class="fn-vtag">Physics-guided</span>
    <h4>Ri-MLP</h4>
    <p>
      Learns several related targets at once (multi-task learning): the two coefficients, the gradient Richardson number and the stability regime.
      Its own estimate of Ri is then passed to the output heads that produce the coefficients, echoing the way stability enters the Smagorinsky–Lilly
      formula.
    </p>
  </div>
  <div class="fn-vcard fn-vcard-q4">
    <span class="fn-vtag">Data-driven</span>
    <h4>Q4-MLP</h4>
    <p>Same backbone and inputs, but it maps the inputs straight to the two coefficients, with no stability step in between.</p>
  </div>
</div>

Before coupling anything, I ran a sweep of 54 configurations covering six ways of building in physics, three architectures and three schemes for weighting the tasks. Three results stood out.

1. **Uncertainty-based task weighting won every time.** It was the best weighting method in every configuration.
2. **Simple networks travelled best.** Multilayer perceptrons generalised better than residual networks and transformers; the latter two lost much of their skill in the sparsely sampled shallow-cumulus case.
3. **Conditioning on Ri was the most robust choice when the regime changed.** In the active turbulence of the shallow-cumulus case, the Ri-conditioned network explained more than twice the variance of the identical network without conditioning (R² of 0.43 against 0.17).

The size of that third advantage changed from one training run to the next, so I treat it as a design principle rather than a promise. The full comparison is in our IJCNN 2026 and PASC 2026 papers (Panda et al., 2026a, 2026b).

## <span class="fn-num">04</span> Wiring the network into MONC {#coupling}

A good score on held-out data says little about life inside a model, where every prediction changes the state the network will see one step later. So both networks were coupled to MONC's Fortran code. MONC hands over the local state at each point, gets the two coefficients back and applies them with its own diffusion operator, which leaves the model's equations, numerics and conservation properties untouched.

<figure class="fn-figure">
  <div
    class="fn-flow"
    role="img"
    aria-label="Diagram: MONC sends 54 inputs per grid point to the learned closure (Ri-MLP or Q4-MLP, run through FTorch, SmartSim or ENNUF), which returns Km and Kh to MONC's own diffusion operator. An optional loop streams Smagorinsky-driven runs to a GPU that fine-tunes the network and sends back updated weights."
  >
    <div class="fn-flow-row">
      <div class="fn-node">
        <span class="fn-node-kicker">Host model</span>
        <strong>MONC, a Fortran LES</strong>
        <span>Domain split across processors; each point is read with its six neighbours</span>
      </div>
      <div class="fn-arrow"><span>54 inputs per point</span></div>
      <div class="fn-node fn-node-net">
        <span class="fn-node-kicker">Learned closure</span>
        <strong>Ri-MLP or Q4-MLP</strong>
        <span class="fn-pills"><em>FTorch</em><em>SmartSim</em><em>ENNUF</em></span>
      </div>
      <div class="fn-arrow"><span>K<sub>m</sub>, K<sub>h</sub> every step</span></div>
      <div class="fn-node">
        <span class="fn-node-kicker">Back in the host</span>
        <strong>MONC's own diffusion</strong>
        <span>Numerics and conservation unchanged</span>
      </div>
    </div>
    <div class="fn-flow-loop">
      <span class="fn-node-kicker">Optional online-learning loop</span>
      <span>Smagorinsky-driven MONC runs</span><span class="fn-loop-arrow">→</span><span>live stream of states, K<sub>m</sub> and K<sub>h</sub></span
      ><span class="fn-loop-arrow">→</span><span>GPU fine-tuning</span><span class="fn-loop-arrow">→</span><span>updated weights</span>
    </div>
  </div>
  <figcaption>
    <span class="fn-fignum">Figure 2</span> Where the learned closure sits inside MONC. The lower strip is the online-learning loop described in
    section 07. <span class="fn-credit">Diagram drawn for this post.</span>
  </figcaption>
</figure>

The coupling layer offers three routes to the same network: in-process through FTorch (Atkinson et al., 2025), on a separate server through SmartSim (Partee et al., 2022), or as plain Fortran generated by the Met Office's ENNUF tool (Reid and Met Office, 2025), which I extended to handle this network. It runs on CPUs and GPUs on two systems, the University of Reading's RACC2 cluster and JASMIN.

## <span class="fn-num">05</span> Thirty days later {#month}

The real test was a month of simulated time. For the 1 km RCE case I ran ensembles with each closure, ten members on JASMIN and an independent eight on RACC2, each started from a slightly perturbed state. **Every coupled run, with either network, stayed numerically stable for all 30 days.** The only safeguard was a constraint that keeps the coefficients non-negative. The same networks also ran stably on grids from 500 m to 2 km and in climates 2 K and 4 K warmer, none of which appeared in the training data.

<figure class="fn-figure fn-wide">
  <video
    class="fn-video"
    src="{{ '/assets/video/2026-12-month-in-the-loop-clouds.mp4' | relative_url }}"
    poster="{{ '/assets/img/blog/2026-12-month-in-the-loop/month-animation-poster.jpg' | relative_url }}"
    autoplay
    loop
    muted
    playsinline
    controls
    preload="metadata"
    aria-label="Animation: 3-D clouds over 30 simulated days, side by side for Smagorinsky, the Ri-MLP with its regime gate off and on, and the Q4-MLP"
  ></video>
  <figcaption>
    Thirty simulated days of one ensemble member of the 1 km RCE case (64 km × 64 km, six-hourly frames), side by side for Smagorinsky, the Ri-MLP
    with its regime gate off and on, and the Q4-MLP.
    <span class="fn-credit">Animation: S. K. Panda, rendered from MONC output with the open-source monc-render3d.</span>
  </figcaption>
</figure>

Stability is only the entry ticket. The more interesting question is how close the emulated atmosphere stays to the reference.

<div class="fn-checklist">
  <p class="fn-callout-title">Where the emulators agree with the reference</p>
  <ul>
    <li>
      Mean temperature and humidity profiles stay close to the Smagorinsky runs. For temperature, the Kling–Gupta efficiency (KGE, where 1 is
      perfect) is 0.91–0.95 over the first two days on the 1 km grid, on a 500 m grid and in a 2 K warmer climate.
    </li>
    <li>Convection weakens through the month in the same way in every run.</li>
    <li>Vertical-velocity spectra remain close to the reference between 5 and 14 km.</li>
    <li>
      Both networks land on the neutral subgrid Prandtl number of MONC's closure (the ratio K<sub>m</sub>/K<sub>h</sub>), at 0.70–0.71, although
      neither was trained on it.
    </li>
    <li>
      Against a second, dynamic reference closure (Efstathiou, 2023), the emulated runs sit between the two references for liquid cloud water and
      water vapour, and the free troposphere keeps the temperature of the Smagorinsky runs.
    </li>
  </ul>
</div>

A wider yardstick is RCEMIP (Wing et al., 2018), an intercomparison in which 14 cloud-resolving models simulated the same idealised tropical atmosphere. I ran MONC in the same set-up, computed 24 standard diagnostics (temperature, humidity, cloud amount and outgoing radiation among them) and counted how many land inside the spread of the RCEMIP models.

<table class="fn-table">
  <thead>
    <tr>
      <th>Sea-surface temperature</th>
      <th>Smagorinsky</th>
      <th>Ri-MLP</th>
      <th>Q4-MLP</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>300 K</td>
      <td>20</td>
      <td>14</td>
      <td>15</td>
    </tr>
    <tr>
      <td>295 K</td>
      <td>18</td>
      <td>21</td>
      <td>20</td>
    </tr>
  </tbody>
</table>
<p class="fn-table-note">Number of the 24 RCEMIP diagnostics that fall inside the spread of the 14 RCEMIP models.</p>

So the emulated climates stay broadly within the range of established models. Where they fall outside it, the diagnostics are mostly about cloud and moisture, and their response to a 5 K warming agrees less well with RCEMIP than Smagorinsky's does.

<figure class="fn-figure fn-wide">
  <div class="fn-frame fn-frame-tight">
    <img
      src="{{ '/assets/img/blog/2026-12-month-in-the-loop/cloud-renders-month.jpg' | relative_url }}"
      alt="Grid of 3-D cloud renders for Smagorinsky, Ri-MLP and Q4-MLP at days 1, 5, 17 and 29.75"
      loading="lazy"
      data-zoomable
    >
  </div>
  <figcaption>
    <span class="fn-fignum">Figure 3</span> The same ensemble member on days 1, 5, 17 and 29.75. Each closure grows deep convection out of the same
    spin-up cloud deck; later in the month both networks make more low cloud than Smagorinsky. Only one member is shown, so treat it as an
    illustration rather than a statistic. White marks liquid cloud, blue-white ice and snow, and grey rain; cloud above 8 km is drawn fainter.
    <span class="fn-credit">Renders: S. K. Panda, made with monc-render3d from MONC output.</span>
  </figcaption>
</figure>

<div class="fn-callout fn-callout-insight">
  <p class="fn-callout-title">Why the small training set matters</p>
  <p>
    Under 5% of the grid points, all from the first few hours of two runs, were enough for networks that survive a month, carry over to new grids
    and climates, and keep the reference mean temperature and humidity. A learned closure does not need the full 3-D output of long simulations if the
    sample is chosen with care. That makes it realistic to learn more ambitious closures too, such as dynamic schemes that estimate their coefficients
    from the resolved flow, or prognostic schemes that carry subgrid turbulent kinetic energy from one time step to the next.
  </p>
</div>

## <span class="fn-num">06</span> Where physics guidance earns its keep {#physics}

Comparing two free-running simulations mixes up two things: the closure itself and the different weather each run happens to develop. To pull them apart, I also fed both networks the states of Smagorinsky-driven runs for ten days in three climates and compared what each would have done. **In all twelve combinations of climate and averaging window, the Ri-MLP matched Smagorinsky's eddy viscosity more closely than the Q4-MLP**, and it matched the subgrid heat flux more closely as well.

Physics guidance also helps as conditions drift away from the training data. Offline, on mature convection at days 25–30, weeks after the sampled period, the Ri-MLP keeps the skill it shows on spin-up states (KGE of 0.58), whereas the Q4-MLP drops from 0.67 to 0.33. In coupled runs, the Ri-MLP also tolerates longer model time steps late in the month: on a node with four GPUs it reached 32 simulated days per wall-clock day, against 26 for the data-driven network and for Smagorinsky on 64 CPU cores.

<figure class="fn-figure">
  <div class="fn-frame">
    <img
      src="{{ '/assets/img/blog/2026-12-month-in-the-loop/physics-vs-data.png' | relative_url }}"
      alt="Dot plot: in all six tests the physics-guided Ri-MLP scores higher than the data-driven Q4-MLP at reproducing Smagorinsky's mixing"
      loading="lazy"
      data-zoomable
    >
  </div>
  <figcaption>
    <span class="fn-fignum">Figure 4</span> How well each network reproduces Smagorinsky's mixing. Offline: viscosity in the active turbulence of the
    shallow-cumulus case (R²) and on mature convection (KGE). Coupled: viscosity in three climates and subgrid heat flux, with both networks given
    Smagorinsky's own states for ten days (KGE). Each point is a single trained network.
    <span class="fn-credit">Chart redrawn for this post from the values in the author's original figure.</span>
  </figcaption>
</figure>

<div class="fn-callout fn-callout-caveat">
  <p class="fn-callout-title">Necessary, not sufficient</p>
  <p>
    Physics guidance makes the network a more faithful map from the resolved state to the subgrid mixing. On its own, though, it does not bring the
    month-long climate any closer to the reference. That needed the fixes in the next section.
  </p>
</div>

## <span class="fn-num">07</span> The drift that remains, and a fix that learns on the fly {#drift}

Over the last five days of the month, every emulated run differs from Smagorinsky in all six quantities I fixed in advance, and the differences come back with the same sign and size on the second cluster. They all point the same way, towards stronger subgrid mixing: more extensive and lower liquid cloud, less resolved kinetic energy, slightly warmer air near the surface and a moister column. Because Smagorinsky is itself an approximation, I describe these as departures from a reference rather than as errors.

One cause is now clear, and it comes down to zeros. In strongly stable air, Smagorinsky sets the coefficients to exactly zero, and that is the target for 58% of the training points. A network whose last layer is linear cannot output an exact zero, so the emulators leave a faint trace of mixing almost everywhere. Over weeks this small bias builds up, most of all in the stratosphere above the convection. The general lesson: when a target is often exactly zero, the output layer has to be able to produce that zero by construction.

<figure class="fn-figure">
  <div class="fn-frame">
    <img
      src="{{ '/assets/img/blog/2026-12-month-in-the-loop/exact-zero-schematic.png' | relative_url }}"
      alt="Schematic: the standard scheme's mixing coefficient falls to exactly zero beyond Ri = 0.25, while a network with a linear output layer levels off just above zero"
      loading="lazy"
      data-zoomable
    >
  </div>
  <figcaption>
    <span class="fn-fignum">Figure 5</span> Why a small bias appears. Beyond the critical Richardson number the standard scheme switches mixing off
    exactly; a network with a linear output layer can only approach zero. <span class="fn-credit">Schematic drawn for this post, not model output.</span>
  </figcaption>
</figure>

To deal with this, I turned one of the coupling routes into an online-learning pipeline. MONC runs driven by Smagorinsky stream their states and coefficients to a GPU, which fine-tunes the network while the simulations are still going, with no training data written to disk. Three changes made the difference: an output layer that can return exact zeros, rehearsal on the original training data, and a loss computed on the logarithm of the coefficient. With them, mixing in stable air fell from 2.0–2.8 times Smagorinsky's to 0.8–1.3 times in every case tested, warmer climates included, and the physics-guided network ended up closest to the reference in all four cases.

<figure class="fn-figure">
  <div class="fn-frame">
    <img
      src="{{ '/assets/img/blog/2026-12-month-in-the-loop/finetune-slopes.png' | relative_url }}"
      alt="Slope chart: for both networks and all four cases, stable-air mixing relative to Smagorinsky drops from about 2 to 2.8 times before fine-tuning to about 0.8 to 1.3 times after it"
      loading="lazy"
      data-zoomable
    >
  </div>
  <figcaption>
    <span class="fn-fignum">Figure 6</span> Mixing in stable air relative to Smagorinsky, on a simulation held out from training, for each network as
    first coupled (open markers) and after online fine-tuning (filled markers).
    <span class="fn-credit">Chart redrawn for this post from the author's original figure (values read to two decimal places).</span>
  </figcaption>
</figure>

Two constraints applied while the network runs hold the remaining drift in check. Capping the mixing length keeps the upper levels within 0.3 K of their starting temperature over 30 days. And because the Ri-MLP predicts the stability regime as well as the coefficients, its own regime prediction can switch mixing off in the most stable air. Across ten month-long runs, this regime gate removed the upper-level cooling, a remedy that exists only because of the multi-task design. Neither constraint removes every difference, and both are now being tested together with the retrained networks.

## <span class="fn-num">08</span> Five lessons for learned components in scientific models {#lessons}

<ol class="fn-lessons">
  <li>
    <strong>Borrow the physics the host already trusts.</strong> If the existing closure depends on static stability, the network should too, and
    related quantities are best predicted together.
  </li>
  <li>
    <strong>Design the training sample instead of just collecting it.</strong> Stratified sampling of a few per cent of the domain was enough for
    stable month-long runs.
  </li>
  <li><strong>Test under shifts, not only random splits.</strong> Change the regime, the grid spacing and the climate.</li>
  <li><strong>Run long, and run it twice.</strong> Some errors only show up after several days, so couple for weeks and replicate the runs.</li>
  <li>
    <strong>Compare on identical states.</strong> Giving both networks the reference model's own states is what revealed the value of physics
    guidance.
  </li>
</ol>

## <span class="fn-num">09</span> What comes next {#next}

Next on the list: finish the comparison against the second reference closure and against a higher-resolution simulation, find out whether networks trained on more varied data keep their gains through a month of coupling, and get the coupling code ready for an open release. A journal article on the coupled results is being prepared for the _Journal of Advances in Modeling Earth Systems_ (JAMES), and I plan to submit my thesis in spring 2027.

If you work on learned parameterisations, hybrid modelling or Fortran–Python coupling, I would be glad to [hear from you on LinkedIn](https://www.linkedin.com/in/sambit-kumar-panda-jarvis15).

<aside class="fn-credits">
  <p class="fn-callout-title">Credits and notes</p>
  <ul>
    <li>
      Supervision: Todd Jones, Muhammad Shahzad, Bryan Lawrence (NCAS) and Anna-Louise Ellis (Met Office). Simulations ran on JASMIN and on the
      University of Reading's RACC2 cluster.
    </li>
    <li>The month-long animation and Figure 3: S. K. Panda, rendered from MONC output with monc-render3d (open source).</li>
    <li>
      Figures 4 and 6: redrawn for this site from the values in the author's own figures. Figures 1, 2 and 5: made for this post; Figures 1 and 5
      use synthetic or schematic data, not model output.
    </li>
    <li>No third-party or stock images are used on this page.</li>
    <li>
      A separate article on this work, written for the AFESP Doctoral Training Programme, has been shared with the programme for its website. This post
      is an independent version written for this site.
    </li>
  </ul>
</aside>

## References

<ul class="fn-refs">
  <li>
    Atkinson, J. et al. (2025). FTorch: a library for coupling PyTorch models to Fortran. <em>Journal of Open Source Software</em> 10(107), 7602.
    <a href="https://doi.org/10.21105/joss.07602">doi:10.21105/joss.07602</a>
  </li>
  <li>
    Brown, N. et al. (2015). A highly scalable Met Office NERC Cloud model. <em>Proceedings of EASC 2015</em>, Edinburgh, 132–137.
    <a href="https://arxiv.org/abs/2009.12849">arXiv:2009.12849</a>
  </li>
  <li>
    Efstathiou, G. A. (2023). Dynamic subgrid turbulence modeling for shallow cumulus convection simulations beyond LES resolutions.
    <em>Journal of the Atmospheric Sciences</em> 80(6), 1519–1545. <a href="https://doi.org/10.1175/JAS-D-22-0132.1">doi:10.1175/JAS-D-22-0132.1</a>
  </li>
  <li>
    Lilly, D. K. (1962). On the numerical simulation of buoyant convection. <em>Tellus</em> 14(2), 148–172.
    <a href="https://doi.org/10.3402/tellusa.v14i2.9537">doi:10.3402/tellusa.v14i2.9537</a>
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
    Partee, S. et al. (2022). Using machine learning at scale in numerical simulations with SmartSim: an application to ocean climate modeling.
    <em>Journal of Computational Science</em> 62, 101707. <a href="https://doi.org/10.1016/j.jocs.2022.101707">doi:10.1016/j.jocs.2022.101707</a>
  </li>
  <li>
    Reid, H. and Met Office (2025). ENNUF: Easy Neural Networks for Use in Fortran, version 1.1.0 [software].
    <a href="https://github.com/MetOffice/ennuf">github.com/MetOffice/ennuf</a>
  </li>
  <li>
    Smagorinsky, J. (1963). General circulation experiments with the primitive equations: I. The basic experiment. <em>Monthly Weather Review</em>
    91(3), 99–164. <a href="https://doi.org/10.1175/1520-0493(1963)091%3C0099:GCEWTP%3E2.3.CO;2">doi:10.1175/1520-0493(1963)091&lt;0099:GCEWTP&gt;2.3.CO;2</a>
  </li>
  <li>
    Wing, A. A. et al. (2018). Radiative–convective equilibrium model intercomparison project. <em>Geoscientific Model Development</em> 11(2), 793–813.
    <a href="https://doi.org/10.5194/gmd-11-793-2018">doi:10.5194/gmd-11-793-2018</a>
  </li>
</ul>

## Code and data

<div class="fn-links">
  <a href="https://github.com/pandasambit15/mtl-ml-sgs-ieee-wcci-ijcnn2026"><i class="fa-brands fa-github"></i> IJCNN 2026 code</a>
  <a href="https://github.com/pandasambit15/pasc26-sgs-ml"><i class="fa-brands fa-github"></i> PASC '26 code</a>
  <a href="https://doi.org/10.5281/zenodo.20140433"><i class="fa-solid fa-database"></i> PASC '26 data (Zenodo)</a>
  <a href="https://github.com/pandasambit15/monc-render3d"><i class="fa-solid fa-cube"></i> monc-render3d</a>
</div>
