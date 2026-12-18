---
layout: about
title: about
permalink: /
subtitle: PhD Researcher, <a href='https://www.reading.ac.uk/'>University of Reading</a> · Physics-guided machine learning for atmospheric turbulence

profile:
  align: right
  image: prof_pic.jpg # put your photo at assets/img/prof_pic.jpg
  image_circular: false
  more_info: >
    <p>Department of Computer Science</p>
    <p>University of Reading</p>
    <p>Reading, United Kingdom</p>

selected_papers: true # lists the papers marked selected={true} in _bibliography/papers.bib
social: true # shows the icons from _data/socials.yml at the bottom of the page

announcements:
  enabled: true # shows items from the _news folder
  scrollable: true
  limit: 6

latest_posts:
  enabled: false # switch to true once the first blog post is published
  scrollable: true
  limit: 3
---

<div class="chips">
  <span>Physics-guided ML</span>
  <span>Turbulence &amp; LES</span>
  <span>SGS parameterization</span>
  <span>Weather radar</span>
  <span>Nowcasting</span>
  <span>Space weather</span>
</div>

I am a PhD researcher in Computer Science at the University of Reading, in the first cohort of the **AFESP Doctoral Training Programme**, which is run jointly with the Met Office, NCAS and ECMWF.

My research develops **physics-guided machine learning for subgrid-scale (SGS) turbulence parameterization** in the Met Office NERC Cloud Model (MONC), a large-eddy simulation code. The goal is to replace the classical Smagorinsky–Lilly closure with neural emulators that are fast, physically consistent and stable when they run inside the host model. My multi-task framework raised emulation skill from R² = 0.36 for a CNN baseline to R² = 0.86, validated on more than 130 million samples, and I am now coupling these closures online into MONC through FTorch.

Before my PhD, I spent more than six years (2017–2023) as a Scientist/Engineer at ISRO's **Space Applications Centre** in Ahmedabad, working on weather radar, satellite remote sensing and nowcasting. Work I contributed to there is in operational use: the IMD-HRRR rapid-refresh forecasting system was transferred to the India Meteorological Department, and satellite- and radar-based nowcasting algorithms I helped develop run at SAC-ISRO and IMD. Earlier, I worked at the CSIR Fourth Paradigm Institute on an Indo-French carbon-cycle monitoring project, and I trained in physics and astrophysics (MSc, Pondicherry University, Gold Medal).

I am interested in where physical understanding and machine learning meet: turbulence and convection, weather radar, nowcasting and space weather. I also mentor junior researchers in my doctoral programme.

I expect to submit my thesis in April 2027 and am happy to talk about postdoctoral and research scientist roles.

<div class="hero-actions">
  <a class="hero-btn primary" href="/publications/"><i class="fa-solid fa-book-open"></i> Publications</a>
  <a class="hero-btn" href="/projects/"><i class="fa-solid fa-diagram-project"></i> Projects</a>
  <a class="hero-btn" href="/cv/"><i class="fa-solid fa-id-card"></i> CV</a>
  <a class="hero-btn" href="mailto:pandasambit15@gmail.com"><i class="fa-solid fa-envelope"></i> Get in touch</a>
</div>

<div class="hero-stats">
  <div class="stat"><span class="stat-num">6+ yrs</span><span class="stat-label">R&amp;D at ISRO's Space Applications Centre</span></div>
  <div class="stat"><span class="stat-num">13</span><span class="stat-label">peer-reviewed papers and chapters</span></div>
  <div class="stat"><span class="stat-num">0.36 → 0.86</span><span class="stat-label">R² gain from physics-guided multi-task learning</span></div>
  <div class="stat"><span class="stat-num">130M+</span><span class="stat-label">LES samples in validation</span></div>
</div>
