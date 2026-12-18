---
layout: page
title: Satellite and radar nowcasting
description: Rainfall nowcasting algorithms in operational use at SAC-ISRO and IMD
img: assets/img/projects/nowcasting.jpg
importance: 2
category: operational
related_publications: true
---

Nowcasting means forecasting the next few hours by extrapolating the latest observations. At ISRO's Space Applications Centre I helped develop satellite- and radar-based nowcasting algorithms that are now **in operational use at SAC-ISRO and the India Meteorological Department**.

- **Satellite nowcasting.** The Hydro-Estimator (HE) nowcast uses INSAT-3DR rainfall estimates to forecast precipitation up to three hours ahead. It was built in the pySTEPS framework, with a sensitivity study of the Lucas–Kanade, Proesmans and DARTS optical-flow methods, and tested on heavy-rainfall cases in north-east India and Kerala {% cite shukla2025satellite %}.
- **Radar nowcasting.** A nowcasting system based on the C-band Doppler weather radar at TERLS, Thiruvananthapuram {% cite chhari2026radar %}.
