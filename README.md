# Orbital Transfer ($\Delta v$) & $J_2$ Ground-Track Propagator

A pure Python (`NumPy` + `Matplotlib`) astrodynamics tool combining **Hohmann vs. Bi-Elliptic $\Delta v$ transfer analysis** with a **3D ECI 4th-order Runge-Kutta (RK4) propagator** modeling Earth's **$J_2$ oblateness perturbation**.

## Capabilities
- **LEO → GEO Transfer Sizing:** Computes $\Delta v_1$, $\Delta v_2$, total $\Delta v$, and transfer time for a 400 km → 35,786 km Hohmann transfer
- **Transfer Trade Study:** Compares normalized Hohmann vs. Bi-Elliptic $\Delta v / v_{c1}$ across radius ratios $r_2/r_1 \in [1, 24]$, capturing the classic $r_2/r_1 = 11.94$ crossover
- **3D $J_2$ ECI Propagation & Ground Track:** Integrates Cartesian ECI equations of motion with $J_2$ oblateness, transforms to ECEF for wrap-safe ground tracks, and validates 24-hour RAAN nodal regression against analytical secular theory

## Simulation Results

<img src="orbital_analysis.png" alt="Orbital Transfer and J2 Propagation Results" width="780">

## Quick Start

```bash
python orbital_sim.py
```
