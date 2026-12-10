# Science cases for the WCC slitless grating

> **Under development.** The grating design (line density, blaze wavelengths, passbands, coatings) and its
> throughput are still being defined. Every number here is provisional and will change with them.

What the two-zone R ≈ 20 grating of the WCC trade study (G. Fűrész, 2026-11-16) can do, on the IMX455 and on
the HWK4123. Built on `wcc_etc.GratingSimulation` (see `../09_slitless_grating.ipynb` for the model itself) and
on `lazuli-obs` for the sky through the orbit.

| Notebook | Question | Result |
|---|---|---|
| `01_blue_red_and_sensor.ipynb` | When is each half viable, on which sensor, and against five filter sensors? | Blue half: AB 25.9 (IMX455) / 26.9 (HWK4123) in every band in 30 min. Red half: z stops at 24.5 on the IMX455, 26.1 on the HWK4123. Faster than five filters to AB 23.8 / 25.3. |
| `02_noise_regimes.ipynb` | What limits the depth, and how sensitive is it? | IMX455: read noise (600 s frames gain 0.7-0.9 mag). HWK4123: sky and dark current (10× zodi costs 0.85 mag; dark ×3 costs 0.38 mag). |
| `03_scattered_light_and_orbits.ipynb` | What do scattered light and the orbit cost? (`lazuli-obs`, three orbits, one year) | Usable 35-40% of the year on the 9.1 d orbits, 39-43% on the 2:1 TESS-like orbit; visible 57%. |
| `04_transients.ipynb` | Type Ia supernovae, kilonovae, tidal disruption events | SNe Ia in five bands to z ≈ 0.5, 4-5× more per 100 h than filters at z = 0.3. Kilonovae: five bands for two days inside the O5 range, red half for a week (HWK4123). |
| `05_exoplanet_transits.ipynb` | Bright-star precision and the transit-slope yield | 20 ppm per hour in g at V = 12. Scattering slope at 5σ in two transits for 675 planets (HWK4123 low gain), 228-251 otherwise. Expected transmission spectra from lazuli-exo models: clear against flat at 12-75σ in one transit per half for the giant showcase planets. |
| `06_emission_lines.ipynb` | Line flux and equivalent-width limits | 2.5-5 × 10⁻¹⁷ erg s⁻¹ cm⁻² in 30 min (HWK4123); 10 Å equivalent width at AB = 22. |

Each notebook writes its figures to `figures/` (not tracked).

## Running

Needs `wcc-etc` at PR #131 or later, `lazuli-obs` (notebook 3), and `lazuli-exo` (notebook 5). Each notebook
tries to load the `gks` matplotlib style. If the style is missing, it warns and uses the matplotlib default.
`lazuli-obs` is not on PyPI; install it from a clone next to `wcc-etc`:

```sh
gh repo clone schmidt-observatories/lazuli-obs ../lazuli-obs   # from the wcc-etc root
.venv/bin/python -m pip install -e ../lazuli-obs
```

Then run the notebooks:

```sh
cd notebooks/grating
jupyter nbconvert --to notebook --execute --inplace 0*.ipynb
```

- `gratingcases.py` holds the shared closed-form noise model (`BandModel`, `FilterModel`), the cached
  lazuli-obs timelines, and `transmission_spectrum(planet, vmag, ...)`: the lazuli-exo model spectrum of a
  planet at the grating's resolution elements with its error bars.
- The five-filter baseline is theoretical. The HWK4123 has no r filter installed and `qcmos:r` is not a
  public wcc-etc band, so `FilterModel("qcmos", "r")` reads the retained historical curve
  `wcc_hwk_r_throughput.csv` (`gratingcases.HISTORICAL_FILTER_THROUGHPUTS`).
- `data/timeline_*.csv.gz` are those timelines (48 directions, every 8 h, one year per orbit). They are not
  tracked: the first run of notebook 3 computes them, about a minute per orbit.
- `data/transiting_planets.csv` is the NASA Exoplanet Archive composite table of transiting planets, downloaded
  2026-11-25.

## Assumptions that matter

- Diffraction-limited PSF with 10 mas jitter and no static wavefront error: absolute depths are 0.1-0.4 mag
  deeper than the memo's.
- Sensor configurations of wcc-etc: IMX455 3.04 e⁻ read noise and 0.0031 e⁻/s/px at 0 °C; HWK4123 0.50 e⁻ and
  0.05 e⁻/s/px in high gain (550 e⁻ usable range), 4.66 e⁻ and a 7500 e⁻ well in low gain.
- Frames of 60 s, or shorter to keep the brightest pixel at half the well. No FSM scan, no dead time.
- Not modelled: host-galaxy light, crowding and order overlap, calibration floors, extended sources.
