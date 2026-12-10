"""Shared helpers for the grating science-case notebooks.

``BandModel`` turns one :class:`wcc_etc.GratingSimulation` (one sensor, one half,
one spectral shape) into closed-form SNR, limiting-magnitude and exposure-time
functions that scale with source brightness, sky brightness, dark current, read
noise and the number of reads. ``FilterModel`` does the same for a WCC imaging
filter, for the grating-against-filters comparisons.
"""

import os
import warnings

import numpy as np
import wcc_etc
from astropy import units as u
from wcc_etc.grating import GRATING_HALVES, GratingSimulation
from wcc_etc.io import get_sensor_config

__all__ = [
    "BANDS",
    "BAND_COLORS",
    "HALVES",
    "HISTORICAL_FILTER_THROUGHPUTS",
    "SENSORS",
    "SENSOR_COLORS",
    "SUB_EXPOSURE_S",
    "ZODI_V",
    "BandModel",
    "FilterModel",
    "filter_simulation",
    "flat_scene",
    "models",
    "reads_for",
]

SENSORS = {"zwo": "IMX455", "qcmos": "HWK4123"}
SENSOR_COLORS = {"zwo": "#00798c", "qcmos": "#d1495b"}
# Baseline filters with no public sensor band: (kind, band) -> retained throughput CSV.
# The HWK4123 has no r filter installed; its curve is kept for theoretical comparisons.
HISTORICAL_FILTER_THROUGHPUTS = {("qcmos", "r"): "wcc_hwk_r_throughput.csv"}
HALVES = ("blue", "red")
BANDS = {half: tuple(GRATING_HALVES[half]["bands"]) for half in HALVES}
BAND_COLORS = {
    "u": "#6a4c93",
    "g": "#30638e",
    "r": "#66a182",
    "i": "#edae49",
    "z": "#d1495b",
}
ZODI_V = 22.5  # V mag/arcsec^2 of the wcc-etc default zodi
SUB_EXPOSURE_S = 60.0  # memo: one read per 60 s


def reads_for(time, sub=SUB_EXPOSURE_S):
    """Number of reads of an exposure: one per ``sub`` seconds, at least one."""
    return np.maximum(1, np.ceil(np.asarray(time, dtype=float) / sub))


def flat_scene(mag=20.0, background_mag=ZODI_V):
    """A source flat in f_nu at AB ``mag`` on the default zodi."""
    return wcc_etc.get_scene(
        "flat",
        mag=mag,
        bandpass="sdss_r",
        magsys="abmag",
        background_prop={"mag": background_mag},
    )


def magnitude(element):
    """Magnitude of a scene element as a float (None if it has none)."""
    mag = None if element is None else element.mag
    return None if mag is None else float(getattr(mag, "value", mag))


class NoiseModel:
    """SNR = a s t / sqrt((tot s + npix (sky f + dark)) t + npix rn^2 n_reads).

    ``s`` scales the source (``dmag`` magnitudes fainter than the scene it was
    built from) and ``f`` scales the sky (``sky_mag`` in V mag/arcsec^2 against
    the sky the model was built with). Subclasses fill, per band, ``a`` (signal
    e-/s), ``tot`` (source-driven variance e-/s), ``npix`` (effective noise
    pixels), ``sky`` (e-/s/pixel) and ``peak`` (brightest pixel, e-/s).
    """

    def terms(self, band, dmag=0.0, sky_mag=None, dark=None, read_noise=None):
        p = self.bands[band]
        s = 10 ** (-0.4 * np.asarray(dmag, dtype=float))
        f = 1.0 if sky_mag is None else 10 ** (-0.4 * (sky_mag - self.sky_mag))
        dark = self.dark if dark is None else dark
        rn = self.read_noise if read_noise is None else read_noise
        A = p["a"] * s
        B = p["tot"] * s + p["npix"] * (p["sky"] * f + dark)
        return A, B, p["npix"] * rn**2

    def snr(self, band, time, n_reads=None, **kw):
        """SNR of ``band`` in a total ``time`` (s); see ``frame_time`` for the reads."""
        A, B, c = self.terms(band, **kw)
        n = self.reads(time, kw.get("dmag", 0.0)) if n_reads is None else n_reads
        return A * time / np.sqrt(B * time + c * n)

    def variance_budget(self, band, time, n_reads=None, **kw):
        """Fractions of the variance from source, sky, dark and read noise."""
        p = self.bands[band]
        kw_dark = self.dark if kw.get("dark") is None else kw["dark"]
        A, B, c = self.terms(band, **kw)
        n = self.reads(time, kw.get("dmag", 0.0)) if n_reads is None else n_reads
        s = 10 ** (-0.4 * np.asarray(kw.get("dmag", 0.0), dtype=float))
        parts = {
            "source": p["tot"] * s * time,
            "dark": p["npix"] * kw_dark * time + 0 * s,
            "read": c * n + 0 * s,
        }
        parts["sky"] = B * time - parts["source"] - parts["dark"]
        total = B * time + c * n
        return {k: v / total for k, v in parts.items()}

    def time_to_snr(self, band, snr, **kw):
        """Total time (s) to reach ``snr``, read out as in ``frame_time``."""
        A, B, c = np.broadcast_arrays(*self.terms(band, **kw))
        n = np.ones_like(A)
        with np.errstate(divide="ignore", invalid="ignore"):
            for _ in range(8):  # reads depend on the time: iterate to a fixed point
                root = np.sqrt(B**2 + 4 * A**2 * c * n / snr**2)
                time = snr**2 * (B + root) / (2 * A**2)
                finite = np.where(np.isfinite(time), time, 1)
                n = np.maximum(n, self.reads(finite, kw.get("dmag", 0.0)))
        return time

    def limiting_mag(self, band, time, snr=5.0, n_reads=None, **kw):
        """Magnitude (of the scene's system) that reaches ``snr`` in ``time``."""
        p = self.bands[band]
        _, B0, c = self.terms(band, dmag=np.inf, **kw)
        n = reads_for(time) if n_reads is None else n_reads
        # snr^2 (tot s t + B0 t + c n) = (a s t)^2, solved for s
        qa, qb, qc = (p["a"] * time) ** 2, -(snr**2) * p["tot"] * time, -(snr**2) * (
            B0 * time + c * n
        )
        s = (-qb + np.sqrt(qb**2 - 4 * qa * qc)) / (2 * qa)
        return self.mag - 2.5 * np.log10(s)

    def frame_time(self, dmag=0.0, fill=0.5):
        """Sub-exposure (s): 60 s, or shorter to keep the peak below ``fill`` well."""
        return np.minimum(SUB_EXPOSURE_S, fill * self.saturation_time(dmag=dmag))

    def reads(self, time, dmag=0.0):
        """Number of frames of a total ``time`` at the ``frame_time`` of the source."""
        return reads_for(time, self.frame_time(dmag))

    def saturation_time(self, band=None, dmag=0.0, sky_mag=None):
        """Frame time (s) at which the brightest pixel fills the well."""
        s = 10 ** (-0.4 * np.asarray(dmag, dtype=float))
        return self.saturation_e / (self.peak * s)


class BandModel(NoiseModel):
    """Closed-form grating SNR for one sensor, half and spectral shape."""

    def __init__(
        self, kind, half, scene=None, gain_mode=None, bands=None, **grating_kwargs
    ):
        """``bands`` ({name: (lo_nm, hi_nm)}) replaces the u, g, r / i, z boxes."""
        scene = flat_scene() if scene is None else scene
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g = GratingSimulation.from_sensor_and_scene(
                kind, scene, half=half, gain_mode=gain_mode, **grating_kwargs
            )
            if bands is not None:
                g.design = {**g.design, "bands": dict(bands)}
            coeff = g.band_coefficients(1)
            sky = g.background_rate_per_pix()
            self.peak = float(g.rate_image().max())
        sensor = g.sim.sensor
        self.grating = g
        self.kind, self.half = kind, half
        self.mag = magnitude(scene.source) or 0.0  # 0 for sources without one
        self.sky_mag = magnitude(scene.background)
        self.dark = sensor.dark_current.to_value(u.electron / (u.s * u.pix))
        self.read_noise = sensor.read_noise.to_value(u.electron / u.pix)
        self.saturation_e = sensor.saturation_e.to_value(u.electron)
        self.bands = {}
        for band, (A, B, C) in coeff.items():
            npix = C / self.read_noise**2
            self.bands[band] = {
                "a": A,
                "tot": B - npix * (sky + self.dark),
                "npix": npix,
                "sky": sky,
            }


def filter_simulation(kind, band, scene, gain_mode=None):
    """A filter-image ``Simulation``, including the historical-only baseline filters.

    The HWK4123 has no r filter installed, so ``qcmos:r`` is not a public sensor
    band. The five-filter baseline of these trade studies is theoretical, though,
    and keeps a qCMOS r filter: its throughput comes from the retained historical
    curve, on the same qCMOS sensor configuration every other qCMOS band uses.
    """
    curve = HISTORICAL_FILTER_THROUGHPUTS.get((kind, band))
    if curve is None:
        return wcc_etc.Simulation.from_sensor_and_scene(
            f"{kind}:{band}", scene, gain_mode=gain_mode
        )
    # Any public band of the same sensor gives the base config; only the
    # throughput path depends on the band.
    config = get_sensor_config(kind, "g", gain_mode=gain_mode)
    config["sensor"]["path_total_throughput"] = os.path.join(
        "throughput", "20260304_wcc_throughputs", curve
    )
    sim = wcc_etc.Simulation.from_config(config)
    sim.set_scene(scene)
    return sim


class FilterModel(NoiseModel):
    """Closed-form imaging SNR in one WCC filter (in-focus Airy aperture)."""

    def __init__(self, kind, band, scene=None, gain_mode=None):
        scene = flat_scene() if scene is None else scene
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sim = filter_simulation(kind, band, scene, gain_mode=gain_mode)
            rates = sim._countrates_in_aperture(units="e/s", as_dict=True)
            npix = sim.psf_profile["num_psf_pixels"]
            self.peak = sim.get_peak_pixel(1.0, units="e-").value
        npix = float(getattr(npix, "value", npix))
        sensor = sim.sensor
        self.sim = sim
        self.kind = kind
        self.mag = magnitude(scene.source)
        self.sky_mag = magnitude(scene.background)
        self.dark = sensor.dark_current.to_value(u.electron / (u.s * u.pix))
        self.read_noise = sensor.read_noise.to_value(u.electron / u.pix)
        self.saturation_e = sensor.saturation_e.to_value(u.electron)
        a = rates["source"].to_value(u.electron / u.s)
        sky = rates["background"].to_value(u.electron / u.s) / npix
        self.bands = {band: {"a": a, "tot": a, "npix": npix, "sky": sky}}


def models(scene=None, **kwargs):
    """``{(kind, half): BandModel}`` for both sensors and both halves."""
    return {
        (kind, half): BandModel(kind, half, scene, **kwargs)
        for kind in SENSORS
        for half in HALVES
    }


# ------------------------------------------------------------ sky through the orbit
NAMED_FIELDS = {
    "COSMOS": (150.1, 2.2),
    "CDFS": (53.1, -27.8),
    "ELAIS-S1": (9.45, -44.0),
    "EDF-N": (269.73, 66.01),
    "N ecliptic pole": (270.0, 66.56),
    "S ecliptic pole": (90.0, -66.56),
}
ORBIT_SPAN = ("2029-03-08", "2030-02-28")  # common to the three bundled orbits


def sky_fields(n=42):
    """Named fields plus ``n`` directions spread evenly over the sky."""
    k = np.arange(n) + 0.5
    dec = np.degrees(np.arcsin(1 - 2 * k / n))
    ra = np.degrees(np.pi * (1 + 5**0.5) * k) % 360
    fields = dict(NAMED_FIELDS)
    fields.update({f"sky{i:02d}": (r, d) for i, (r, d) in enumerate(zip(ra, dec))})
    return fields


def sky_timeline(orbit, step_hours=8.0, zodi="sky"):
    """Year-long lazuli-obs timeline of ``sky_fields`` on ``orbit`` (cached).

    One row per field and epoch: visibility, the scattered light over the zodi
    and the background (zodi + scattered light) in V mag/arcsec^2.
    """
    from pathlib import Path

    import pandas as pd
    from lazuli_obs import visibility

    path = Path(__file__).parent / "data" / f"timeline_{orbit}_{zodi}.csv.gz"
    if path.exists():
        return pd.read_csv(path, parse_dates=["time"])
    fields = sky_fields()
    ra, dec = np.array(list(fields.values())).T
    with warnings.catch_warnings(), visibility.use_orbit(orbit):
        warnings.simplefilter("ignore")
        timeline = visibility.get_timeline(
            ra, dec, *ORBIT_SPAN, step_hours=step_hours, band="V", zodi=zodi,
            names=list(fields),
        )
    timeline.to_csv(path, index=False)
    return timeline


# ------------------------------------------------- transmission spectra (lazuli-exo)
STAR_TEMPLATES = {"G2V": 5800, "K2V": 4900, "K5V": 4400, "M0V": 3850, "M2V": 3550}
PASSBANDS = {"blue": (350.0, 700.0), "red": (600.0, 1100.0)}
ATMOSPHERE_KEYS = (
    "T_eq_K", "R_p_RJ", "M_p_MJ", "R_s_RSun", "log_met", "c_to_o", "mu",
    "log_P_cloud_bar", "log_a_haze", "haze_slope",
)  # fmt: skip
V_REF = 10.0


def grating_elements(half, resolution=20.0):
    """``{name: (lo_nm, hi_nm)}``: the passband of ``half`` cut into elements of
    width ``wavelength / resolution`` (one resolution element at R = 20)."""
    lo, hi = PASSBANDS[half]
    edges = lo * np.exp(np.arange(int(np.log(hi / lo) * resolution) + 1) / resolution)
    return {f"{a:.0f}": (a, b) for a, b in zip(edges[:-1], edges[1:])}


def model_depth(planet, wave_nm):
    """lazuli-exo model transit depth of ``planet`` (its parameter dict) at ``wave_nm``."""
    from lazuli_exo import atmosphere

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        depth, _ = atmosphere.transmission_depth(
            np.asarray(wave_nm, dtype=float) / 1000.0,
            **{k: planet[k] for k in ATMOSPHERE_KEYS if k in planet},
        )
    return depth


_element_models = {}


def element_model(kind, half, gain_mode, template, resolution):
    """BandModel of a V = 10 star of ``template`` in resolution elements (cached)."""
    key = (kind, half, gain_mode, template, resolution)
    if key not in _element_models:
        scene = wcc_etc.get_scene(template, mag=V_REF, bandpass="johnson_v")
        _element_models[key] = BandModel(
            kind, half, scene, gain_mode=gain_mode,
            bands=grating_elements(half, resolution),
        )  # fmt: skip
    return _element_models[key]


def transmission_spectrum(
    planet, vmag, kind="qcmos", gain_mode="low", n_transits=1, resolution=20.0,
    template=None, baseline=1.0,
):  # fmt: skip
    """Expected grating transmission spectrum of a transiting planet.

    Parameters
    ----------
    planet : dict
        lazuli-exo parameters: ``lazuli_exo.presets.showcase(name, scenario)``
        or by hand (T_eq_K, R_p_RJ, M_p_MJ, R_s_RSun, teff_K, t14_s and the
        atmosphere knobs log_met, c_to_o, mu, log_P_cloud_bar, log_a_haze,
        haze_slope).
    vmag : float
        V magnitude of the host (the star is a Pickles template in V).
    kind, gain_mode : str
        Sensor (``"zwo"``, ``"qcmos"``) and its gain mode.
    n_transits : int
        Transits observed **on each half** (the halves are not simultaneous).
    resolution : float
        Binning; 20 is one resolution element per point.
    template : str, optional
        Pickles template; default the one closest to ``planet["teff_K"]``.
    baseline : float
        Out-of-transit time in units of the transit duration.

    Returns
    -------
    DataFrame, one row per element: ``half, wave_nm, lo_nm, hi_nm, depth``
    (model, averaged over the element), ``depth_err`` (photon, sky, dark and
    read noise; no systematic floor) and ``held`` (False where the star
    saturates the shortest frame, so the FSM scan would be needed).
    """
    import pandas as pd

    if template is None:
        template = min(
            STAR_TEMPLATES, key=lambda t: abs(STAR_TEMPLATES[t] - planet["teff_K"])
        )
    fine = np.arange(PASSBANDS["blue"][0], PASSBANDS["red"][1] + 0.5, 1.0)
    fine_depth = model_depth(planet, fine)  # one model evaluation for all elements
    rows = []
    for half in HALVES:
        m = element_model(kind, half, gain_mode, template, resolution)
        dmag = vmag - V_REF
        min_frame = m.grating.sim.sensor.meta["min_frame_time"]
        held = bool(0.5 * m.saturation_time(dmag=dmag) >= min_frame)
        for name, (lo, hi) in grating_elements(half, resolution).items():
            snr = float(m.snr(name, planet["t14_s"], dmag=dmag))
            inside = (fine >= lo) & (fine <= hi)
            rows.append({
                "half": half, "wave_nm": np.sqrt(lo * hi), "lo_nm": lo, "hi_nm": hi,
                "depth": float(fine_depth[inside].mean()),
                "depth_err": np.sqrt(1 + 1 / baseline) / snr / np.sqrt(n_transits),
                "held": held,
            })  # fmt: skip
    return pd.DataFrame(rows)


def scenario_significance(spectrum, other_depth):
    """Sigma at which ``spectrum`` is told from another model on the same elements,
    with a free depth offset per half (the halves come from different transits)."""
    chi2 = 0.0
    for _, sub in spectrum.assign(other=np.asarray(other_depth)).groupby("half"):
        w = 1 / sub.depth_err**2
        diff = sub.depth - sub.other
        chi2 += float((w * (diff - (w * diff).sum() / w.sum()) ** 2).sum())
    return np.sqrt(chi2)
