"""Low-resolution slitless grating in a WCC filter slot.

.. note::
   Under development. The grating design (line density, blaze wavelengths,
   passbands, coatings) and its throughput are still being defined, so the
   defaults and the results here are provisional and will change.

Model of the two-zone R ~ 20 blazed transmission grating of the WCC grating
trade study (G. Furesz, 2026-11-16): a 16-level fused-silica staircase 70 mm in
front of the sensor, 4.414 lines/mm, with one passband per half so that first
and second orders do not overlap:

- ``"blue"``: 350-700 nm behind a 700 nm short-pass coating, blaze 430 nm,
  bands u, g, r;
- ``"red"``: 600-1100 nm behind a 600 nm long-pass coating, blaze 775 nm,
  bands i, z.

The throughput is the ``nofilter`` sensor curve (telescope x WCC contamination
and reserve x detector QE, end of life) times the edge coating times the scalar
diffraction efficiency of the staircase. :class:`GratingSimulation` renders the
dispersed image of the scene source (all requested orders) and extracts
per-band signal-to-noise and the flux-calibrated first-order spectrum in a box
along the first order.

Not modelled: static wavefront error (pass ``psf=`` for a non-Airy PSF), FSM
smear, the +-3.6% dispersion change across the tilted sensor, extended sources.
"""

import dataclasses
import warnings

import numpy as np
from astropy import constants as const
from astropy import units as u
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.signal import fftconvolve
from synphot import units as su

from .psfsim import (
    AiryPSF,
    ImageSimulator,
    SimulatedImage,
    saturation_mask_from_image_e,
    solve_time_for_snr,
)
from .simulation import Simulation

__all__ = [
    "GRATING_HALVES",
    "GratingDevelopmentWarning",
    "GratingSimulation",
    "edge_coating",
    "fused_silica_index",
    "staircase_efficiency",
]

#: Design of each half: blaze wavelength, coating edge (nm; the sign of
#: ``edge_sign`` is +1 for a short-pass, -1 for a long-pass), and the first-order
#: extraction bands in nm.
GRATING_HALVES = {
    "blue": {
        "blaze_nm": 430.0,
        "edge_nm": 700.0,
        "edge_sign": 1,
        "bands": {"u": (350, 395), "g": (400, 550), "r": (555, 690)},
    },
    "red": {
        "blaze_nm": 775.0,
        "edge_nm": 600.0,
        "edge_sign": -1,
        "bands": {"i": (700, 850), "z": (835, 1100)},
    },
}


class GratingDevelopmentWarning(UserWarning):
    """The grating ETC is under development: its design parameters are provisional.

    Silence with ``warnings.simplefilter("ignore", GratingDevelopmentWarning)``.
    """


def fused_silica_index(wave_nm):
    """Refractive index of fused silica (Malitson 1965 Sellmeier)."""
    w2 = (np.asarray(wave_nm, dtype=float) / 1000.0) ** 2
    return np.sqrt(
        1
        + 0.6961663 * w2 / (w2 - 0.0684043**2)
        + 0.4079426 * w2 / (w2 - 0.1162414**2)
        + 0.8974794 * w2 / (w2 - 9.896161**2)
    )


def staircase_efficiency(wave_nm, order, blaze_nm, levels=16):
    """Scalar diffraction efficiency of an M-level staircase blazed grating.

    For a staircase that approximates a 2 pi blaze at ``blaze_nm`` the phase
    depth at another wavelength is ``alpha = blaze [n(wave)-1] / (wave
    [n(blaze)-1])`` periods and the efficiency of order m is (Swanson 1989)::

        sinc^2(m / M) * [sin(pi (alpha - m)) / (M sin(pi (alpha - m) / M))]^2

    which tends to ``sinc^2(alpha - m)`` for a continuous blaze.
    """
    wave_nm = np.asarray(wave_nm, dtype=float)
    alpha = (
        blaze_nm
        * (fused_silica_index(wave_nm) - 1)
        / (wave_nm * (fused_silica_index(blaze_nm) - 1))
    )
    x = np.pi * (alpha - order)
    den = levels * np.sin(x / levels)
    with np.errstate(divide="ignore", invalid="ignore"):
        array_factor = np.where(np.abs(den) < 1e-12, 1.0, np.sin(x) / den) ** 2
    return np.sinc(order / levels) ** 2 * array_factor


def edge_coating(wave_nm, half, peak=0.95, edge_width_nm=15.0):
    """Transmission of the order-sorting edge coating of a half.

    ``peak`` in band, with a logistic edge whose 10-90% width is
    ``edge_width_nm`` (the memo's assumption; no vendor curve yet).
    """
    design = GRATING_HALVES[half]
    scale = edge_width_nm / (2 * np.log(9))
    x = design["edge_sign"] * (np.asarray(wave_nm, dtype=float) - design["edge_nm"])
    return peak / (1 + np.exp(np.clip(x / scale, -50, 50)))


def box_weights(n, center, half_width):
    """Fractional coverage of each of ``n`` pixels by ``center +- half_width``."""
    idx = np.arange(n)
    lo, hi = center - half_width, center + half_width
    return np.clip(np.minimum(idx + 0.5, hi) - np.maximum(idx - 0.5, lo), 0, 1)


class GratingSimulation:
    """ETC for one half of the slitless grating on one WCC sensor.

    Under development: the design parameters are still being defined and the
    defaults are provisional.

    Parameters
    ----------
    simulation : Simulation
        A simulation whose sensor bandpass has no filter (``"zwo:nofilter"`` or
        ``"qcmos:nofilter"``); see :meth:`from_sensor_and_scene`.
    half : str
        ``"blue"`` (350-700 nm; u, g, r) or ``"red"`` (600-1100 nm; i, z).
    orders : tuple of int
        Diffraction orders rendered in the image.
    lines_per_mm, distance_mm, levels : float
        Groove density, grating-to-sensor distance and staircase levels.
    coating_peak, edge_width_nm : float
        In-band transmission and 10-90% edge width of the edge coating.
    psf : PSFSource, optional
        PSF rendered at each wavelength. Default :class:`~wcc_etc.AiryPSF`.
    psf_npix : int
        Side of the (odd) PSF stamp in pixels.
    aperture_mas : float
        Half-width of the extraction box across the dispersion.

    Images are returned with the dispersion along x (pixel rows) for the blue
    half and along y (columns) for the red half, as in the baseline layout.
    """

    def __init__(
        self,
        simulation,
        half="blue",
        orders=(-1, 0, 1, 2),
        lines_per_mm=4.414,
        distance_mm=70.0,
        levels=16,
        coating_peak=0.95,
        edge_width_nm=15.0,
        psf=None,
        psf_npix=65,
        aperture_mas=70.0,
    ):
        if half not in GRATING_HALVES:
            raise ValueError(
                f"half must be one of {sorted(GRATING_HALVES)}, got {half!r}"
            )
        warnings.warn(
            "the grating ETC is under development: its design parameters and "
            "throughput are provisional and results will change",
            GratingDevelopmentWarning,
            stacklevel=2,
        )
        self.sim = simulation
        self.check_scene()
        self.half = half
        self.design = GRATING_HALVES[half]
        self.orders = tuple(int(m) for m in orders)
        self.lines_per_mm = float(lines_per_mm)
        self.distance_mm = float(distance_mm)
        self.levels = int(levels)
        self.coating_peak = float(coating_peak)
        self.edge_width_nm = float(edge_width_nm)
        self.psf = AiryPSF() if psf is None else psf
        self.psf_npix = int(psf_npix) | 1
        self.aperture_mas = float(aperture_mas)
        self.wave_nm = np.arange(300.0, 1100.5, 1.0)  # centres of 1 nm bins

    @classmethod
    def from_sensor_and_scene(cls, kind, scene, half="blue", gain_mode=None, **kwargs):
        """Build from a sensor kind (``"zwo"``/``"imx"`` or ``"qcmos"``) and a Scene."""
        sim = Simulation.from_sensor_and_scene(
            f"{kind.split(':')[0]}:nofilter", scene, gain_mode=gain_mode
        )
        return cls(sim, half=half, **kwargs)

    def check_scene(self):
        """Refuse scenes the grating cannot render (extended elements)."""
        if any(p is not None for p in self.sim.scene.call_down("profile")):
            raise NotImplementedError(
                "extended (profiled) scene elements are not supported by the grating"
            )

    @property
    def cache(self):
        """Derived rates and images, dropped when the simulation changes.

        The simulation replaces its render-cache dict whenever its scene,
        sensor or telescope are set or updated; a new dict means a new state.
        """
        token = self.sim._image_render_bundle_cache
        if getattr(self, "cache_token", None) is not token:
            self.cache_token, self.cache_store = token, {}
        return self.cache_store

    # ---------------------------------------------------------------- geometry
    @property
    def plate_scale_mas(self):
        """Detector plate scale in mas/pixel."""
        sim = self.sim
        return sim.sensor.get_plate_scale(sim.telescope).to("arcsec/pix").value * 1000.0

    @property
    def dispersion_px_per_nm(self):
        """First-order dispersion at the sensor in pixels per nm."""
        pixel_um = self.sim.sensor.pixel_size.value
        return self.distance_mm * self.lines_per_mm * 1e-3 / pixel_um

    def offset_px(self, wave_nm, order=1):
        """Distance from the zeroth-order image along the dispersion, in pixels."""
        return order * self.dispersion_px_per_nm * np.asarray(wave_nm, dtype=float)

    @property
    def resolving_power(self):
        """R = illuminated lines / 1.03 (diffraction-limited, any wavelength)."""
        footprint_mm = self.distance_mm / self.sim.telescope.f_num
        return footprint_mm * self.lines_per_mm / 1.03

    # -------------------------------------------------------------- throughput
    def efficiency(self, order=1, wave_nm=None):
        """Edge coating times staircase efficiency of ``order`` (no telescope/QE)."""
        wave_nm = self.wave_nm if wave_nm is None else wave_nm
        return edge_coating(
            wave_nm, self.half, self.coating_peak, self.edge_width_nm
        ) * staircase_efficiency(wave_nm, order, self.design["blaze_nm"], self.levels)

    def spectral_rates(self):
        """Scene rates before the grating, on ``self.wave_nm``.

        Returns ``(point, sky)``: e-/s/nm of the source plus unresolved
        contaminants, and e-/s/nm/pixel of the surface-brightness elements.
        Each value is the mean over its 1 nm bin, integrated over the native
        wavelength samples of the spectrum, so narrow emission lines keep
        their integrated flux wherever they fall.
        """
        return self.element_rates()[1:]

    def element_rates(self):
        """``(source, point, sky)`` rates; ``point`` includes the source."""
        if "rates" in self.cache:
            return self.cache["rates"]
        self.check_scene()
        sim = self.sim
        pixel_area = (self.plate_scale_mas / 1000.0) ** 2
        area_cm2 = sim.telescope.surface.to_value(u.cm**2)
        edges = np.append(self.wave_nm - 0.5, self.wave_nm[-1] + 0.5)
        grid = np.arange(edges[0], edges[-1] + 0.05, 0.1)
        source = np.zeros_like(self.wave_nm)
        point = np.zeros_like(self.wave_nm)
        sky = np.zeros_like(self.wave_nm)
        sb = sim.scene.call_down("mag_is_surface_brightness", as_dict=True)
        obs = sim.scene.get_observation(
            band=sim.sensor.bandpass, area=pixel_area, as_dict=True
        )
        for name, o in obs.items():
            if o is None:
                continue
            # PHOTLAM = photon / s / cm^2 / Angstrom, after the no-filter bandpass
            # the spectrum's own samples (which resolve its lines) plus a
            # 0.1 nm grid, integrated between the bin edges
            native = [] if o.waveset is None else o.waveset.to_value(u.nm)
            wave = np.unique(np.round(np.concatenate([grid, native]), 6))
            wave = wave[(wave >= edges[0]) & (wave <= edges[-1])]
            flux = o(wave * u.nm, flux_unit=su.PHOTLAM).value * area_cm2 * 10.0
            cumulative = cumulative_trapezoid(flux, wave, initial=0.0)
            rate = np.diff(np.interp(edges, wave, cumulative)) / np.diff(edges)
            if sb.get(name, False):
                sky += rate
            else:
                point += rate
                if name == "source":
                    source += rate
        self.cache["rates"] = (source, point, sky)
        return self.cache["rates"]

    def background_rate_per_pix(self):
        """Sky e-/s/pixel: slitless, so every pixel sees the whole passband.

        All orders land on the sensor and their efficiencies sum to one in
        scalar theory, so only the edge coating applies.
        """
        _, sky = self.spectral_rates()
        coating = edge_coating(
            self.wave_nm, self.half, self.coating_peak, self.edge_width_nm
        )
        return float(trapezoid(sky * coating, self.wave_nm))

    # ------------------------------------------------------------------- image
    def canvas(self):
        """Geometry of the dispersion-along-x image: ``(ny, nx, x0, y0)``.

        ``(x0, y0)`` is the pixel of the zeroth-order image. The canvas spans
        every requested order over the wavelengths the coating passes.
        """
        passed = self.wave_nm[edge_coating(self.wave_nm, self.half) > 1e-3]
        ends = [self.offset_px(w, m) for m in self.orders for w in passed[[0, -1]]]
        pad = self.psf_npix // 2
        x0 = int(np.ceil(-min(ends + [0.0]))) + pad
        nx = x0 + int(np.ceil(max(ends + [0.0]))) + pad + 1
        return self.psf_npix, nx, x0, pad

    def rate_image(
        self, orders=None, psf_step_nm=25.0, source_only=False, oversample=1
    ):
        """Noiseless e-/s image of the point sources, dispersion along x.

        The trace of each ``psf_step_nm`` wavelength bin is laid down at its
        sub-pixel offsets for every order and convolved with the PSF rendered
        at the bin centre (with the telescope jitter). ``source_only`` leaves
        out unresolved contaminants (e.g. a point-like host). For the red half
        the PSF is transposed here, so that :meth:`oriented` returns it in its
        detector orientation.

        ``oversample`` (a positive odd integer k) returns the image on a grid of
        k x k fine pixels per detector pixel, in e-/s per fine pixel, with shape
        ``(k * ny, k * nx)`` for the ``(ny, nx)`` of :meth:`canvas`. The zeroth
        order is on fine pixel ``(k * y0 + k // 2, k * x0 + k // 2)``, the
        centre of detector pixel ``(y0, x0)``. Shifting the fine image by whole
        fine pixels and summing k x k blocks places the source at a sub-pixel
        position on the detector.
        """
        orders = self.orders if orders is None else tuple(orders)
        k = oversample
        if (
            isinstance(k, bool)
            or not isinstance(k, (int, np.integer))
            or k < 1
            or k % 2 == 0
        ):
            raise ValueError(f"oversample must be a positive odd integer, got {k!r}")
        k = int(k)
        key = ("image", orders, float(psf_step_nm), bool(source_only), k)
        if key in self.cache:
            return self.cache[key]
        point = self.element_rates()[0 if source_only else 1]
        self.cache[key] = self.render_rates(point, orders, psf_step_nm, k)
        return self.cache[key]

    def render_rates(self, point, orders, psf_step_nm=25.0, oversample=1):
        """Dispersed image of a point source of ``point`` e-/s/nm on ``self.wave_nm``.

        The rendering behind :meth:`rate_image`, for any spectrum given as
        rates before the grating; not cached.
        """
        k = int(oversample)
        ny, nx, x0, y0 = self.canvas()
        ny, nx = ny * k, nx * k
        ctx = ImageSimulator(self.sim, npix=self.psf_npix)._context()
        if k > 1:
            # the PSF on the fine grid; 3 sub-samples per fine pixel are enough
            ctx = dataclasses.replace(
                ctx,
                npix=self.psf_npix * k,
                pixel_size_um=ctx.pixel_size_um / k,
                plate_scale_mas=ctx.plate_scale_mas / k,
                oversample=3,
            )
        image = np.zeros((ny, nx))
        bins = np.floor((self.wave_nm - self.wave_nm[0]) / psf_step_nm).astype(int)
        dw = np.gradient(self.wave_nm)
        for b in np.unique(bins):
            sel = bins == b
            wave = self.wave_nm[sel]
            row = np.zeros(nx + 1)
            for m in orders:
                flux = point[sel] * self.efficiency(m, wave) * dw[sel]  # e-/s
                # centre of detector pixel i is fine pixel k * i + k // 2
                x = k * (x0 + self.offset_px(wave, m)) + k // 2
                ok = (x >= 0) & (x < nx - 1)
                i = np.floor(x[ok]).astype(int)
                frac = x[ok] - i
                np.add.at(row, i, flux[ok] * (1 - frac))
                np.add.at(row, i + 1, flux[ok] * frac)
            if not row.any():
                continue
            trace = np.zeros((ny, nx))
            trace[k * y0 + k // 2] = row[:nx]
            psf = self.psf.render(
                dataclasses.replace(ctx, wavelength_m=float(wave.mean()) * 1e-9)
            )
            if self.half == "red":
                psf = psf.T
            image += fftconvolve(trace, psf, mode="same")
        return np.clip(image, 0.0, None)

    def oriented(self, image):
        """Rotate a dispersion-along-x image to the half's detector orientation."""
        return image if self.half == "blue" else image.T

    def simulate(self, time, n_reads=1, add_noise=True, seed=None):
        """Detector image of one frame stack of total exposure ``time`` (s).

        Returns a :class:`~wcc_etc.SimulatedImage` (rectangular; ``npix`` is the
        long side). With noise, each of the ``n_reads`` frames is drawn on its
        own and a pixel is masked if it saturates in any of them.
        """
        t = u.Quantity(time, u.s).value
        n_reads = self.sim._resolve_n_reads(n_reads)
        sensor = self.sim.sensor
        dark = sensor.dark_current.to(u.electron / (u.s * u.pix)).value
        clean = self.oriented(self.rate_image()) + self.background_rate_per_pix() + dark
        clean = clean * t
        if add_noise:
            rng = np.random.default_rng(seed)
            read_noise = sensor.read_noise.to(u.electron / u.pix).value
            image = np.zeros_like(clean)
            mask = np.zeros(clean.shape, dtype=bool)
            for _ in range(n_reads):
                frame = rng.poisson(clean / n_reads) + rng.normal(
                    0.0, read_noise, size=clean.shape
                )
                mask |= saturation_mask_from_image_e(sensor, frame)
                image += frame
        else:
            image = clean.copy()
            mask = saturation_mask_from_image_e(sensor, image / n_reads)
        return SimulatedImage(
            image_e=image,
            image_clean=clean,
            saturation_mask=mask,
            gain=sensor.gain.to(u.electron / u.ct).value,
            bias_level=sensor.bias_level.to(u.ct).value,
            npix=max(image.shape),
            pixel_scale_mas=self.plate_scale_mas,
            psf=self.psf,
        )

    # -------------------------------------------------------------- saturation
    def get_peak_pixel(self, time, n_reads=1):
        """Brightest-pixel charge per frame (electrons), all orders included."""
        tf = u.Quantity(time, u.s).value / self.sim._resolve_n_reads(n_reads)
        dark = self.sim.sensor.dark_current.to(u.electron / (u.s * u.pix)).value
        rate = self.rate_image().max() + self.background_rate_per_pix() + dark
        return rate * tf * u.electron

    def is_saturated(self, time, n_reads=1):
        """Whether the brightest pixel of a frame reaches ``sensor.saturation_e``."""
        return self.get_peak_pixel(time, n_reads) >= self.sim.sensor.saturation_e

    # --------------------------------------------------------------------- SNR
    def band_coefficients(self, n_reads=1):
        """Per band ``(A, B, C)`` with ``SNR = A t / sqrt(B t + C)``.

        The box is ``+-aperture_mas`` across the dispersion by the band length
        along the first order. A is the first-order rate of the source in the
        box; B adds the light of the other orders, unresolved contaminants,
        sky and dark in the box; C is the read-noise variance of the box pixels
        times ``n_reads``. Boundary pixels enter with their fractional coverage
        ``w`` in A and ``w**2`` in the variances B and C.
        """
        if 1 not in self.orders:
            raise ValueError("band extraction needs order +1 in `orders`")
        n_reads = self.sim._resolve_n_reads(n_reads)
        ny, nx, x0, y0 = self.canvas()
        first = self.rate_image(orders=(1,), source_only=True)
        total = self.rate_image()
        sensor = self.sim.sensor
        dark = sensor.dark_current.to(u.electron / (u.s * u.pix)).value
        read_noise = sensor.read_noise.to(u.electron / u.pix).value
        per_pix = self.background_rate_per_pix() + dark
        wy = box_weights(ny, y0, self.aperture_mas / self.plate_scale_mas)
        out = {}
        for band, (lo, hi) in self.design["bands"].items():
            a, b = x0 + self.offset_px(lo), x0 + self.offset_px(hi)
            w = np.outer(wy, box_weights(nx, (a + b) / 2, (b - a) / 2))
            n_pix = (w**2).sum()
            out[band] = (
                float((first * w).sum()),
                float((total * w**2).sum() + n_pix * per_pix),
                float(n_pix * read_noise**2 * n_reads),
            )
        return out

    def get_band_snr(self, time, n_reads=1):
        """SNR per band (dict) for a total ``time`` (s) in ``n_reads`` frames."""
        t = u.Quantity(time, u.s).value
        if self.is_saturated(t, n_reads):
            warnings.warn(
                "the brightest pixel saturates; use more reads or a shorter exposure",
                stacklevel=2,
            )
        return {
            band: A * t / np.sqrt(B * t + C)
            for band, (A, B, C) in self.band_coefficients(n_reads).items()
        }

    def get_band_exptime_for_snr(self, snr, n_reads=1):
        """Total exposure time (s) per band (dict) to reach ``snr``.

        Warns, naming the bands, when the brightest pixel saturates at the
        solved time.
        """
        times = {
            band: solve_time_for_snr(snr, A, B, C)
            for band, (A, B, C) in self.band_coefficients(n_reads).items()
        }
        saturated = [
            band
            for band, t in times.items()
            if np.isfinite(t) and self.is_saturated(t, n_reads)
        ]
        if saturated:
            warnings.warn(
                f"the brightest pixel saturates at the solved time for "
                f"{', '.join(saturated)}; use more reads",
                stacklevel=2,
            )
        return times

    # -------------------------------------------------------------- extraction
    def unit_flux_rates(self):
        """e-/s/nm before the grating for F_lambda = 1 erg / s / cm2 / Angstrom."""
        photons_per_erg = (self.wave_nm * u.nm / (const.h * const.c)).to_value(
            1 / u.erg
        )
        throughput = self.sim.sensor.bandpass(self.wave_nm * u.nm).value
        area_cm2 = self.sim.telescope.surface.to_value(u.cm**2)
        return photons_per_erg * throughput * area_cm2 * 10.0  # 10 Angstrom per nm

    def trace_columns(self):
        """``(columns, wave_nm)`` of the first-order trace over the bands of the half.

        ``columns`` index the dispersion-along-x canvas; ``wave_nm`` is the
        first-order wavelength at the centre of each.
        """
        _, _, x0, _ = self.canvas()
        bands = self.design["bands"].values()
        lo, hi = min(b[0] for b in bands), max(b[1] for b in bands)
        columns = np.arange(
            int(np.ceil(x0 + self.offset_px(lo))),
            int(np.floor(x0 + self.offset_px(hi))) + 1,
        )
        return columns, (columns - x0) / self.dispersion_px_per_nm

    def response(self):
        """First-order e-/s in the extraction box per column, per unit F_lambda.

        The response of each column of :meth:`trace_columns` to a source of
        F_lambda = 1 erg / s / cm2 / Angstrom at every wavelength, rendered like
        the image, so it holds the throughput, the wavelength width of a pixel,
        the light the box loses across the dispersion and the smoothing by the
        PSF along it.
        """
        if "response" not in self.cache:
            ny, _, _, y0 = self.canvas()
            wy = box_weights(ny, y0, self.aperture_mas / self.plate_scale_mas)
            image = self.render_rates(self.unit_flux_rates(), (1,))
            self.cache["response"] = (image * wy[:, None]).sum(axis=0)
        return self.cache["response"][self.trace_columns()[0]]

    def extract_spectrum(
        self,
        time,
        n_reads=1,
        add_noise=False,
        seed=None,
        image_e=None,
        origin=None,
        background_e=None,
    ):
        """First-order spectrum of the source: wavelength, flux and flux error.

        Each detector column of the first-order trace is summed in the
        extraction box (``+-aperture_mas`` across the dispersion), the sky and
        dark level are subtracted, and the electrons are divided by
        :meth:`response` to give F_lambda. Nothing is deconvolved: at R ~ 20 the
        spectrum is the source spectrum smoothed by the PSF along the trace, and
        a spectrum with structure on that scale is not recovered exactly. Light
        of the other orders and of unresolved contaminants in the box is not
        subtracted.

        Warns when the brightest pixel of a frame saturates (for ``image_e``,
        the brightest pixel of the extraction box, averaged over ``n_reads``).

        Parameters
        ----------
        time : float or Quantity
            Total exposure time (s).
        n_reads : int
            Frames the exposure is split into (read noise once per frame).
        add_noise : bool
            Extract from one noisy realisation (``seed``) in place of the
            noiseless image. The errors are the expected ones either way.
        image_e : 2-D array, optional
            Extract from this image in electrons, dispersion along +x (see
            :meth:`oriented`), e.g. a cutout of a full-frame simulation. Its
            variance is estimated from its own counts.
        origin : (row, column), optional
            Position of the zeroth-order image in ``image_e``, in pixels (may
            be fractional). Default the :meth:`canvas` origin.
        background_e : float, optional
            Sky plus dark level of ``image_e`` in electrons per pixel. Default
            the model level for ``time``.

        Returns
        -------
        dict of arrays, one entry per column along the trace:
            ``wave_nm``, ``flux`` and ``flux_err`` (erg / s / cm2 / Angstrom),
            ``flux_model`` (the scene source averaged over each pixel, before
            any smoothing by the PSF, for comparison), ``electrons`` and
            ``electrons_err`` (source electrons in the box), and ``snr``.
        """
        if 1 not in self.orders:
            raise ValueError("extraction needs order +1 in `orders`")
        t = u.Quantity(time, u.s).value
        n_reads = self.sim._resolve_n_reads(n_reads)
        sensor = self.sim.sensor
        dark = sensor.dark_current.to(u.electron / (u.s * u.pix)).value
        read_noise = sensor.read_noise.to(u.electron / u.pix).value
        per_pix = (self.background_rate_per_pix() + dark) * t
        _, _, x0, y0 = self.canvas()
        columns, wave = self.trace_columns()
        external = image_e is not None
        if not external:
            saturated = self.is_saturated(t, n_reads)
            expected = self.rate_image() * t + per_pix
            image_e = expected
            if add_noise:
                frame = self.simulate(t, n_reads=n_reads, seed=seed).image_e
                image_e = self.oriented(frame)
        else:
            image_e = np.asarray(image_e, dtype=float)
            expected = np.clip(image_e, 0.0, None)  # variance from the data
            if origin is not None:
                # whole-pixel move of the columns; the fraction goes into the
                # wavelengths and the centre of the box
                columns = columns + int(round(origin[1])) - x0
                wave = (columns - float(origin[1])) / self.dispersion_px_per_nm
                y0 = float(origin[0])
        if columns[0] < 0 or columns[-1] >= image_e.shape[1]:
            raise ValueError("the first-order trace does not fit in `image_e`")
        if background_e is None:
            background_e = per_pix
        wy = box_weights(image_e.shape[0], y0, self.aperture_mas / self.plate_scale_mas)
        if external:
            box = image_e[:, columns][wy > 0]
            saturated = saturation_mask_from_image_e(sensor, box / n_reads).any()
        if saturated:
            warnings.warn(
                "the brightest pixel saturates; use more reads or a shorter exposure",
                stacklevel=2,
            )
        electrons = (image_e[:, columns] * wy[:, None]).sum(axis=0)
        electrons = electrons - background_e * wy.sum()
        variance = (expected[:, columns] * wy[:, None] ** 2).sum(axis=0)
        variance = variance + (wy**2).sum() * read_noise**2 * n_reads
        electrons_err = np.sqrt(variance)
        # at the wavelengths of these columns (they move with a fractional origin)
        response = np.interp(wave, self.trace_columns()[1], self.response())
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(response > 0, 1.0 / (response * t), np.nan)
            unit = self.unit_flux_rates()
            model = np.where(unit > 0, self.element_rates()[0] / unit, np.nan)
        # the source spectrum averaged over the wavelengths of each pixel, or over
        # the part of the pixel where the throughput defines it (it ends at 1100 nm)
        half_px = 0.5 / self.dispersion_px_per_nm
        defined = np.isfinite(model)
        grid = self.wave_nm[defined]
        cumulative = cumulative_trapezoid(model[defined], grid, initial=0.0)
        edges = np.clip([wave - half_px, wave + half_px], grid[0], grid[-1])
        with np.errstate(divide="ignore", invalid="ignore"):
            flux_model = np.diff(np.interp(edges, grid, cumulative), axis=0)[0]
            flux_model = flux_model / np.diff(edges, axis=0)[0]
        return {
            "wave_nm": wave,
            "flux": electrons * scale,
            "flux_err": electrons_err * scale,
            "flux_model": flux_model,
            "electrons": electrons,
            "electrons_err": electrons_err,
            "snr": electrons / electrons_err,
        }
