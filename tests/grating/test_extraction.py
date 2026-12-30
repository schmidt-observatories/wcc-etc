"""Flux-calibrated first-order spectrum of the grating ETC."""

import warnings

import numpy as np
import pytest

from tests.helpers import make_scene
from wcc_etc.grating import GratingSimulation

TIME = 60.0


@pytest.fixture(scope="module")
def spectrum(blue):
    return blue.extract_spectrum(TIME)


class TestTrace:
    def test_columns_span_the_bands(self, blue):
        """The trace runs from the bluest to the reddest band edge."""
        _, wave = blue.trace_columns()
        assert 350 <= wave[0] < 365 and 675 < wave[-1] <= 690

    def test_one_entry_per_column(self, blue, spectrum):
        """Every returned array has one value per trace column."""
        n = len(blue.trace_columns()[0])
        assert {len(v) for v in spectrum.values()} == {n}

    def test_red_half_covers_i_and_z(self, red):
        """The red half extracts 700 to 1100 nm."""
        wave = red.extract_spectrum(TIME)["wave_nm"]
        assert 700 <= wave[0] < 715 and 1085 < wave[-1] <= 1100


class TestCalibration:
    def test_recovers_the_source_flux(self, spectrum):
        """Away from the band edges the flux is the source spectrum within 10%."""
        inner = slice(4, -4)
        ratio = spectrum["flux"][inner] / spectrum["flux_model"][inner]
        assert np.max(np.abs(ratio - 1)) < 0.1

    def test_flat_spectrum_is_recovered_exactly(self):
        """A flat F_lambda source has no structure to smooth: flux = model."""
        grating = GratingSimulation.from_sensor_and_scene(
            "zwo", make_scene(name="flat", flat_unit="flam"), half="blue"
        )
        spec = grating.extract_spectrum(TIME)
        assert spec["flux"] == pytest.approx(spec["flux_model"], rel=0.02)

    @pytest.mark.parametrize("kind", ["zwo", "qcmos"])
    def test_flat_model_is_flat_to_the_red_edge(self, kind):
        """The model of a flat source stays flat in the last pixel before 1100 nm."""
        grating = GratingSimulation.from_sensor_and_scene(
            kind, make_scene(name="flat", flat_unit="flam"), half="red"
        )
        model = grating.extract_spectrum(TIME)["flux_model"]
        assert model == pytest.approx(np.median(model), rel=0.01)

    def test_flux_scales_with_brightness(self, spectrum):
        """One magnitude fainter is a factor 2.512 less flux."""
        faint = GratingSimulation.from_sensor_and_scene(
            "zwo", make_scene(mag=16), half="blue"
        ).extract_spectrum(TIME)
        assert spectrum["flux"][10] / faint["flux"][10] == pytest.approx(
            10**0.4, rel=0.01
        )

    def test_flux_independent_of_time(self, blue, spectrum):
        """The calibrated flux does not depend on the exposure time."""
        assert blue.extract_spectrum(4 * TIME)["flux"] == pytest.approx(
            spectrum["flux"]
        )


class TestErrors:
    def test_snr_is_flux_over_error(self, spectrum):
        """The SNR per column is the same in flux and in electrons."""
        assert spectrum["flux"] / spectrum["flux_err"] == pytest.approx(spectrum["snr"])

    def test_columns_add_up_to_the_band_snr(self, blue, spectrum):
        """The g-band columns in quadrature give the g-band SNR."""
        g = (spectrum["wave_nm"] >= 400) & (spectrum["wave_nm"] <= 550)
        total = np.sqrt((spectrum["snr"][g] ** 2).sum())
        assert total == pytest.approx(blue.get_band_snr(TIME)["g"], rel=0.05)

    def test_reads_add_read_noise(self, blue, spectrum):
        """More frames raise the error of every column."""
        many = blue.extract_spectrum(TIME, n_reads=30)
        assert np.all(many["electrons_err"] > spectrum["electrons_err"])

    def test_noisy_scatter_matches_the_errors(self, blue, spectrum):
        """Noisy realisations scatter about the noiseless flux by flux_err."""
        pulls = [
            (
                blue.extract_spectrum(TIME, add_noise=True, seed=seed)["flux"]
                - spectrum["flux"]
            )
            / spectrum["flux_err"]
            for seed in range(20)
        ]
        assert np.std(pulls) == pytest.approx(1.0, abs=0.1)

    def test_seed_is_reproducible(self, blue):
        """The same seed gives the same noisy spectrum."""
        a = blue.extract_spectrum(TIME, add_noise=True, seed=3)["flux"]
        b = blue.extract_spectrum(TIME, add_noise=True, seed=3)["flux"]
        assert np.array_equal(a, b)


class TestExternalImage:
    def test_model_image_round_trips(self, blue, spectrum):
        """Passing the noiseless image in electrons gives the same flux."""
        sky = blue.simulate(TIME, add_noise=False).image_clean
        assert blue.extract_spectrum(TIME, image_e=sky)["flux"] == pytest.approx(
            spectrum["flux"]
        )

    def test_origin_moves_the_trace(self, blue, spectrum):
        """A padded image with its origin shifted to match gives the same flux."""
        image = blue.simulate(TIME, add_noise=False).image_clean
        _, _, x0, y0 = blue.canvas()
        padded = np.pad(image, ((3, 3), (7, 7)), mode="edge")
        moved = blue.extract_spectrum(TIME, image_e=padded, origin=(y0 + 3, x0 + 7))
        assert moved["flux"] == pytest.approx(spectrum["flux"])

    def test_fractional_origin_is_followed(self, blue, spectrum):
        """A source 0.4 px along the trace is extracted at wavelengths moved by it."""
        k = 5
        fine = np.roll(blue.rate_image(oversample=k), 2, axis=1)  # 2 fine px = 0.4 px
        ny, nx, x0, y0 = blue.canvas()
        image = fine.reshape(ny, k, nx, k).sum(axis=(1, 3)) * TIME
        moved = blue.extract_spectrum(
            TIME, image_e=image, origin=(y0, x0 + 0.4), background_e=0.0
        )
        expected = np.interp(moved["wave_nm"], spectrum["wave_nm"], spectrum["flux"])
        assert moved["flux"][2:-2] == pytest.approx(expected[2:-2], rel=0.03)

    def test_trace_off_the_image_raises(self, blue):
        """An image too small for the trace is refused."""
        with pytest.raises(ValueError, match="does not fit"):
            blue.extract_spectrum(TIME, image_e=np.zeros((65, 20)))

    def test_red_image_is_given_along_x(self, red):
        """The red half's detector image is transposed before extraction."""
        frame = red.simulate(TIME, add_noise=False).image_clean
        spec = red.extract_spectrum(TIME, image_e=red.oriented(frame))
        assert spec["flux"] == pytest.approx(red.extract_spectrum(TIME)["flux"])


class TestSaturation:
    @pytest.fixture(scope="class")
    def bright(self):
        return GratingSimulation.from_sensor_and_scene(
            "zwo", make_scene(mag=8), half="blue"
        )

    def test_saturated_source_warns(self, bright):
        """A source that saturates the peak pixel warns."""
        with pytest.warns(UserWarning, match="brightest pixel saturates"):
            bright.extract_spectrum(600)

    def test_saturated_external_image_warns(self, blue):
        """A passed image is judged on its own counts, not on the scene."""
        image = np.full(blue.rate_image().shape, 1e6)
        with pytest.warns(UserWarning, match="brightest pixel saturates"):
            blue.extract_spectrum(1e-3, image_e=image)

    def test_unsaturated_source_is_silent(self, blue):
        """A short exposure of a faint source does not warn."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            spec = blue.extract_spectrum(0.1)
        assert spec["snr"].size

    def test_unsaturated_external_image_is_silent(self, bright):
        """A dark image does not warn even if the scene would saturate."""
        image = np.zeros(bright.rate_image().shape)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            spec = bright.extract_spectrum(600, image_e=image, background_e=0.0)
        assert spec["snr"].size


class TestGuards:
    def test_needs_first_order(self):
        """Extraction without order +1 in the image is refused."""
        grating = GratingSimulation.from_sensor_and_scene(
            "zwo", make_scene(), half="blue", orders=(0,)
        )
        with pytest.raises(ValueError, match=r"order \+1"):
            grating.extract_spectrum(TIME)
