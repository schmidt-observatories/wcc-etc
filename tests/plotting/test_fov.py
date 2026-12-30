"""Focal-plane layout and sky overlay (``wcc_etc.fov``)."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

pytest.importorskip("anywidget")
from wcc_etc import fov  # noqa: E402

M101 = 210.802, 54.349


def test_layout_dimensions():
    """The 23 WCC detectors span the layout figure's 34.8' x 12'."""
    fields = fov.layout()
    wcc = [d for d in fields if d["kind"] != "small"]
    assert len(wcc) == 23
    assert {d["name"] for d in fields if d["kind"] == "small"} == {
        "IFS narrow",
        "IFS wide",
        "ESC",
    }
    for centre, size, expected in (("x", "w", 34.8), ("y", "h", 12)):
        edges = [d[centre] + side * d[size] / 2 for d in wcc for side in (-1, 1)]
        assert np.ptp(edges) == pytest.approx(expected, abs=0.1)


@pytest.mark.parametrize("pa, east, north", [(0, 0, 6), (90, 6, 0), (-90, -6, 0)])
def test_to_sky_orientation(pa, east, north):
    """+y points north at PA 0 and turns towards east."""
    ra, dec = fov.to_sky(0, 6, *M101, pa)
    assert (ra - M101[0]) * np.cos(np.radians(dec)) * 60 == pytest.approx(
        east, abs=0.02
    )
    assert (dec - M101[1]) * 60 == pytest.approx(north, abs=0.02)


def test_widget_detector():
    """``detector`` follows the pointing and rejects unknown names."""
    w = fov.WCCFov(ra=10.0, dec=-20.0, pa=30.0)
    r = next(d for d in w.detectors if d["name"] == "zwo:r")
    assert w.detector("zwo:r") == fov.to_sky(r["x"], r["y"], 10.0, -20.0, 30.0)
    with pytest.raises(ValueError, match="no detector"):
        w.detector("zwo:nope")


def test_plot_fov():
    """The figure draws one patch per WCC detector."""
    ax, zoom = fov.plot_fov()
    assert len(ax.patches) == 23
    assert len(zoom.patches) == 3
    plt.close(ax.figure)


def test_matches_wcc_sim():
    """Detector sizes and orientation are those of wcc_sim."""
    detectors = pytest.importorskip("wcc_sim.detectors")
    from wcc_sim import detector_frame

    assert {k: tuple(detectors.ARRAY_DIMS[k]) for k in fov.ARRAY_DIMS} == fov.ARRAY_DIMS
    frame = detector_frame("zwo:r", M101, pa=35.0)
    ny, nx = frame.shape
    w, h = fov.detector_size("zwo")
    corner = frame.wcs.wcs_pix2world(nx - 0.5, ny - 0.5, 0)
    assert np.allclose(fov.to_sky(w / 2, h / 2, *M101, 35.0), corner)
