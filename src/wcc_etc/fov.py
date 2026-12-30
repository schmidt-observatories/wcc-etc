# ruff: noqa: E501  (inline CSS and JavaScript)
"""The Lazuli focal plane, WCC, IFS and ESC: as a figure (plot_fov) and as an overlay on Aladin Lite that you can drag
and rotate (WCCFov).

- Positions and WCC filters: measured from the final focal-plane layout figure (34.8' x 12'), so approximate.
  `wcc_etc.io.sensor_info` still has an earlier layout. WCC detector sizes: pixel counts times the plate scales.
- IFS: slicersim's two fields, the narrow one above the wide one. (The Lazuli paper, arXiv:2601.02556, gives them twice
  as long: 2.3" x 4.6" and 4.6" x 8.8".) The figure's IFS point is taken as the centre of the pair: an assumption.
- ESC: the inner and outer working angles required at 630 nm (same paper). The dark hole covers half of this ring at a
  time, on a side that is not defined here.
- On the sky the orientation follows wcc_sim: at position angle 0, +y is north and +x is west (an assumption, not yet
  defined).

Needs anywidget: pip install "wcc_etc[fov]"
"""

from functools import lru_cache

import anywidget
import numpy as np
import traitlets
from astropy.wcs import WCS

from .scene import get_scene
from .simulation import Simulation

COLORS = {"zwo": "#00798c", "qcmos": "#6f63a6", "small": "#d1495b"}
NAMES = {"zwo": "IMX455", "qcmos": "HWK4123 (qCMOS)"}
# Copied values: wcc_etc does not import wcc_sim or slicersim
ARRAY_DIMS = {"zwo": (9568, 6380), "qcmos": (4096, 2304)}  # wcc_sim: (nx, ny) [pix]
IFS_FIELDS = {
    "narrow": (2.32, 2.32),
    "wide": (4.64, 4.64),
}  # slicersim: (width, height) [arcsec]
IFS_GAP = 0.06  # slicersim: between the two fields [arcsec]
ESC_WORKING_ANGLES = 0.15, 0.4  # inner and outer [arcsec]

# The layout figure: x and y of the centres in its pixels (y down), with the filter and label of each WCC detector
FIGURE_CENTRE = 1727, 927
ROWS = [
    (
        "qcmos",
        439.5,
        [
            (335.5, "bb", "BB"),
            (892.5, "z", "z"),
            (1260.5, "bb", "BB"),
            (1633.5, "grating", "Grating"),
            (2003.5, "bb", "BB"),
            (2374.5, "u-od", "u OD"),
            (2745.5, "bb", "BB"),
            (3115.5, "g", "g"),
        ],
    ),
    (
        "zwo",
        908,
        [
            (334.5, "oiii", "O III"),
            (736.5, "halpha2", "Hα 2"),
            (1128.5, "grating", "Grating"),
            (1525, "bb2", "BB +2w"),
            (1926, "r", "r"),
            (2321.5, "g", "g"),
            (2720, "i", "i"),
            (3119.5, "r+1", "r +1w"),
        ],
    ),
    (
        "zwo",
        1371,
        [
            (468.5, "bb", "BB"),
            (868, "u-od", "u OD"),
            (1263, "heii", "He II"),
            (1662.5, "z", "z"),
            (2061, "halpha1", "Hα 1"),
            (2462.5, "bb", "BB"),
            (2855, "r-1", "r -1w"),
        ],
    ),
]
ESC, IFS = (609, 508), (3125, 1465)


@lru_cache
def detector_size(kind):
    """(width, height) of a WCC detector on the sky [arcmin]; kind is "zwo" (IMX455) or "qcmos" (HWK4123)."""
    s = Simulation.from_sensorfilter(f"{kind}:g", get_scene("G2V", mag=20))
    scale = s.sensor.get_plate_scale(s.telescope).to_value("arcmin/pix")
    return tuple(n * scale for n in ARRAY_DIMS[kind])


def figure_to_field(x, y):
    """Focal-plane position [arcmin] of a position in the layout figure: its outer IMX455 edges are 34.8' apart."""
    scale = (34.8 - detector_size("zwo")[0]) / (3119.5 - 334.5)
    return (x - FIGURE_CENTRE[0]) * scale, (FIGURE_CENTRE[1] - y) * scale


def box(w, h):
    return [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]


def circle(radius):
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    return np.column_stack([radius * np.cos(t), radius * np.sin(t)]).tolist()


def layout():
    """The WCC's 23 detectors, the two IFS fields and the ESC: dicts of name (e.g. "zwo:r", "IFS narrow", "ESC"), label,
    kind, color, slot (the figure's detector number, WCC only), and in the focal plane [arcmin] x, y (centre), w, h and outlines (polygons relative to the centre).
    Fields too small to see in a wide view have a marker (its label)."""
    out = []
    for kind, y, row in ROWS:
        w, h = detector_size(kind)
        for x, band, label in row:
            fx, fy = figure_to_field(x, y)
            out.append(
                dict(
                    name=f"{kind}:{band}",
                    label=label,
                    kind=kind,
                    slot=len(out) + 1,
                    x=fx,
                    y=fy,
                    w=w,
                    h=h,
                    outlines=[box(w, h)],
                )
            )

    narrow, wide = (np.array(IFS_FIELDS[f]) / 60 for f in ("narrow", "wide"))
    gap = IFS_GAP / 60
    x, y = figure_to_field(*IFS)
    top = y + (narrow[1] + gap + wide[1]) / 2
    out.append(
        dict(
            name="IFS wide",
            label="IFS wide",
            kind="small",
            x=x,
            y=top - narrow[1] - gap - wide[1] / 2,
            w=wide[0],
            h=wide[1],
            outlines=[box(*wide)],
        )
    )
    out.append(
        dict(
            name="IFS narrow",
            label="IFS narrow",
            kind="small",
            x=x,
            y=top - narrow[1] / 2,
            w=narrow[0],
            h=narrow[1],
            outlines=[box(*narrow)],
            marker="IFS",
        )
    )

    x, y = figure_to_field(*ESC)
    inner, outer = (a / 60 for a in ESC_WORKING_ANGLES)
    out.append(
        dict(
            name="ESC",
            label="ESC",
            kind="small",
            x=x,
            y=y,
            w=2 * outer,
            h=2 * outer,
            outlines=[circle(outer), circle(inner)],
            marker="ESC",
        )
    )
    return [{"marker": "", **d, "color": COLORS[d["kind"]]} for d in out]


def plot_fov():
    """Draw the focal plane (left) and the IFS and ESC fields enlarged, to one scale (right); returns the two axes."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, PathPatch
    from matplotlib.path import Path

    def draw(ax, d, x, y, scale=1):
        # the second outline runs backwards, so that it is a hole
        rings = [np.array(o)[:: 1 - 2 * k] for k, o in enumerate(d["outlines"])]
        path = Path.make_compound_path(
            *[Path(np.vstack([o, o[:1]]) * scale + [x, y], closed=True) for o in rings]
        )
        ax.add_patch(PathPatch(path, color=d["color"], lw=0))

    fields = {d["name"]: d for d in layout()}
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(14, 4.6), width_ratios=[3.6, 1])
    for d in layout():
        if d["kind"] != "small":
            draw(ax, d, d["x"], d["y"])
            ax.text(
                d["x"],
                d["y"] - d["h"] / 2 - 0.15,
                d["label"].replace("α", r"$\alpha$"),
                ha="center",
                va="top",
                fontsize=10,
            )
        elif d["marker"]:
            ax.plot(d["x"], d["y"], "o", color=d["color"], ms=8)
            ax.text(
                d["x"],
                d["y"] + 0.4,
                d["marker"],
                ha="center",
                va="bottom",
                fontsize=12,
                color=d["color"],
            )
    ax.set(
        xlim=(-18.5, 18.5),
        ylim=(-7.6, 8.2),
        aspect="equal",
        xlabel="x [arcmin]",
        ylabel="y [arcmin]",
        title="Lazuli focal plane",
    )
    ax.legend(
        handles=[Patch(color=COLORS[k], label=f"WCC {NAMES[k]}") for k in NAMES],
        loc="upper center",
        ncol=2,
    )

    middle = figure_to_field(*IFS)[1]
    for name in ("IFS narrow", "IFS wide"):
        y = (fields[name]["y"] - middle) * 60
        draw(zoom, fields[name], 0, y, scale=60)
        zoom.text(
            0,
            y,
            name.replace(" ", "\n"),
            ha="center",
            va="center",
            color="w",
            fontsize=11,
        )
    draw(zoom, fields["ESC"], 4, 0, scale=60)
    zoom.text(
        4, 0.6, "ESC", ha="center", va="bottom", color=COLORS["small"], fontsize=11
    )
    zoom.set(
        xlim=(-3, 5.4),
        ylim=(-4.2, 4.2),
        aspect="equal",
        xlabel="[arcsec]",
        title="IFS and ESC, enlarged",
    )
    for a in (ax, zoom):
        a.grid(False)
    fig.tight_layout()
    return ax, zoom


def to_sky(x, y, ra, dec, pa):
    """(ra, dec) [deg] of the focal-plane position x, y [arcmin], for a field centred at ra, dec with angle pa [deg]."""
    c, s = np.cos(np.radians(pa)) / 60, np.sin(np.radians(pa)) / 60
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval, wcs.wcs.crpix, wcs.wcs.cd = [ra, dec], [0, 0], [[-c, s], [s, c]]
    return tuple(float(v) for v in wcs.wcs_pix2world(x, y, 1))


class WCCFov(anywidget.AnyWidget):
    """The Lazuli focal plane on Aladin Lite. Drag a detector to move it, drag the round handle to rotate it. The
    buttons put the WCC's centre, an IFS field, the ESC or a WCC detector at the centre of the view; the field then
    rotates about that. The slider rolls the field by up to 15 deg either way (the spacecraft's limit, as in lazuli_obs)
    from its nominal angle, which is the one set with the handle; the arc shows this range.

    `ra`, `dec` (centre of the WCC) and `pa` (position angle, east of north) [deg] follow the mouse, and setting them
    from Python moves the field. `pa` includes the roll; `roll` [deg] is the slider's position. Needs a network connection (Aladin Lite and its images) and WebGL2 in the browser.
    """

    ra = traitlets.Float(210.802).tag(sync=True)  # M101
    dec = traitlets.Float(54.349).tag(sync=True)
    pa = traitlets.Float(0.0).tag(sync=True)
    roll = traitlets.Float(0.0).tag(sync=True)
    survey = traitlets.Unicode("P/DSS2/color").tag(sync=True)
    fov = traitlets.Float(0.75).tag(sync=True)  # width of the view when it opens [deg]
    height = traitlets.Int(560).tag(sync=True)  # [px]
    detectors = traitlets.List().tag(sync=True)

    def __init__(self, ra=210.802, dec=54.349, pa=0.0, **kwargs):
        super().__init__(ra=ra, dec=dec, pa=pa, detectors=layout(), **kwargs)

    def detector(self, name):
        """(ra, dec) [deg] of the centre of a detector or field, e.g. "zwo:r", "IFS narrow" or "ESC"; the first one if
        several WCC detectors have that filter."""
        for d in self.detectors:
            if d["name"] == name:
                return to_sky(d["x"], d["y"], self.ra, self.dec, self.pa)
        raise ValueError(
            f"no detector {name!r}: {sorted({d['name'] for d in self.detectors})}"
        )

    _css = """
    .wccfov { position: relative; width: 100%; overflow: hidden; }
    .wccfov > .sky { position: absolute; inset: 0; }
    .wccfov > svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
    .wccfov svg.fields path { fill-opacity: .3; fill-rule: evenodd; stroke: #fff; stroke-width: 1; pointer-events: all;
                              cursor: move; }
    .wccfov svg.fields text { fill: #fff; text-anchor: middle; dominant-baseline: central; font-family: sans-serif;
                              stroke: #000; stroke-width: 2.5; paint-order: stroke; }
    .wccfov svg.fields line { stroke: #edae49; stroke-width: 2; }
    .wccfov svg.fields circle { stroke: #fff; stroke-width: 1.5; pointer-events: all; }
    .wccfov .marker { fill: #d1495b; cursor: move; }
    .wccfov .handle { fill: #edae49; cursor: grab; }
    .wccfov svg.fields path.range { fill: none; stroke: #edae49; stroke-width: 2; stroke-dasharray: 4 3;
                                    pointer-events: none; }
    .wccfov-bar button { cursor: pointer; }
    .wccfov-bar button.on { background: #edae49; color: #000; }
    .wccfov-bar { display: flex; flex-wrap: wrap; gap: .5em; align-items: center; padding: 4px 0;
                  font-variant-numeric: tabular-nums; }
    """

    _esm = r"""
    import A from "https://cdn.jsdelivr.net/npm/aladin-lite@3.9.5/dist/aladin.js";

    const RAD = Math.PI / 180, ARM = 150, ROLL_MAX = 15; // rotation arm [px], roll limit [deg]
    const { sin, cos, atan2, hypot } = Math;

    // focal plane (x, y) [arcmin] -> [ra, dec] [deg]: rotate by pa, then deproject (gnomonic); as to_sky() in Python
    function toSky(x, y, ra, dec, pa) {
      const c = cos(pa * RAD), s = sin(pa * RAD), d0 = dec * RAD;
      const xi = (-x * c + y * s) / 60 * RAD, eta = (x * s + y * c) / 60 * RAD;
      const den = cos(d0) - eta * sin(d0);
      return [((ra + atan2(xi, den) / RAD) % 360 + 360) % 360, atan2(sin(d0) + eta * cos(d0), hypot(xi, den)) / RAD];
    }

    // direction from one sky position to another [deg east of north]
    function angleTo([ra, dec], [ra0, dec0]) {
      const da = (ra - ra0) * RAD, d = dec * RAD, d0 = dec0 * RAD;
      return atan2(sin(da) * cos(d), sin(d) * cos(d0) - cos(d) * sin(d0) * cos(da)) / RAD;
    }

    function svgElement(tag, parent) {
      return parent.appendChild(document.createElementNS("http://www.w3.org/2000/svg", tag));
    }

    export default {
      render({ model, el }) {
        let stopped = false, cleanup = () => {};
        start(model, el, () => stopped).then((stop) => { stopped ? stop() : (cleanup = stop); });
        return () => { stopped = true; cleanup(); };
      },
    };

    async function start(model, el, stopped) {
      await A.init;
      const box = el.appendChild(document.createElement("div"));
      box.className = "wccfov";
      box.style.height = model.get("height") + "px";
      const sky = box.appendChild(document.createElement("div"));
      sky.className = "sky";
      const svg = svgElement("svg", box);
      svg.setAttribute("class", "fields");
      const addBar = (label) => {
        const bar = el.appendChild(document.createElement("div"));
        bar.className = "wccfov-bar";
        bar.append(label);
        return bar;
      };
      const addButton = (bar, label, title) => {
        const button = bar.appendChild(document.createElement("button"));
        button.textContent = label;
        button.title = title;
        return button;
      };
      const readout = addBar("").appendChild(document.createElement("span"));
      const rollBar = addBar("Roll:"), slider = rollBar.appendChild(document.createElement("input"));
      Object.assign(slider, { type: "range", min: -ROLL_MAX, max: ROLL_MAX, step: 0.5, value: model.get("roll") });
      slider.setAttribute("aria-label", "Roll [deg]");
      const rollText = rollBar.appendChild(document.createElement("span"));
      rollText.style.minWidth = "4em";
      const unroll = addButton(rollBar, "0°", "Back to the nominal angle");

      const pose = () => [model.get("ra"), model.get("dec"), model.get("pa")];
      const aladin = A.aladin(sky, { survey: model.get("survey"), fov: model.get("fov"), cooFrame: "ICRS",
                                     target: `${model.get("ra")} ${model.get("dec")}`, showReticle: false });
      // Aladin learns its real size a few frames after it starts, which rescales the view: set the width again then
      const sized = () => Math.abs(aladin.getFov()[1] / aladin.getFov()[0] - sky.clientHeight / sky.clientWidth) < 0.02;
      for (let i = 0; i < 120 && !sized() && !stopped(); i++) await new Promise(requestAnimationFrame);
      aladin.setFoV(model.get("fov"));

      const detectors = model.get("detectors").map((d) => {
        const shape = svgElement("path", svg), dot = d.marker ? svgElement("circle", svg) : null;
        const text = svgElement("text", svg);
        shape.setAttribute("fill", d.color);
        shape.dataset.name = d.name;
        if (dot) { dot.setAttribute("class", "marker"); dot.setAttribute("r", 7); dot.dataset.name = d.name; }
        return { ...d, shape, dot, text };
      });
      const arm = svgElement("line", svg), handle = svgElement("circle", svg);
      handle.setAttribute("class", "handle");
      handle.setAttribute("r", 8);
      const range = svgElement("path", svg);
      range.setAttribute("class", "range");

      // one button for each position to centre; the field rotates about the last one chosen
      const wcc = { name: "WCC", label: "WCC", x: 0, y: 0 };
      let pivot = wcc;
      const targets = new Map();
      const addTargets = (title, list) => {
        const bar = addBar(title);
        for (const d of list) {
          const twin = d.slot && list.some((o) => o !== d && o.label === d.label);
          const label = twin ? `${d.label} (${d.slot})` : d.label;
          targets.set(addButton(bar, label, d.slot ? `Detector ${d.slot}` : `Centre of the ${d.name}`), d);
        }
      };
      const named = (name) => detectors.find((d) => d.name === name);
      addTargets("Centre on:", [wcc, named("IFS narrow"), named("IFS wide"), named("ESC")]);
      addTargets("WCC IMX455:", detectors.filter((d) => d.kind === "zwo"));
      addTargets("WCC qCMOS:", detectors.filter((d) => d.kind === "qcmos"));

      const toPix = (x, y) => aladin.world2pix(...toSky(x, y, ...pose()), "ICRS");
      const toWorld = (p) => { try { return aladin.pix2world(...p, "ICRS"); } catch { return null; } };   // off the sky
      const show = (node, on) => { node.style.display = on ? "" : "none"; };
      const place = (node, values) => { for (const [k, v] of Object.entries(values)) node.setAttribute(k, v); };

      function draw() {
        for (const { x, y, w, outlines, marker, label, shape, dot, text } of detectors) {
          const rings = outlines.map((ring) => ring.map(([dx, dy]) => toPix(x + dx, y + dy)));
          const middle = toPix(x, y), ok = Boolean(middle) && rings.flat().every(Boolean);
          show(shape, ok);
          show(text, false);
          if (dot) show(dot, false);
          if (!ok) continue;
          shape.setAttribute("d", rings.map((ring) => "M" + ring.map((p) => p.join(",")).join("L") + "Z").join(""));
          const edge = toPix(x + w / 2, y), width = 2 * hypot(edge[0] - middle[0], edge[1] - middle[1]);
          const tiny = dot && width < 20;                // too small to see: draw its marker
          if (tiny) { show(dot, true); place(dot, { cx: middle[0], cy: middle[1] }); }
          const size = tiny ? 14 : Math.min(14, width / 5);
          if (size < 6) continue;
          show(text, true);
          text.textContent = tiny ? marker : label;
          place(text, { x: middle[0], y: middle[1] - (tiny ? 17 : 0), "font-size": size });
        }
        const [ra, dec, pa] = pose(), roll = model.get("roll");
        const centre = toSky(pivot.x, pivot.y, ra, dec, pa), from = toPix(pivot.x, pivot.y);
        // the end of the arm when the field is turned to an angle
        const tip = (angle) => {
          const up = aladin.world2pix(...toSky(0, 0.05, ...centre, angle), "ICRS");
          const k = ARM / hypot(up[0] - from[0], up[1] - from[1]);
          return [from[0] + k * (up[0] - from[0]), from[1] + k * (up[1] - from[1])];
        };
        for (const node of [arm, handle, range]) show(node, Boolean(from));
        if (from) {
          const to = tip(pa), arc = [];
          for (let a = -ROLL_MAX; a <= ROLL_MAX; a += 3) arc.push(tip(pa - roll + a).join(","));
          place(arm, { x1: from[0], y1: from[1], x2: to[0], y2: to[1] });
          place(handle, { cx: to[0], cy: to[1] });
          range.setAttribute("d", "M" + arc.join("L"));
        }
        const nominal = ((pa - roll) % 360 + 360) % 360, signed = (roll < 0 ? "−" : "+") + Math.abs(roll).toFixed(1);
        readout.textContent = `WCC centre: RA ${ra.toFixed(4)}°   Dec ${dec.toFixed(4)}°   ` +
                              `PA ${pa.toFixed(1)}° (nominal ${nominal.toFixed(1)}°, roll ${signed}°)`;
        rollText.textContent = signed + "°";
        slider.value = roll;
        for (const [button, d] of targets) button.classList.toggle("on", d === pivot);
      }

      // Redraw whenever the view, its size or the pose changes. Polling once per frame also follows Aladin's own
      // animations, which its events do not all report.
      let last = "", frame;
      (function tick() {
        const now = [aladin.getRaDec(), aladin.getFov(), sky.clientWidth, sky.clientHeight,
                     aladin.world2pix(...aladin.getRaDec(), "ICRS"), pose(), model.get("roll"), pivot.x, pivot.y].join();
        if (now !== last) { last = now; draw(); }
        frame = requestAnimationFrame(tick);
      })();

      // Move (and rotate) the field so that its position x, y falls on the sky position [raT, decT]
      function aim(x, y, [raT, decT], pa = model.get("pa")) {
        let ra = raT, dec = decT;
        for (let i = 0; i < 8; i++) {
          const [r, d] = toSky(x, y, ra, dec, pa);
          ra += ((raT - r + 540) % 360) - 180;
          dec = Math.max(-90, Math.min(90, dec + decT - d));
        }
        model.set({ ra: (ra % 360 + 360) % 360, dec, pa: (pa % 360 + 360) % 360 });
        model.save_changes();
      }

      function onDrag(node, begin) {
        node.addEventListener("pointerdown", (down) => {
          if (down.button !== 0) return;
          down.preventDefault(); down.stopPropagation();
          node.setPointerCapture(down.pointerId);
          const at = (e) => { const r = svg.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
          const drag = begin(at(down)), move = (e) => drag(at(e));
          const stop = () => {
            node.removeEventListener("pointermove", move);
            node.removeEventListener("pointerup", stop);
            node.removeEventListener("pointercancel", stop);
          };
          node.addEventListener("pointermove", move);
          node.addEventListener("pointerup", stop);
          node.addEventListener("pointercancel", stop);
        });
        // zooming still works with the mouse over a detector
        node.addEventListener("wheel", (e) => {
          e.preventDefault(); e.stopPropagation();
          const canvas = [...sky.querySelectorAll("canvas")].pop();
          canvas.dispatchEvent(new WheelEvent("wheel", e));
        }, { passive: false });
      }
      for (const { x, y, shape, dot } of detectors) {
        const begin = (p0) => {
          const c0 = toPix(x, y);
          return (p) => {
            const world = toWorld([c0[0] + p[0] - p0[0], c0[1] + p[1] - p0[1]]);
            if (world) aim(x, y, world);
          };
        };
        onDrag(shape, begin);
        if (dot) onDrag(dot, begin);
      }
      onDrag(handle, () => {
        const centre = toSky(pivot.x, pivot.y, ...pose());
        return (p) => {
          const world = toWorld(p);
          if (world) aim(pivot.x, pivot.y, centre, angleTo(world, centre));
        };
      });
      for (const [button, d] of targets) button.addEventListener("click", () => {
        pivot = d;
        aim(pivot.x, pivot.y, aladin.getRaDec());
      });
      function setRoll(roll) {
        const pa = model.get("pa") - model.get("roll") + roll;
        model.set("roll", roll);
        aim(pivot.x, pivot.y, toSky(pivot.x, pivot.y, ...pose()), pa);
      }
      slider.addEventListener("input", () => setRoll(Number(slider.value)));
      unroll.addEventListener("click", () => setRoll(0));
      return () => cancelAnimationFrame(frame);
    }
    """
