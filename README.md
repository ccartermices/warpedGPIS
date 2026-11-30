# Warped GPIS

**Curve-Driven, Fold-Free Anisotropy for Stochastic Surfaces**

Reference implementation, Blender add-on, and measurement data for the paper
*Warped GPIS: Curve-Driven, Fold-Free Anisotropy for Stochastic Surfaces*
(preprint, November 2026).

![Teaser](assets/teaser.png)

A stroke turns into a metric field. The artist draws a guide curve in the
parameter domain; sparse-convolution noise is evaluated at the coordinates of a
compactly supported warp, so the features align with the stroke instead of with
one global direction. A closed-form determinant floor keeps the map fold-free,
and pathwise conditioning composes with the warp for value and gradient handles.

| | |
|---|---|
| Anisotropy is specified by | a drawn curve, not a per-point tensor |
| Fold guarantee | `det J >= eps` in closed form, composes across strokes |
| Conditioning | values pinned at pre-images, gradients transformed by `J^-T` |
| Interactive cost | 102,400 vertices updated in 0.47 s per stroke |
| GPU noise | 7.2 M points/s |

## Repository layout

```
.
├── scnoise_sandbox.py        sparse-convolution noise as a Gaussian process
├── warpfield.py              curve warp, analytic Jacobian, profile clamp
├── pathwise_conditioning.py  value / gradient handles
├── resource_monitor.py       CPU / RAM / GPU sampling with hard thresholds
├── demo_warpfield.py         demo 1: guide curve -> warp -> stretched noise
├── demo_pathwise.py          demo 2: value and gradient handles
├── demo_warped_pathwise.py   demo 3: warp + conditioning (full 2D pipeline)
├── assets/                   teaser image used by this README
├── blender_addon/
│   ├── warped_gpis/          add-on source (Python, no build step)
│   └── warped_gpis.zip       installable archive
├── cpp/core/                 header-only C++17 reference of the same kernel
├── paper/                    LaTeX source, figures, compiled preprint
└── data/                     measurement data quoted in the paper
```

## Quick start: Python

```bash
pip install -r requirements.txt
python demo_warpfield.py
python demo_pathwise.py
python demo_warped_pathwise.py
```

Each demo prints timings and writes a figure to `outputs/` and a short report to
`reports/`.

## Quick start: Blender add-on

1. Blender 4.0 or newer (tested on Blender 5.3 LTS).
2. `Edit > Preferences > Add-ons > Install...` and choose
   `blender_addon/warped_gpis.zip`, then enable **Object: Warped GPIS Tool**.
3. **Quit Blender completely and reopen it.** Blender only reloads the
   top-level module on upgrade, so the restart is required.
4. Press `N` in the 3D viewport, open the **Warped GPIS** tab, then:

```
1. Add Plane
7. Apply Paper Look        white background, studio light, paper palette
3. Live Sculpt             paint; the stroke becomes the warp guide
4. Show Direction Field    hue = stretch axis, brightness = stretch ratio
8. Render Turntable        outputs/demo_video/warped_gpis_demo.mp4
```

Brush keys while sculpting: left drag paints, `Ctrl` inverts, wheel or `[` `]`
resizes, `C` cycles the channel, `D` toggles the live overlay, right click or
`Esc` exits.

For the resource readouts, install the optional packages into the Python that
ships with Blender (version number will differ):

```bat
"C:\Program Files\Blender Foundation\Blender 5.3\5.3\python\bin\python.exe" ^
    -m pip install psutil nvidia-ml-py
```

## Paper

- Compiled preprint: [`paper/main.pdf`](paper/main.pdf)
- Source: `paper/main.tex` (`acmart`, `acmtog` option, the ACM TOG / SIGGRAPH
  journal-track template), figures in `paper/figures/`

```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Data

`data/*.json` holds the raw measurements behind the tables: first-order
accuracy, epsilon trade-off, parameter search, 3D orientation, theory
verification, stroke latency, and the supplementary sweep. Each file records
the configuration, the per-configuration metrics, and the resource peaks of the
run that produced it.

## Scope

The guarantees are those of the UV chart in which the warp is defined; strongly
stretched parameterizations remain open. This is an interactive preview at
editing resolution, not a real-time production tool.

## Citation

```bibtex
@article{warpedgpis2026,
  title   = {Warped GPIS: Curve-Driven, Fold-Free Anisotropy for
             Stochastic Surfaces},
  author  = {Anonymous},
  journal = {Preprint},
  year    = {2026},
  note    = {Code: https://github.com/ccartermices/warpedGPIS}
}
```

See [`USAGE.txt`](USAGE.txt) for the full manual, including the panel reference,
the reproduction commands, and troubleshooting.
