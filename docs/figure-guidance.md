# Figure guidance

These rules apply to report figures in this repository. They follow the
labeling used by PyBaMM and keep axis text readable on a small plot.

## What PyBaMM labels

The installed PyBaMM 26.12.0.0 package ships plotting modules and no example
notebooks. The public
[Tutorial 3 notebook](https://github.com/pybamm-team/PyBaMM/blob/v25.8.0/docs/source/examples/notebooks/getting_started/tutorial-3-basic-plotting.ipynb)
and `pybamm.QuickPlot` use the same conventions:

- Time axes are labeled `Time [s]`, `Time [min]`, or `Time [h]`.
- Variable names carry units in brackets, such as `Voltage [V]` and
  `Electrolyte concentration [mol.m-3]`.
- Spatial plots use the through-cell coordinate `x`. QuickPlot defaults to
  micrometres and labels the axis `x [µm]`.
- One-dimensional spatial plots draw vertical lines at internal boundaries
  between the anode, separator, and cathode.
- QuickPlot lays three concentration variables in one row, uses white axes
  with black spines, about three spatial x ticks, and a line width near the
  matplotlib default.

## Rules

- Make the figure small enough that axis labels, ticks, and legends stay
  large relative to the plot.
- Use high-contrast series colors. In the SPMe report, SPMe is black and DFN
  is red.
- Do not put a title above the figure. Put the explanation in the caption.
  Axis labels and units belong next to the axis.
- Concentration figures plot the real through-cell coordinate `x [µm]`.
  They do not use a normalized region coordinate. Vertical lines mark the
  anode, separator, and cathode.
- Match PyBaMM QuickPlot chrome where it does not break the rules above:
  DejaVu-style sans text, white axes, black spines, solid gray boundary
  lines, and concentration units written `[mol.m-3]` next to the axis.
  End-of-discharge concentration uses a compact one-row layout like
  QuickPlot. Particle panels still span the full through-cell `x` axis.
  Anode and cathode particle panels share one y-axis scale covering both
  electrodes. Electrolyte keeps its own scale.
- Keep recorded scores, captions that quote those scores, and the plotted
  data unchanged when restyling a snapshot.
- Review uses phone-preview images a reviewer can open. SVG files remain the
  source plots.

## SPMe prediction report

The committed snapshot is
[`docs/evidence/spme-chen2020-prediction/`](evidence/spme-chen2020-prediction/).
Open the JPEG phone previews listed in that directory’s `README.md`.
