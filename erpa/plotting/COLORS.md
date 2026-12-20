# ERPA Plotting Colors

## Categorical and Semantic Palette

ERPA uses an eight-color categorical palette adapted from Okabe and Ito (2008) in this fixed cycle order:

| Position | Name (`OKABE_ITO` key) | Hex | Common semantic role in ERPA figures |
|---|---|---|---|
| 1 | `blue` | `#0072B2` | Post-entry / outbound trajectory, head-direction handle, negative heatmap pole |
| 2 | `vermilion` | `#D55E00` | Path-direction handle, consensus outliers, positive heatmap pole |
| 3 | `bluish_green` | `#009E73` | Categorical trial group |
| 4 | `reddish_purple` | `#CC79A7` | Categorical trial group |
| 5 | `sky_blue` | `#56B4E9` | Pre-entry approach trajectory |
| 6 | `orange` | `#E69F00` | Categorical group or event marker |
| 7 | `olive` | `#787221` | High-contrast replacement for Okabe–Ito yellow on white backgrounds |
| 8 | `silver` | `#A0A0A0` | Neutral reference traces, unflagged trials, replacement for black |

In this adaptation, `olive` replaces bright yellow because bright yellow has poor luminance contrast on white paper and screens. Likewise, `silver` replaces pure black to reserve dark ink for axes, labels, and text.

- **Categorical series:** Multi-group plots cycle through the eight colors in `OKABE_ITO_COLORS`, also exported as `OKABE_CYCLE`.
- **Diverging correlation heatmaps:** `corr_clustermap` interpolates linearly from `blue` (`#0072B2`) for negative correlations, through white (`#FFFFFF`) at zero, to `vermilion` (`#D55E00`) for positive correlations.
- **Backward-compatible color aliases:** Looking up `"yellow"`, `"black"`, or `"vermillion"` (double `l`) in `OKABE_ITO` resolves to `olive`, `silver`, and `vermilion`, respectively. Iterating over `OKABE_ITO` yields only the eight canonical keys listed above.

## Applying the Palette in Custom Figures

Importing `erpa` or `erpa.colors` leaves Matplotlib unimported and preserves global plot settings. Import `OKABE_ITO`, `OKABE_ITO_COLORS`, or `OKABE_CYCLE` from `erpa.colors` or `erpa.plotting` and apply them directly to your axes:

```python
import matplotlib.pyplot as plt
import numpy as np
from erpa.colors import OKABE_ITO, OKABE_ITO_COLORS

time_s = np.linspace(0.0, 0.6, 16)
speed_cm_s = 30.0 * np.sin(np.pi * time_s / 0.6)

fig, ax = plt.subplots(figsize=(4.5, 3.0))
ax.set_prop_cycle(color=OKABE_ITO_COLORS)
ax.plot(time_s, speed_cm_s, color=OKABE_ITO["olive"], linewidth=2.0, label="Outbound speed")
ax.set_xlabel("Time from center exit (s)")
ax.set_ylabel("Centroid speed (cm/s)")
ax.legend(frameon=False)
plt.close(fig)
```

## Acknowledgments

This palette adapts the Color Universal Design (CUD) work of Masataka Okabe and Kei Ito:

Okabe, M., & Ito, K. (2008). *Color Universal Design (CUD): How to make figures and presentations that are friendly to colorblind people.* <https://jfly.uni-koeln.de/color/>

Mark Laubach developed the ERPA white-background adaptation using [Coolors](https://coolors.co/) and [Viz Palette](https://projects.susielu.com/viz-palette). We acknowledge these tools and the original Color Universal Design work that informed the palette.
