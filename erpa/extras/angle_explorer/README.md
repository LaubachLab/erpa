# Head and Path Angle Signals in ERPA

Head direction describes where the animal's head points from tracked head keypoints. Path direction describes where the body centroid moves from frame to frame. ERPA expresses both directions relative to a task reference line using four bounded trigonometric signals (`_cos` and `_sin`), plus a fifth reference-free signal (`head_path_alignment`) that compares head direction directly against movement direction.

The diagrams and table below illustrate the `chosen_port` reference, which is the instantaneous line from the animal to the chosen port. By default, `process_session` saves these column names using the `chosen_axis` arena reference; read [Two References: Chosen Port and Chosen Axis](#two-references-chosen-port-and-chosen-axis) before interpreting saved values.

| Display label | ERPA column name | Value of $+1$ | Value of $0$ | Value of $-1$ |
|---|---|---|---|---|
| `head cos` | `head_to_chosen_cos` | Head aligned with reference direction | Head perpendicular ($90^\circ$) to reference | Head pointed directly opposite reference |
| `head sin` | `head_to_chosen_sin` | Head turned $90^\circ$ to the $+$ side of reference | Head on the reference line (toward or away) | Head turned $90^\circ$ to the $-$ side of reference |
| `path cos` | `path_to_chosen_cos` | Moving straight along reference direction | Moving perpendicular ($90^\circ$) to reference | Moving straight opposite reference |
| `path sin` | `path_to_chosen_sin` | Moving $90^\circ$ to the $+$ side of reference | Moving along the reference line (toward or away) | Moving $90^\circ$ to the $-$ side of reference |
| `head–path cos` | `head_path_alignment` | Looking ahead in the direction of travel | Head perpendicular ($90^\circ$) to movement | Moving backward opposite head direction |

<img src="images/png/fig1_reference_frame.png" alt="An animal between the center port and the chosen port. A dashed reference line runs from the animal to the chosen port. The head and path arrows sit on opposite sides of it." style="zoom:75%;" />

**Figure 1.** Instantaneous `chosen_port` reference geometry. The dashed line runs from the animal's centroid to the chosen port. $\theta_{\text{head}}$ is the angle from the reference line to the head-direction arrow, and $\theta_{\text{path}}$ is the angle from the reference line to the centroid movement arrow.

Head direction and movement direction often diverge during deliberation, scanning, or withdrawal from a port. `head_path_alignment` quantifies that divergence directly. Because path direction comes from frame-to-frame centroid displacement, `path_to_chosen_cos`, `path_to_chosen_sin`, and `head_path_alignment` require physical movement and become `NaN` when centroid speed drops below `min_path_speed_px_s` (default $2.0\text{ px/s}$).

## How Cosine and Sine Decompose an Orientation Vector

<img src="images/png/fig2_cos_sin_components.png" alt="Unit circle with an arrow at 35 degrees. Its reach along the reference is the cosine, 0.82. Its reach to the side is the sine, 0.57." style="zoom:60%;" />

**Figure 2.** Representing a direction as a unit arrow of length $1$. Its projection along the reference arrow is $\cos(\theta)$, and its projection perpendicular to the reference arrow is $\sin(\theta)$ ($+$ is counterclockwise in this diagram).

- **Cosine measures alignment along the reference direction:** $\cos(\theta)$ equals $+1$ when the unit arrow points straight along the reference, $0$ when turned $90^\circ$ sideways, and $-1$ when pointing straight opposite the reference. Cosine is symmetric across left and right turns of equal size.
- **Sine measures lateral rotation of the direction vector off the reference direction:** $\sin(\theta)$ measures how far the head or movement unit arrow projects perpendicular to the reference line rather than the spatial position offset of the animal's centroid. Its sign indicates the side of the reference line toward which the arrow points, and its magnitude reaches $1$ at a $90^\circ$ lateral turn. Sine alone cannot distinguish forward ($0^\circ$) from backward ($180^\circ$) because both project to $0$ laterally.

## Five Example Head Orientations

![Five panels. The head points at the chosen port, half turned to the + side, side-on to the + side, side-on to the − side, and directly away.](images/png/fig3_head_directions.png)

**Figure 3.** Five head orientations relative to the same reference line, showing how the `(cos, sin)` pair distinguishes forward versus backward aim and $+$ versus $-$ lateral turns.

## Reference-Free Head–Path Coordination

![Four panels. The animal moves right in each. The head points the same way, 60 degrees to one side, 60 degrees to the other side, and directly backward.](images/png/fig4_head_path_alignment.png)

**Figure 4.** `head_path_alignment` equals $\cos(\theta_{\text{head}} - \theta_{\text{path}})$, comparing the blue head arrow directly against the orange movement arrow. Because the reference line cancels out of $\theta_{\text{head}} - \theta_{\text{path}}$, `head_path_alignment` is identical under every coordinate reference. Turning the head $+60^\circ$ or $-60^\circ$ off the travel vector yields the same alignment ($+0.50$).

## Why Store `(cos, sin)` Pairs Instead of Raw Angles?

Raw wrapped angles jump discontinuously at $\pm 180^\circ$ ($\pm \pi\text{ rad}$, where rad denotes radians). For example, suppose an animal points nearly straight away from the reference at $-170^\circ$ on frame 1 and $+170^\circ$ on frame 2. Physically, the head turns by only $20^\circ$. Numerically, however, the values sit $340^\circ$ apart, and their arithmetic mean is $0^\circ$, which points in the exact opposite direction.

Projecting the angle onto $(\cos\theta, \sin\theta)$ removes the wrap-around seam. Both $-170^\circ$ and $+170^\circ$ have $\cos\theta = -0.98$, whereas $\sin\theta$ shifts smoothly from $-0.17$ to $+0.17$. Their component-wise mean is $(-0.98, 0.00)$, which points accurately at $180^\circ$. Because $(\cos\theta, \sin\theta)$ varies continuously for every physical rotation, you can average, standardize, regress, and search the pair for multivariate time-series motifs without wrap-around spikes.

## Two References: Chosen Port and Chosen Axis

- **`chosen_port` (moving target-bearing reference):** Zero points along the instantaneous line from the animal's current centroid to the chosen port. As the animal moves through the arena, this reference line rotates with it. A cosine of $+1$ means the head or movement vector aims straight at the chosen port at that instant (`heading_error_chosen_rad` and `path_error_chosen_rad`).
- **`chosen_axis` (fixed arena reference, ERPA default):** Zero points straight at the port wall, perpendicular to the choice axis. ERPA mirrors the lateral sign by choice so $+90^\circ$ ($\sin = +1$) always points parallel to the wall toward the chosen port (`head_angle_chosen_rad` and `path_angle_chosen_rad`). Under `chosen_axis`, $\cos = +1$ means facing the port wall and $\sin = +1$ means oriented laterally toward the chosen side. Default motif searches and the saved `*_Continuous.parquet` columns `head_to_chosen_cos`, `head_to_chosen_sin`, `path_to_chosen_cos`, and `path_to_chosen_sin` all use `chosen_axis`.

All unit-circle relationships in this guide hold identically under both references. Changing `angle_reference` rotates the zero reference arrow for the four orientation signals while leaving `head_path_alignment` unchanged.

## Why Use Cosine (Not Sine) for Head–Path Coordination?

<img src="images/png/fig6_cos_vs_sin.png" alt="Cosine and sine of the head minus path angle from −180 to +180 degrees. Cosine is +1 when aligned and −1 when opposed. Sine is 0 in both cases." style="zoom: 50%;" />

**Figure 5.** Comparison of $\cos(\theta_{\text{head}} - \theta_{\text{path}})$ and $\sin(\theta_{\text{head}} - \theta_{\text{path}})$ across $-180^\circ$ to $+180^\circ$. Open circles highlight that sine collapses to $0$ both when the animal moves straight ahead ($0^\circ$) and when it backs straight away ($180^\circ$).

1. **Cosine measures vector agreement:** $\cos(\theta_{\text{head}} - \theta_{\text{path}})$ equals the dot product of the head and movement unit vectors: $+1$ when aligned, $0$ when orthogonal, and $-1$ when opposed.
2. **Sine conflates forward locomotion with backing up:** Both $0^\circ$ (running straight ahead) and $180^\circ$ (backing straight out of a port) give $\sin = 0.00$, whereas cosine cleanly separates them as $+1.00$ and $-1.00$.
3. **Sine cancels across symmetric head scanning:** If an animal sweeps its head $+60^\circ$ on half the frames and $-60^\circ$ on the other half while moving forward, its mean sine is $0.00$, which is indistinguishable from rigid $0^\circ$ alignment. By contrast, its mean cosine is $+0.50$.
4. **Cosine is invariant to image handedness and side mirroring:** $+60^\circ$ and $-60^\circ$ produce identical cosines, so `head_path_alignment` keeps the same sign under camera reflections, choice mirroring, or changes in `angle_reference`.
5. **Trade-off near $0^\circ$:** Cosine has zero slope at $0^\circ$ ($\pm 15^\circ$ still yields $+0.97$). This flatness makes it insensitive to small tracking jitter around forward alignment at the cost of fine angular resolution near $0^\circ$.

| $\theta_{\text{head}} - \theta_{\text{path}}$ | $\cos(\theta_{\text{head}} - \theta_{\text{path}})$ | $\sin(\theta_{\text{head}} - \theta_{\text{path}})$ |
|:--:|:--:|:--:|
| $0^\circ$ | $+1.00$ | $0.00$ |
| $+15^\circ$ | $+0.97$ | $+0.26$ |
| $+60^\circ$ | $+0.50$ | $+0.87$ |
| $-60^\circ$ | $+0.50$ | $-0.87$ |
| $+90^\circ$ | $0.00$ | $+1.00$ |
| $+180^\circ$ | $-1.00$ | $0.00$ |

**Recovering signed head lead when needed:** $\sin(\theta_{\text{head}} - \theta_{\text{path}})$ answers a different behavioral question: which side the head leads the travel path. Because of the trigonometric difference identity, the four stored orientation signals already determine it exactly without storing a sixth column:

$$\sin(\theta_{\text{head}} - \theta_{\text{path}}) = \sin\theta_{\text{head}}\cos\theta_{\text{path}} - \cos\theta_{\text{head}}\sin\theta_{\text{path}}$$

## Running the Interactive Angle Explorer

<img src="images/png/fig5_angle_explorer_app.png" alt="The angle explorer app. An animal with draggable head and path handles on the left. Bars for the five signals on the right." style="zoom:50%;" />

**Figure 6.** The interactive Angle Explorer (`erpa_angle_explorer.py`).

- **Controls:** Drag the blue handle to rotate the head or the orange handle to rotate the movement vector, use the bottom sliders, or press the arrow keys. Press $\leftarrow$ or $\rightarrow$ to rotate the head by $5^\circ$, press $\uparrow$ or $\downarrow$ to rotate the path by $5^\circ$, and hold `Shift` to step by $15^\circ$. Five preset buttons load canonical behavioral postures: *On course*, *Head leads turn*, *Scanning*, *Backing away*, and *Turned away*. The muted sixth bar displays $\sin(\theta_{\text{head}} - \theta_{\text{path}})$ for visual contrast only; ERPA omits this signal from saved tables.

The app requires only `numpy` and `matplotlib`. Launch a desktop window from a terminal:

```bash
erpa-angle-explorer
erpa-angle-explorer --head 45 --path 10
python -m erpa.extras.angle_explorer --head 45 --path 10
```

Render a posture directly to a Portable Network Graphics (PNG), Scalable Vector Graphics (SVG), or Portable Document Format (PDF) file without opening a window:

```bash
erpa-angle-explorer --head 0 --path 180 --save backing_away.png
```

You can embed the interactive widget inside a Jupyter notebook with `ipympl`. Assign the instance to a variable such as `explorer_app` to prevent Python garbage collection from disconnecting the interactive controls:

```python
%matplotlib widget
from erpa.extras.angle_explorer import AngleExplorer

explorer_app = AngleExplorer(head=30.0, path=-15.0)
```

## Package Files

- `erpa_angle_explorer.py`: Interactive Matplotlib application and command-line interface (CLI) entry point.
- `images/png/`: Raster figures embedded in this guide (`fig1_reference_frame.png` through `fig6_cos_vs_sin.png`).
- `images/svg/`: Editable-text vector sources for all six figures.
