"""
erpa.core.config - Rig and pose-model configuration.

Collects the calibration values and node names that are specific to one camera,
one arena, and one SLEAP model into a single object. Adapting ERPA to a new
setup then means building one RigConfig, not hunting down scattered module
constants and default arguments.

posterior_nodes and heading_node name keypoints in your pose model, so they
have no defaults. Every RigConfig must set them. The other fields have package
defaults, collected in RIG_DEFAULTS. The module-level constants in
erpa.core.session are sourced from RIG_DEFAULTS, so the field defaults below
are the single place those values are defined.

Pass a RigConfig to erpa.core.session.load_session to set the rig for a
session. Explicit keyword arguments to that function still win over the config,
so a one-off change does not require building a new config.

The pixels-to-cm scale is deliberately not a field here. It is derived per
session from the port layout and port_spacing_cm, since a fixed factor is tied
to one resolution. Both routes call erpa.spatiotemporal.spatial.cm_per_pixel.

Prefer measured ports. Pass ports_record or port_reference_h5 to load_session
and the scale comes from fixed landmarks read directly from an H5 or a saved
record. Without one, load_session falls back to estimating ports from where the
animal was at center and choice entry, in a two-pass build. The
PIXEL_TO_CM_CONVERSION constant in erpa.core.session is only a fallback when
the ports are not both located. Distances from the spatial module always use
the port-derived scale.
"""

from dataclasses import MISSING, dataclass, fields, replace
from typing import Optional, Tuple


@dataclass(frozen=True, kw_only=True)
class RigConfig:
    """Settings for one recording rig and one pose model.

    A rig configuration collects the values that depend on the camera, the
    arena, and the pose-estimation model. Build one for each setup and pass it
    to ``load_session`` or ``process_session``.

    Two settings have no default, because they name body points in your pose
    model. ``posterior_nodes`` names the points that define the back of the
    head. ``heading_node`` names the point that defines where the head
    points. For a model that tracks only the two ears, set ``heading_node``
    to None. Heading is then taken perpendicular to the line between the
    ears.

    Parameters
    ----------
    posterior_nodes : tuple of str
        Names of the body points that define the back of the head. With
        ``heading_node=None`` this must be the ordered pair
        ``("left point", "right point")``, for example
        ``("leftear", "rightear")``.
    heading_node : str or None
        Name of the body point at the front of the head, for example
        ``"nose"``. Use None for an ear-only model.
    centroid_nodes : tuple of str or None, optional
        Body points averaged to give the animal's position. None averages
        every tracked point. Default is None.
    heading_sign : int, optional
        Which side of the ear line counts as forward, 1 or -1. Used only when
        ``heading_node`` is None. Find it once per rig with
        ``solve_heading_sign``. Default is 1.
    framerate : float, optional
        Nominal video frame rate, in frames per second (Hz). Default is 25.0.
    smoothing_window : int, optional
        Length of the Savitzky-Golay smoothing window for speed, in video
        frames. Default is 6.
    poly_order : int, optional
        Polynomial order of the Savitzky-Golay smoothing for speed.
        Default is 3.
    pose_outlier_threshold : float, optional
        Frame-to-frame jump, in pixels, above which a single-frame jump is
        treated as a tracking error and replaced. Default is 90.0.
    port_spacing_cm : float, optional
        Physical distance between adjacent ports, in cm. The pixel-to-cm
        scale of each session comes from this distance and the measured port
        positions. Default is 4.0.
    pre_s : float, optional
        Time kept before center entry in each trial window, in seconds.
        Default is 0.5.
    post_s : float, optional
        Time kept after choice entry in each trial window, in seconds.
        Default is 1.0.
    min_velocity_threshold : float, optional
        Lowest speed that counts as a movement peak, in cm/s. Default is 9.0.
    max_velocity_search_window : int, optional
        How far to look forward for a speed peak, in video frames.
        Default is 30.
    min_velocity_search_window : int, optional
        How far to look for a speed minimum at the start of a trial, in
        video frames. Default is 15.
    min_rest_velocity : float, optional
        Speed below which the animal counts as at rest when no peak is
        known, in cm/s. Default is 6.0.
    rest_velocity_fraction : float, optional
        Rest speed as a fraction of the trial's peak speed, from 0 to 1.
        Default is 0.2.

    Raises
    ------
    ValueError
        If ``posterior_nodes`` is empty, repeats a name, or is a single
        string, or if ``heading_node`` is blank.

    See Also
    --------
    erpa.core.session.load_session : Load one session with these settings.
    erpa.preprocessing.process_session : Process one session end to end.

    Examples
    --------
    An ear-only pose model filmed at 25 frames per second.

    >>> from erpa import RigConfig
    >>> rig = RigConfig(posterior_nodes=("leftear", "rightear"), heading_node=None)
    >>> rig.framerate
    25.0
    >>> rig.port_spacing_cm
    4.0

    A model with a nose point, filmed at 50 frames per second.

    >>> rig_fast = RigConfig(posterior_nodes=("leftear", "rightear"),
    ...                      heading_node="nose", framerate=50.0)
    >>> rig_fast.heading_node
    'nose'
    """

    # Pose-model node names. Required. heading_node=None selects the
    # ear-perpendicular convention; posterior_nodes is then the ordered pair
    # (left, right). centroid_nodes=None averages all nodes.
    posterior_nodes: Tuple[str, ...]
    heading_node: Optional[str]
    centroid_nodes: Optional[Tuple[str, ...]] = None
    heading_sign: int = 1

    # Acquisition.
    framerate: float = 25.0

    # Velocity smoothing, Savitzky-Golay.
    smoothing_window: int = 6
    poly_order: int = 3

    # Pose cleaning.
    pose_outlier_threshold: float = 90.0     # pixel jump that flags a bad frame

    # Arena geometry. Adjacent ports are this far apart, used to derive the
    # pixels-to-cm scale per session.
    port_spacing_cm: float = 4.0

    # Trial window, seconds before center entry and after choice entry.
    pre_s: float = 0.5
    post_s: float = 1.0

    # Velocity-peak detection.
    min_velocity_threshold: float = 9.0      # cm/s floor for a peak
    max_velocity_search_window: int = 30     # frames forward to a peak
    min_velocity_search_window: int = 15     # frames to a velocity minimum
    min_rest_velocity: float = 6.0           # cm/s fallback floor for a rest minimum
    rest_velocity_fraction: float = 0.2      # rest floor as a fraction of the trial peak

    def __post_init__(self):
        nodes = self.posterior_nodes
        if isinstance(nodes, str) or not isinstance(nodes, (tuple, list)) or not nodes:
            raise ValueError("posterior_nodes must be a nonempty sequence of node names from your pose model.")
        if not all(isinstance(n, str) and n for n in nodes) or len(set(nodes)) != len(nodes):
            raise ValueError("posterior_nodes must contain distinct, nonblank node names.")
        object.__setattr__(self, "posterior_nodes", tuple(nodes))
        if self.heading_node is not None and not (isinstance(self.heading_node, str) and self.heading_node):
            raise ValueError("heading_node must be a node name from your pose model, or None.")
        if self.centroid_nodes is not None:
            if isinstance(self.centroid_nodes, str):
                raise ValueError("centroid_nodes must be a sequence of node names, or None.")
            object.__setattr__(self, "centroid_nodes", tuple(self.centroid_nodes))

    def with_overrides(self, **kw) -> "RigConfig":
        """Return a copy of the settings with some values changed.

        The original settings are left unchanged.

        Parameters
        ----------
        **kw
            Setting names and their new values, for example ``framerate=50.0``
            or ``pre_s=1.0``. Units follow the field descriptions in
            ``RigConfig``.

        Returns
        -------
        RigConfig
            New settings with the named values replaced.

        Examples
        --------
        Widen the trial window to 1 s before center entry and 2 s after choice
        entry.

        >>> from erpa import RigConfig
        >>> rig = RigConfig(posterior_nodes=("leftear", "rightear"), heading_node=None)
        >>> wide = rig.with_overrides(pre_s=1.0, post_s=2.0)
        >>> wide.pre_s, wide.post_s
        (1.0, 2.0)
        >>> rig.pre_s
        0.5
        """
        return replace(self, **kw)


# Package defaults for every field that has one. The node fields have none.
RIG_DEFAULTS = {f.name: f.default for f in fields(RigConfig) if f.default is not MISSING}
