"""Shared ERPA plotting colors, adapted from Okabe and Ito (2008).

The ordered palette uses olive and silver for figures on white backgrounds.
Mark Laubach developed this adaptation using Coolors (https://coolors.co/)
and Viz Palette (https://projects.susielu.com/viz-palette).

Reference: Okabe, M., & Ito, K. (2008). Color Universal Design (CUD): How to
make figures and presentations that are friendly to colorblind people.
https://jfly.uni-koeln.de/color/

Importing this module does not import Matplotlib or change global plot settings.
"""

__all__ = ["OKABE_ITO", "OKABE_ITO_COLORS", "OKABE_CYCLE"]


class _ColorNames(dict):
    """Named colors with lookup aliases that do not extend the color cycle."""

    def __missing__(self, name):
        aliases = {"yellow": "olive", "black": "silver", "vermillion": "vermilion"}
        if name in aliases:
            return self[aliases[name]]
        raise KeyError(name)

    def get(self, name, default=None):
        try:
            return self[name]
        except KeyError:
            return default


OKABE_ITO = _ColorNames({
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "bluish_green": "#009E73",
    "reddish_purple": "#CC79A7",
    "sky_blue": "#56B4E9",
    "orange": "#E69F00",
    "olive": "#787221",
    "silver": "#A0A0A0",
})

OKABE_ITO_COLORS = list(OKABE_ITO.values())
OKABE_CYCLE = OKABE_ITO_COLORS
