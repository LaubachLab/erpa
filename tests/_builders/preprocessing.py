"""Runs process_session on synthetic recordings."""


from _builders.drift import EAR_NODES
from _builders.drift import F0
from erpa.core.config import RigConfig
from erpa.preprocessing import process_session


def run(record, **kwargs):
    config = RigConfig(framerate=25, posterior_nodes=EAR_NODES, centroid_nodes=EAR_NODES,
                       heading_node=None, pre_s=2, post_s=2)
    return process_session(**record, frame0_time=F0, config=config, **kwargs)
