"""Helpers for PX4 uORB topic names exposed through uxrce-dds."""


def fmu_out_topic(ns: str, name: str, msg_cls) -> str:
    """Name of the ``fmu/out`` topic for ``name``, following PX4's message versioning.

    PX4 publishes versioned messages as ``<topic>_v<MESSAGE_VERSION>``; the version is taken from the
    installed px4_msgs so the node matches whatever PX4 it was built against (unversioned when 0 or absent).
    """
    version = getattr(msg_cls, 'MESSAGE_VERSION', 0)
    return f'{ns}/fmu/out/{name}' + (f'_v{version}' if version > 0 else '')
