"""Reads the PLY files that the demo writes."""

from pathlib import Path

import numpy as np

TYPES = {"float": "<f4", "uint": "<u4", "int": "<i4"}


def read_ply(path: Path) -> np.ndarray:
    """Returns one structured record for each vertex."""
    data = path.read_bytes()
    marker = b"end_header\n"
    end = data.index(marker) + len(marker)
    fields = []
    count = 0
    for line in data[:end].decode("ascii").splitlines():
        words = line.split()
        if words[:2] == ["element", "vertex"]:
            count = int(words[2])
        elif words[0] == "property":
            fields.append((words[2], TYPES[words[1]]))
    return np.frombuffer(data, dtype=np.dtype(fields), count=count, offset=end)


def positions(vertices: np.ndarray) -> np.ndarray:
    return np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=1)
