"""Public tensor containers and backend errors; no task answers or generators."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Weight:
    qW: np.ndarray
    b: np.ndarray
    z: np.ndarray
    sW: np.ndarray

    @property
    def n(self):
        return self.qW.shape[0]

    @property
    def k(self):
        return self.qW.shape[1] * 2

    def arrays(self):
        return {name: getattr(self, name) for name in ("qW", "b", "z", "sW")}


class UnsupportedBackend(RuntimeError):
    """A legal task input may exceed a particular candidate backend's support."""

