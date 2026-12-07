from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np

@dataclass
class TriangleSoup:
    points: np.ndarray
    triangles: np.ndarray
    normal_hint: Optional[np.ndarray] = None
