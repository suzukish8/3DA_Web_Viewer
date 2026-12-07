from __future__ import annotations
import numpy as np
from qif_viewer.model.document import QifDocument

def bbox_diagonal(doc: QifDocument) -> float:
    if not doc.vertices:
        return 1.0
    pts = np.array([v.point for v in doc.vertices.values()])
    return float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))

def loop_chain_tolerance(doc: QifDocument) -> float:
    return max(bbox_diagonal(doc) * 0.0001, 1e-06)
