from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

@dataclass
class Annotation:
    id: str
    layer: str
    label: str
    anchor_point: np.ndarray
    anchor_direction: np.ndarray
    color: tuple[float, float, float]
    measured: Optional[float] = None
    designator: Optional[str] = None
    symbol_kind: Optional[str] = None
    value_text: Optional[str] = None
    datum_refs: list[str] = field(default_factory=list)
    dimension_icon: str = ''
    attached_datum_labels: list[str] = field(default_factory=list)
    source_line_start: Optional[int] = None
    source_line_end: Optional[int] = None
    face_ids: list[str] = field(default_factory=list)
    combined_annotations: list['Annotation'] = field(default_factory=list)
    count: int = 1
    size_endpoints: Optional[tuple[np.ndarray, np.ndarray]] = None
    size_end_normal_sign: int = 0
    size_nominal_value: Optional[float] = None
    cylinder_axis: Optional[tuple[np.ndarray, np.ndarray, float]] = None
    sub_anchor_recipe: Optional[dict] = None
    anchor_candidates: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    dimension_face_options: list[tuple[str, tuple[np.ndarray, np.ndarray]]] = field(default_factory=list)
