from __future__ import annotations
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Optional, Union
import numpy as np

@dataclass
class PlaneFeatureNominal:
    id: str
    name: str
    feature_definition_id: str
    location: np.ndarray
    normal: np.ndarray
    entity_internal_ids: list[str] = field(default_factory=list)

@dataclass
class CylinderFeatureNominal:
    id: str
    name: str
    feature_definition_id: str
    axis_point: np.ndarray
    axis_dir: np.ndarray
    entity_internal_ids: list[str] = field(default_factory=list)

@dataclass
class GenericFeatureNominal:
    id: str
    name: str
    kind: str
    location: Optional[np.ndarray]
    axis_dir: Optional[np.ndarray]
    raw_element: ET.Element
    entity_internal_ids: list[str] = field(default_factory=list)
FeatureNominal = Union[PlaneFeatureNominal, CylinderFeatureNominal, GenericFeatureNominal]
