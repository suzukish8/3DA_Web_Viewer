from __future__ import annotations
from dataclasses import dataclass
from typing import Union
import numpy as np

@dataclass
class Vertex:
    id: str
    point: np.ndarray

@dataclass
class LineCurve:
    id: str
    start: np.ndarray
    end: np.ndarray

@dataclass
class ArcCurve:
    id: str
    radius: float
    center: np.ndarray
    dir_beg: np.ndarray
    normal: np.ndarray
    domain: tuple[float, float]

@dataclass
class EllipseCurve:
    id: str
    semi_major: float
    semi_minor: float
    center: np.ndarray
    dir_beg: np.ndarray
    normal: np.ndarray
    domain: tuple[float, float]

@dataclass
class NurbsCurve:
    id: str
    order: int
    knots: np.ndarray
    ctrl: np.ndarray
    weights: 'np.ndarray | None'
    domain: tuple[float, float]

@dataclass
class UnknownCurve:
    id: str
    xml_tag: str
Curve = Union[LineCurve, ArcCurve, EllipseCurve, NurbsCurve, UnknownCurve]

@dataclass
class CoEdge:
    edge_id: str
    turned: bool

@dataclass
class Loop:
    id: str
    form: str
    coedges: list[CoEdge]

@dataclass
class Edge:
    id: str
    curve_id: str
    vertex_beg_id: str
    vertex_end_id: str

@dataclass
class Surface:
    id: str

@dataclass
class PlaneSurface(Surface):
    origin: np.ndarray
    dir_u: np.ndarray
    dir_v: np.ndarray

@dataclass
class CylinderSurface(Surface):
    diameter: float
    length: float
    axis_point: np.ndarray
    axis_dir: np.ndarray
    dir_beg: np.ndarray
    domain_angle: tuple[float, float]

@dataclass
class ConeSurface(Surface):
    diameter_bottom: float
    diameter_top: float
    length: float
    axis_point: np.ndarray
    axis_dir: np.ndarray
    dir_beg: np.ndarray
    domain_angle: tuple[float, float]

@dataclass
class NurbsSurface(Surface):
    order_u: int
    order_v: int
    knots_u: np.ndarray
    knots_v: np.ndarray
    ctrl: np.ndarray
    weights: 'np.ndarray | None'

@dataclass
class UnknownSurface(Surface):
    xml_tag: str

@dataclass
class OcctSurface(Surface):
    kind: str

@dataclass
class Face:
    id: str
    label: str
    color: tuple[float, float, float]
    turned: bool
    surface_id: str
    loop_ids: list[str]

@dataclass
class Body:
    id: str
    face_ids: list[str]
    loop_ids: list[str]
    edge_ids: list[str]
    vertex_ids: list[str]
