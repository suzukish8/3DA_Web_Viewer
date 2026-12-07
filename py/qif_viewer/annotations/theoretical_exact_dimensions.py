from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
from qif_viewer.annotations.anchors import resolve_anchor, resolve_cylinder_axis, resolve_sub_anchor_recipe
from qif_viewer.geometry.datum_system import DatumSystemFrame
from qif_viewer.model.document import QifDocument
_NEGLIGIBLE = 1e-06

@dataclass
class TheoreticalExactDimension:
    characteristic_nominal_id: str
    drf_id: str
    datum_label: str
    kind: str
    value: float
    foot_point: np.ndarray
    feature_point: np.ndarray
    relation: str = 'DISTANCE'
    datum_normal: Optional[np.ndarray] = None
    feature_dir: Optional[np.ndarray] = None
    is_axis: bool = False
    axis_extent: Optional[tuple] = None

def _feature_anchor(feature_nominal_ids: list[str], doc: QifDocument) -> Optional[tuple[np.ndarray, Optional[np.ndarray], bool, Optional[tuple]]]:
    for fid in feature_nominal_ids:
        fn = doc.feature_nominals.get(fid)
        if fn is None:
            continue
        anchor = resolve_anchor(fn, doc)
        if anchor is None:
            continue
        point = np.asarray(anchor[0], dtype=float)
        direction = None if anchor[1] is None else np.asarray(anchor[1], dtype=float)
        cyl = resolve_cylinder_axis([fid], doc)
        if cyl is not None:
            axis_point, axis_dir, _radius = cyl
            t0 = float(np.dot(point - axis_point, axis_dir))
            point = axis_point + axis_dir * t0
            extent = None
            recipe = resolve_sub_anchor_recipe([fid], doc)
            if recipe is not None and recipe.get('kind') == 'cylinder':
                d = np.asarray(recipe['axis_dir'], dtype=float)
                a0 = np.asarray(recipe['axis_point'], dtype=float)
                t_here = float(np.dot(point - a0, d))
                extent = (point + d * (float(recipe['proj_min']) - t_here), point + d * (float(recipe['proj_max']) - t_here))
            return (point, axis_dir, True, extent)
        return (point, direction, False, None)
    return None

def compute_theoretical_exact_dimensions(doc: QifDocument, datum_systems: dict[str, DatumSystemFrame]) -> list[TheoreticalExactDimension]:
    results: list[TheoreticalExactDimension] = []
    for nominal in doc.characteristic_nominals.values():
        definition = doc.characteristic_definitions.get(nominal.definition_id)
        if definition is None or not definition.datum_reference_frame_id:
            continue
        frame = datum_systems.get(definition.datum_reference_frame_id)
        if frame is None or not frame.members:
            continue
        found = _feature_anchor(nominal.feature_nominal_ids, doc)
        if found is None:
            continue
        point, fdir, is_axis, axis_extent = found
        for member in frame.members:
            if member.kind == 'PLANE':
                nd = np.asarray(member.direction, dtype=float)
                nd = nd / (np.linalg.norm(nd) or 1.0)
                signed = float(np.dot(point - member.point, nd))
                foot = point - nd * signed
                relation = 'DISTANCE'
                if fdir is not None and np.linalg.norm(fdir) > 1e-09:
                    c = abs(float(np.dot(fdir / np.linalg.norm(fdir), nd)))
                    if is_axis:
                        relation = 'PERPENDICULAR' if c > 0.999 else 'DISTANCE' if c < 0.01 else ''
                    else:
                        relation = 'DISTANCE' if c > 0.999 else 'PERPENDICULAR' if c < 0.01 else ''
                if not relation:
                    continue
                if relation == 'DISTANCE' and abs(signed) < _NEGLIGIBLE:
                    continue
                results.append(TheoreticalExactDimension(characteristic_nominal_id=nominal.id, drf_id=frame.id, datum_label=member.label, kind='PLANE', value=signed, foot_point=foot, feature_point=point, relation=relation, datum_normal=nd, feature_dir=None if fdir is None else np.asarray(fdir, dtype=float), is_axis=is_axis, axis_extent=axis_extent))
            else:
                along = float(np.dot(point - member.point, member.direction))
                closest_on_axis = member.point + member.direction * along
                value = float(np.linalg.norm(point - closest_on_axis))
                if value < _NEGLIGIBLE:
                    continue
                results.append(TheoreticalExactDimension(characteristic_nominal_id=nominal.id, drf_id=frame.id, datum_label=member.label, kind='AXIS', value=value, foot_point=closest_on_axis, feature_point=point))
    return results
