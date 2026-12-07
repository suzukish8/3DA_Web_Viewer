from __future__ import annotations
from typing import Optional
import numpy as np
from qif_viewer.model.document import QifDocument
from qif_viewer.model.gdt import CharacteristicDefinition, CharacteristicNominal
from . import types_gdt
from .anchors import count_feature_instances, dimension_face_options, resolve_anchor, resolve_anchor_candidates, resolve_cylinder_axis, resolve_dimension_end_normal_sign, resolve_dimension_endpoints, resolve_face_ids, resolve_sub_anchor_recipe
from .model import Annotation
from .registry import get_spec
from .types_gdt import tolerance_value_text
_PRECEDENCE_ORDER = {'PRIMARY': 0, 'SECONDARY': 1, 'TERTIARY': 2}
_DATUM_COLOR = (0.1, 0.1, 0.85)
_NEVER_COMBINE_TYPES = {'Radius', 'Length'}
_SIZE_DIMENSION_TYPES = {'Width', 'Diameter', 'Length'}
_SUB_ANCHOR_TYPES = {'Diameter', 'Length', 'Width', 'Position'}
_MATERIAL_MODIFIER = {'MAXIMUM': 'Ⓜ', 'MMC': 'Ⓜ', 'MINIMUM': 'Ⓛ', 'LMC': 'Ⓛ'}

def _datum_refs(doc: QifDocument, drf_id: Optional[str]) -> list[str]:
    if drf_id is None:
        return []
    drf = doc.datum_reference_frames.get(drf_id)
    if drf is None or not drf.entries:
        return []
    entries = sorted(drf.entries, key=lambda e: _PRECEDENCE_ORDER.get(e[1], 99))
    return [doc.datums[d_id].label for d_id, _ in entries if d_id in doc.datums]

def _iso_value_text(definition: CharacteristicDefinition, nominal: CharacteristicNominal) -> str:
    text = tolerance_value_text(definition)
    if text == 'MEASURED':
        text = ''
    target = nominal.raw_extra.get('TargetValue')
    if target is not None:
        try:
            target = f'{float(target):g}'
        except ValueError:
            pass
        text = f'{target} {text}'.strip()
    if definition.zone_shape == 'DIAMETRICAL':
        text = f'⌀{text}'
    modifier = _MATERIAL_MODIFIER.get((definition.material_condition or '').upper())
    if modifier:
        text += modifier
    if definition.common_zone:
        text += ' CZ'
    return text

def _average_anchor(feature_nominal_ids: list[str], doc: QifDocument) -> Optional[tuple[np.ndarray, np.ndarray]]:
    anchors = []
    for fid in feature_nominal_ids:
        fn = doc.feature_nominals.get(fid)
        if fn is None:
            continue
        anchor = resolve_anchor(fn, doc)
        if anchor is not None:
            anchors.append(anchor)
    if not anchors:
        return None
    if len(anchors) > 1:
        return anchors[0]
    point = np.mean([a[0] for a in anchors], axis=0)
    direction = np.mean([a[1] for a in anchors], axis=0)
    norm = np.linalg.norm(direction)
    direction = direction / norm if norm > 1e-09 else np.array([0.0, 0.0, 1.0])
    return (point, direction)

def _union_face_ids(feature_nominal_ids: list[str], doc: QifDocument) -> list[str]:
    face_ids: list[str] = []
    seen: set[str] = set()
    for fid in feature_nominal_ids:
        fn = doc.feature_nominals.get(fid)
        if fn is None:
            continue
        for face_id in resolve_face_ids(fn, doc):
            if face_id not in seen:
                seen.add(face_id)
                face_ids.append(face_id)
    return face_ids

def _total_feature_instances(feature_nominal_ids: list[str], doc: QifDocument) -> int:
    total = 0
    for fid in feature_nominal_ids:
        fn = doc.feature_nominals.get(fid)
        if fn is None:
            continue
        total += count_feature_instances(fn, doc)
    return total

def _has_symbol(symbol_kind: Optional[str]) -> bool:
    return symbol_kind is not None and symbol_kind != 'dimension'

def build_annotations(doc: QifDocument) -> list[Annotation]:
    annotations: list[Annotation] = []
    items_by_nominal: dict[str, list] = {}
    for item in doc.characteristic_items.values():
        items_by_nominal.setdefault(item.nominal_id, []).append(item)
    annotation_by_nominal_id: dict[str, Annotation] = {}
    for nominal in doc.characteristic_nominals.values():
        definition = doc.characteristic_definitions.get(nominal.definition_id)
        if definition is None:
            doc.warn(f'CharacteristicNominal {nominal.id}: missing definition {nominal.definition_id}; skipped')
            continue
        anchor = _average_anchor(nominal.feature_nominal_ids, doc)
        if anchor is None:
            doc.warn(f'CharacteristicNominal {nominal.id} ({nominal.type_name}): no resolvable anchor; skipped')
            continue
        item = next(iter(items_by_nominal.get(nominal.id, [])), None)
        spec = get_spec(nominal.type_name, doc.warnings)
        value_text = spec.label_formatter(nominal, definition, item)
        datum_refs = _datum_refs(doc, definition.datum_reference_frame_id)
        label = f'{spec.symbol_ascii} {nominal.designator}: {value_text}'
        if datum_refs:
            label += f" [{'|'.join(datum_refs)}]"
        size_endpoints = None
        size_end_normal_sign = 0
        nominal_value = None
        if nominal.type_name in _SIZE_DIMENSION_TYPES:
            target = nominal.raw_extra.get('TargetValue')
            try:
                nominal_value = float(target) if target is not None else None
            except ValueError:
                nominal_value = None
            size_endpoints = resolve_dimension_endpoints(nominal.feature_nominal_ids, doc, nominal_value, nominal.type_name)
            size_end_normal_sign = resolve_dimension_end_normal_sign(nominal.feature_nominal_ids, doc, nominal_value, nominal.type_name)
        cylinder_axis = None
        if nominal.type_name in ('Radius', 'Diameter'):
            cylinder_axis = resolve_cylinder_axis(nominal.feature_nominal_ids, doc)
        sub_anchor_recipe = None
        if nominal.type_name in _SUB_ANCHOR_TYPES:
            sub_anchor_recipe = resolve_sub_anchor_recipe(nominal.feature_nominal_ids, doc)
        anchor_candidates = resolve_anchor_candidates(nominal.feature_nominal_ids, doc, anchor[0])
        face_ids = _union_face_ids(nominal.feature_nominal_ids, doc)
        dimension_face_opts = dimension_face_options(face_ids, doc, size_endpoints) if size_endpoints is not None else []
        if nominal.type_name in ('Width', 'Length'):
            if len(face_ids) % 2 != 0:
                doc.warn(f"CharacteristicNominal {nominal.id} ({nominal.type_name}): odd resolved face count ({len(face_ids)}); can't derive a span-pattern count, showing none")
                feature_count = 1
            else:
                feature_count = len(face_ids) // 2
        elif spec.symbol_kind == 'dimension':
            feature_count = _total_feature_instances(nominal.feature_nominal_ids, doc)
        else:
            feature_count = len(face_ids)
        count = feature_count if feature_count > 1 else 1
        line_range = doc.source_lines.get(nominal.id)
        annotation_by_nominal_id[nominal.id] = Annotation(id=f'char-{nominal.id}', layer=nominal.type_name, label=label, anchor_point=anchor[0], anchor_direction=anchor[1], color=spec.color, measured=item.measured if item is not None else None, designator=nominal.designator, symbol_kind=spec.symbol_kind, value_text=_iso_value_text(definition, nominal), datum_refs=datum_refs, dimension_icon=spec.dimension_icon, count=count, size_endpoints=size_endpoints, size_end_normal_sign=size_end_normal_sign, size_nominal_value=nominal_value, dimension_face_options=dimension_face_opts, cylinder_axis=cylinder_axis, sub_anchor_recipe=sub_anchor_recipe, anchor_candidates=anchor_candidates, source_line_start=line_range[0] if line_range else None, source_line_end=line_range[1] if line_range else None, face_ids=face_ids)
    feature_key_to_nominal_ids: dict[tuple[str, ...], list[str]] = {}
    for nominal in doc.characteristic_nominals.values():
        if nominal.id not in annotation_by_nominal_id:
            continue
        if nominal.type_name in _NEVER_COMBINE_TYPES:
            continue
        key = tuple(sorted(annotation_by_nominal_id[nominal.id].face_ids))
        if key:
            feature_key_to_nominal_ids.setdefault(key, []).append(nominal.id)
    folded_nominal_ids: set[str] = set()
    for nominal_ids in feature_key_to_nominal_ids.values():
        if len(nominal_ids) < 2:
            continue
        primary = annotation_by_nominal_id[nominal_ids[0]]
        for nominal_id in nominal_ids[1:]:
            member = annotation_by_nominal_id[nominal_id]
            member.count = 1
            primary.combined_annotations.append(member)
            folded_nominal_ids.add(nominal_id)
    for nominal in doc.characteristic_nominals.values():
        if nominal.id in folded_nominal_ids or nominal.id not in annotation_by_nominal_id:
            continue
        frame = annotation_by_nominal_id[nominal.id]
        if not _has_symbol(frame.symbol_kind) or not frame.face_ids:
            continue
        frame_faces = set(frame.face_ids)
        members_by_value: dict[tuple[str, str], list[str]] = {}
        for other in doc.characteristic_nominals.values():
            if other.id in folded_nominal_ids or other.id not in annotation_by_nominal_id or other.id == nominal.id:
                continue
            dim = annotation_by_nominal_id[other.id]
            if dim.symbol_kind != 'dimension' or not dim.face_ids:
                continue
            if not set(dim.face_ids) <= frame_faces:
                continue
            key = (dim.value_text or '', dim.dimension_icon)
            members_by_value.setdefault(key, []).append(other.id)
        for group_nominal_ids in members_by_value.values():
            if len(group_nominal_ids) < 2:
                continue
            primary = annotation_by_nominal_id[group_nominal_ids[0]]
            primary.count = len(group_nominal_ids)
            frame.combined_annotations.append(primary)
            for group_nominal_id in group_nominal_ids:
                folded_nominal_ids.add(group_nominal_id)
            frame.count = 1
    for nominal_id, ann in annotation_by_nominal_id.items():
        if nominal_id not in folded_nominal_ids:
            annotations.append(ann)
    feature_to_nominal_ids: dict[str, list[str]] = {}
    for nominal in doc.characteristic_nominals.values():
        if nominal.id not in annotation_by_nominal_id:
            continue
        for fid in annotation_by_nominal_id[nominal.id].face_ids:
            feature_to_nominal_ids.setdefault(fid, []).append(nominal.id)
    consumed_datum_ids: set[str] = set()
    for datum in doc.datums.values():
        candidate_ids: list[str] = []
        seen_candidates: set[str] = set()
        for fid in _union_face_ids(datum.feature_nominal_ids, doc):
            for nid in feature_to_nominal_ids.get(fid, []):
                if nid not in seen_candidates:
                    seen_candidates.add(nid)
                    candidate_ids.append(nid)
        if not candidate_ids:
            continue
        target_id = next((nid for nid in candidate_ids if _has_symbol(annotation_by_nominal_id[nid].symbol_kind)), candidate_ids[0])
        annotation_by_nominal_id[target_id].attached_datum_labels.append(datum.label)
        consumed_datum_ids.add(datum.id)
    for datum in doc.datums.values():
        if datum.id in consumed_datum_ids:
            continue
        anchor = _average_anchor(datum.feature_nominal_ids, doc)
        if anchor is None:
            doc.warn(f'Datum {datum.label} ({datum.id}): no resolvable anchor; skipped')
            continue
        line_range = doc.source_lines.get(datum.id)
        annotations.append(Annotation(id=f'datum-{datum.id}', layer='Datums', label=datum.label, anchor_point=anchor[0], anchor_direction=anchor[1], color=_DATUM_COLOR, source_line_start=line_range[0] if line_range else None, source_line_end=line_range[1] if line_range else None, face_ids=_union_face_ids(datum.feature_nominal_ids, doc)))
    return annotations
