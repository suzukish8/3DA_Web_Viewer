from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class Datum:
    id: str
    label: str
    feature_nominal_ids: list[str]

@dataclass
class DatumReferenceFrame:
    id: str
    entries: list[tuple[str, str]]
    attributes: dict[str, str] = field(default_factory=dict)

@dataclass
class CharacteristicDefinition:
    id: str
    type_name: str
    tolerance_value: Optional[float]
    datum_reference_frame_id: Optional[str]
    material_condition: Optional[str]
    zone_shape: Optional[str]
    common_zone: bool = False
    raw_extra: dict[str, str] = field(default_factory=dict)

@dataclass
class CharacteristicNominal:
    id: str
    type_name: str
    definition_id: str
    feature_nominal_ids: list[str]
    designator: str
    raw_extra: dict[str, str] = field(default_factory=dict)

@dataclass
class CharacteristicItem:
    id: str
    type_name: str
    nominal_id: str
    feature_item_ids: list[str]
    measured: Optional[float]
