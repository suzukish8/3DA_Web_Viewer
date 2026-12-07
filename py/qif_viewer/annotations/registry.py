from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional
from qif_viewer.model.gdt import CharacteristicDefinition, CharacteristicItem, CharacteristicNominal
LabelFormatter = Callable[[CharacteristicNominal, CharacteristicDefinition, Optional[CharacteristicItem]], str]

@dataclass
class CharacteristicTypeSpec:
    type_name: str
    symbol_ascii: str
    symbol_unicode: Optional[str]
    color: tuple[float, float, float]
    label_formatter: LabelFormatter
    symbol_kind: str = 'generic'
    dimension_icon: str = ''
_REGISTRY: dict[str, CharacteristicTypeSpec] = {}
_UNREGISTERED_WARNED: set[str] = set()
_FALLBACK_COLOR = (0.6, 0.6, 0.6)

def register_characteristic_type(spec: CharacteristicTypeSpec) -> None:
    _REGISTRY[spec.type_name] = spec

def _default_label(nominal: CharacteristicNominal, definition: CharacteristicDefinition, item: Optional[CharacteristicItem]) -> str:
    return f'{definition.tolerance_value:g}' if definition.tolerance_value is not None else '?'

def get_spec(type_name: str, warnings: Optional[list[str]]=None) -> CharacteristicTypeSpec:
    spec = _REGISTRY.get(type_name)
    if spec is not None:
        return spec
    if warnings is not None and type_name not in _UNREGISTERED_WARNED:
        _UNREGISTERED_WARNED.add(type_name)
        warnings.append(f"Characteristic type '{type_name}' has no presentation registered; using generic badge")
    return CharacteristicTypeSpec(type_name=type_name, symbol_ascii=f'[{type_name[:3].upper()}]', symbol_unicode=None, color=_FALLBACK_COLOR, label_formatter=_default_label)
