from __future__ import annotations
from dataclasses import dataclass
import numpy as np
MODEL_LAYER = 'MODEL'
MODEL_LINE_WIDTH_MM = 0.5
OTHER_LINE_WIDTH_MM = 0.25
HIDDEN_LINE_MODES = ('off', 'dashed', 'remove')
HIDDEN_LINE_DEFAULT_MODE = 'dashed'
MODEL_HIDDEN_LAYER = 'MODEL_HIDDEN'
_DXF_HIDDEN_LINETYPE = 'HIDDENLINE'
_DXF_HIDDEN_PATTERN = 'A,1.2,-0.8'
_DXF_HIDDEN_PATTERN_LEN = 2.0
_DOUBLE_WEIGHT_LAYER_PREFIXES = ('JUDGE_LINE_INTERSECTION', 'JUDGE_FEATURE_OCCLUSION', 'JUDGE_PROXIMITY')
_DXF_LINEWEIGHTS = (0, 5, 9, 13, 15, 18, 20, 25, 30, 35, 40, 50, 53, 60, 70, 80, 90, 100, 106, 120, 140, 158, 200, 211)

def line_width_mm(layer: str, widths: tuple[float, float] | None=None) -> float:
    model_mm, other_mm = widths if widths is not None else (MODEL_LINE_WIDTH_MM, OTHER_LINE_WIDTH_MM)
    if layer == MODEL_LAYER:
        return model_mm
    if layer.startswith(_DOUBLE_WEIGHT_LAYER_PREFIXES):
        return model_mm * 2.0
    return other_mm

def _snap_dxf_lineweight(mm: float) -> int:
    target = mm * 100.0
    return min(_DXF_LINEWEIGHTS, key=lambda v: abs(v - target))

@dataclass
class DxfPolyline:
    layer: str
    rgb: tuple[int, int, int]
    points: np.ndarray

@dataclass
class DxfCircle:
    layer: str
    rgb: tuple[int, int, int]
    center: tuple[float, float]
    radius: float

@dataclass
class DxfSolid:
    layer: str
    rgb: tuple[int, int, int]
    points: np.ndarray

@dataclass
class DxfLabel:
    layer: str
    rgb: tuple[int, int, int]
    position: tuple[float, float]
    text: str
    height: float

def project(view_matrix: np.ndarray, points_world: np.ndarray) -> np.ndarray:
    points_world = np.asarray(points_world, dtype=float)
    if points_world.shape[0] == 0:
        return np.zeros((0, 2))
    homogeneous = np.hstack([points_world, np.ones((points_world.shape[0], 1))])
    camera_space = homogeneous @ view_matrix.T
    return camera_space[:, :2]

def merge_connected_polylines(polylines: list[DxfPolyline], tol: float=1e-06) -> list[DxfPolyline]:
    groups: dict[tuple, list[np.ndarray]] = {}
    order: list[tuple] = []
    for pl in polylines:
        if pl.points.shape[0] < 2:
            continue
        key = (pl.layer, tuple(pl.rgb))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(np.asarray(pl.points, dtype=float))

    def k(pt):
        return (round(float(pt[0]) / tol), round(float(pt[1]) / tol))
    out: list[DxfPolyline] = []
    for key in order:
        chains = groups[key]
        alive = [True] * len(chains)
        ends: dict[tuple, list[tuple[int, int]]] = {}
        for i, c in enumerate(chains):
            if k(c[0]) == k(c[-1]):
                continue
            ends.setdefault(k(c[0]), []).append((i, 0))
            ends.setdefault(k(c[-1]), []).append((i, 1))
        for key_pt in list(ends):
            lst = [e for e in ends.get(key_pt, []) if alive[e[0]]]
            if len(lst) != 2 or lst[0][0] == lst[1][0]:
                continue
            (i, ei), (j, ej) = lst
            a, b = (chains[i], chains[j])
            if ei == 0:
                a = a[::-1]
            if ej == 1:
                b = b[::-1]
            merged = np.vstack([a, b[1:]])
            chains[i] = merged
            alive[j] = False
            for e_key in (k(merged[0]), k(merged[-1])):
                ends[e_key] = [e for e in ends.get(e_key, []) if e[0] not in (i, j)]
            if k(merged[0]) != k(merged[-1]):
                ends.setdefault(k(merged[0]), []).append((i, 0))
                ends.setdefault(k(merged[-1]), []).append((i, 1))
        for i, c in enumerate(chains):
            if alive[i]:
                out.append(DxfPolyline(key[0], key[1], c))
    return out

def write_dxf(path: str, polylines: list[DxfPolyline], circles: list[DxfCircle], labels: list[DxfLabel], solids: list[DxfSolid]=(), line_widths: tuple[float, float] | None=None) -> None:
    import ezdxf
    from ezdxf import colors as ezdxf_colors
    doc = ezdxf.new('R2010')
    doc.units = ezdxf.units.MM
    doc.header['$LWDISPLAY'] = 1
    msp = doc.modelspace()
    hidden_linetype_ok = False
    try:
        if _DXF_HIDDEN_LINETYPE not in doc.linetypes:
            doc.linetypes.add(_DXF_HIDDEN_LINETYPE, pattern=_DXF_HIDDEN_PATTERN, description='Hidden __ __ __ __ __ __ __ __ __ __ __ __', length=_DXF_HIDDEN_PATTERN_LEN)
        hidden_linetype_ok = True
    except Exception:
        hidden_linetype_ok = False
    known_layers: set[str] = set()

    def ensure_layer(name: str, rgb: tuple[int, int, int]) -> None:
        if name in known_layers:
            return
        known_layers.add(name)
        layer = doc.layers.add(name)
        layer.rgb = rgb
        layer.dxf.lineweight = _snap_dxf_lineweight(line_width_mm(name, line_widths))
        if name == MODEL_HIDDEN_LAYER and hidden_linetype_ok:
            layer.dxf.linetype = _DXF_HIDDEN_LINETYPE
    for pl in merge_connected_polylines(list(polylines)):
        ensure_layer(pl.layer, pl.rgb)
        msp.add_lwpolyline([(float(x), float(y)) for x, y in pl.points], dxfattribs={'layer': pl.layer, 'true_color': ezdxf_colors.rgb2int(pl.rgb)})
    for circle in circles:
        ensure_layer(circle.layer, circle.rgb)
        msp.add_circle(center=circle.center, radius=circle.radius, dxfattribs={'layer': circle.layer, 'true_color': ezdxf_colors.rgb2int(circle.rgb)})
    for solid in solids:
        if solid.points.shape[0] < 3:
            continue
        ensure_layer(solid.layer, solid.rgb)
        msp.add_solid([(float(x), float(y)) for x, y in solid.points], dxfattribs={'layer': solid.layer, 'true_color': ezdxf_colors.rgb2int(solid.rgb)})
    for label in labels:
        ensure_layer(label.layer, label.rgb)
        text = msp.add_text(label.text, dxfattribs={'layer': label.layer, 'height': label.height, 'true_color': ezdxf_colors.rgb2int(label.rgb)})
        text.set_placement(label.position)
    doc.saveas(path)
