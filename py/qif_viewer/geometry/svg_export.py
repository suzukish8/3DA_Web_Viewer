from __future__ import annotations
import xml.sax.saxutils as saxutils
import numpy as np
from .dxf_export import DxfCircle, DxfLabel, DxfPolyline, DxfSolid, MODEL_HIDDEN_LAYER

def _rgb_hex(rgb: tuple[int, int, int]) -> str:
    return '#{:02x}{:02x}{:02x}'.format(*rgb)

def write_svg(path: str, polylines: list[DxfPolyline], circles: list[DxfCircle], labels: list[DxfLabel], solids: list[DxfSolid]=()) -> None:
    all_points: list[np.ndarray] = []
    for pl in polylines:
        if pl.points.shape[0]:
            all_points.append(pl.points)
    for circle in circles:
        cx, cy = circle.center
        r = max(circle.radius, 0.0)
        all_points.append(np.array([[cx - r, cy - r], [cx + r, cy + r]]))
    for solid in solids:
        if solid.points.shape[0]:
            all_points.append(solid.points)
    for label in labels:
        x, y = label.position
        approx_width = 0.65 * label.height * max(len(label.text), 1)
        all_points.append(np.array([[x, y], [x + approx_width, y + label.height]]))
    if all_points:
        combined = np.vstack(all_points)
        min_x = float(combined[:, 0].min())
        min_y = float(combined[:, 1].min())
        max_x = float(combined[:, 0].max())
        max_y = float(combined[:, 1].max())
    else:
        min_x = min_y = 0.0
        max_x = max_y = 1.0
    width = max(max_x - min_x, 1e-06)
    height = max(max_y - min_y, 1e-06)
    margin = max(width, height) * 0.05
    min_x -= margin
    max_y += margin
    width += margin * 2
    height += margin * 2
    view_min_y = -max_y
    stroke_width = max(width, height) * 0.0015
    _hidden_dash = max(width, height) * 0.006
    hidden_dasharray = f'{_hidden_dash:.4f},{_hidden_dash * 0.6:.4f}'
    doc_lines: list[str] = ['<?xml version="1.0" encoding="UTF-8"?>', f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{min_x:.6g} {view_min_y:.6g} {width:.6g} {height:.6g}" width="{width:.6g}mm" height="{height:.6g}mm">', f'<rect x="{min_x:.6g}" y="{view_min_y:.6g}" width="{width:.6g}" height="{height:.6g}" fill="#ffffff"/>']
    layers: dict[str, list[str]] = {}

    def layer_bucket(name: str) -> list[str]:
        return layers.setdefault(name, [])
    for pl in polylines:
        if pl.points.shape[0] < 2:
            continue
        points_str = ' '.join((f'{x:.4f},{-y:.4f}' for x, y in pl.points))
        dash_attr = f' stroke-dasharray="{hidden_dasharray}"' if pl.layer == MODEL_HIDDEN_LAYER else ''
        layer_bucket(pl.layer).append(f'<polyline points="{points_str}" fill="none" stroke="{_rgb_hex(pl.rgb)}" stroke-width="{stroke_width:.6g}" stroke-linejoin="round" stroke-linecap="round"{dash_attr}/>')
    for circle in circles:
        cx, cy = circle.center
        layer_bucket(circle.layer).append(f'<circle cx="{cx:.4f}" cy="{-cy:.4f}" r="{max(circle.radius, 0.0):.4f}" fill="none" stroke="{_rgb_hex(circle.rgb)}" stroke-width="{stroke_width:.6g}"/>')
    for solid in solids:
        if solid.points.shape[0] < 3:
            continue
        points_str = ' '.join((f'{x:.4f},{-y:.4f}' for x, y in solid.points))
        color = _rgb_hex(solid.rgb)
        layer_bucket(solid.layer).append(f'<polygon points="{points_str}" fill="{color}" stroke="{color}" stroke-width="{stroke_width:.6g}" stroke-linejoin="round"/>')
    for label in labels:
        x, y = label.position
        layer_bucket(label.layer).append(f'<text x="{x:.4f}" y="{-y:.4f}" font-size="{label.height:.4f}" font-family="sans-serif" fill="{_rgb_hex(label.rgb)}">{saxutils.escape(label.text)}</text>')
    for layer_name, entities in layers.items():
        doc_lines.append(f'<g id="{saxutils.escape(layer_name)}">')
        doc_lines.extend(entities)
        doc_lines.append('</g>')
    doc_lines.append('</svg>')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(doc_lines))
