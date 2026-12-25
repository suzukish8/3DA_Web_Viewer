import json
import os
import numpy as np
from qif_viewer.geometry.dxf_export import DxfCircle, DxfLabel, DxfPolyline, DxfSolid, write_dxf
from qif_viewer.geometry.pdf_export import drawing_scale_value, page_size_pt, write_pdf
from qif_viewer.geometry.svg_export import write_svg

def _rgb(v):
    try:
        return (int(v[0]), int(v[1]), int(v[2]))
    except Exception:
        return (0, 0, 0)

def export_view(fmt, body_json):
    body = json.loads(body_json)
    fmt = fmt.lower()
    if fmt not in ('dxf', 'svg', 'pdf'):
        raise ValueError('未対応の形式です')
    polylines = [DxfPolyline(layer=str(p.get('layer', '0')), rgb=_rgb(p.get('rgb')), points=np.asarray(p['points'], dtype=float).reshape(-1, 2)) for p in body.get('polylines', []) if len(p.get('points', [])) >= 2]
    circles = [DxfCircle(layer=str(c.get('layer', '0')), rgb=_rgb(c.get('rgb')), center=(float(c['c'][0]), float(c['c'][1])), radius=float(c['r'])) for c in body.get('circles', [])]
    solids = []
    for s in body.get('solids', []):
        pts = np.asarray(s.get('points', []), dtype=float).reshape(-1, 2)
        if len(pts) < 3:
            continue
        layer, rgb = (str(s.get('layer', '0')), _rgb(s.get('rgb')))
        if fmt == 'dxf' and len(pts) > 3:
            for i in range(1, len(pts) - 1):
                solids.append(DxfSolid(layer=layer, rgb=rgb, points=np.array([pts[0], pts[i], pts[i + 1]])))
        else:
            solids.append(DxfSolid(layer=layer, rgb=rgb, points=pts))
    labels = [DxfLabel(layer=str(t.get('layer', '0')), rgb=_rgb(t.get('rgb')), position=(float(t['p'][0]), float(t['p'][1])), text=str(t['text']), height=float(t['h'])) for t in body.get('labels', [])]
    widths = body.get('line_widths') or [0.25, 0.125]
    line_widths = (float(widths[0]), float(widths[1]))
    path = '/tmp/export_out.' + fmt
    if fmt == 'dxf':
        write_dxf(path, polylines, circles, labels, solids, line_widths=line_widths)
    elif fmt == 'svg':
        write_svg(path, polylines, circles, labels, solids)
    else:
        write_pdf(path, polylines, circles, labels, solids, page_size=page_size_pt(body.get('page_size')), scale=drawing_scale_value(body.get('scale')), line_widths=line_widths)
    with open(path, 'rb') as f:
        data = f.read()
    os.remove(path)
    return data
