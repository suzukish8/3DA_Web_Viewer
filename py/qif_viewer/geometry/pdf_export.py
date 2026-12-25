from __future__ import annotations
import numpy as np
from .dxf_export import DxfCircle, DxfLabel, DxfPolyline, DxfSolid, MODEL_HIDDEN_LAYER, line_width_mm
_MM_TO_PT = 72.0 / 25.4
_BEZIER_K = 0.5522847498307936
_A_SERIES_MM = {'A0': (841.0, 1189.0), 'A1': (594.0, 841.0), 'A2': (420.0, 594.0), 'A3': (297.0, 420.0), 'A4': (210.0, 297.0)}
PAGE_SIZE_NAMES = [f'{series} {orient}' for series in ('A4', 'A3', 'A2', 'A1', 'A0') for orient in ('Portrait', 'Landscape')] + ['Fit to drawing']
DEFAULT_PAGE_SIZE_NAME = 'A4 Portrait'
DRAWING_SCALE_NAMES = ['x0.2', 'x0.5', 'x1', 'x2', 'x5', 'x10']
DEFAULT_DRAWING_SCALE_NAME = 'x1'

def drawing_scale_value(name: str | float | None) -> float:
    if name is None:
        return 1.0
    try:
        value = float(str(name).strip().lstrip('xX*×').strip())
    except ValueError:
        return 1.0
    return value if value > 0 else 1.0

def page_size_pt(name: str | None) -> tuple[float, float] | None:
    if not name or name.strip().lower().startswith('fit'):
        return None
    parts = name.split()
    series = parts[0].upper()
    if series not in _A_SERIES_MM:
        series = 'A4'
    short_mm, long_mm = _A_SERIES_MM[series]
    landscape = len(parts) > 1 and parts[1].lower().startswith('land')
    w_mm, h_mm = (long_mm, short_mm) if landscape else (short_mm, long_mm)
    return (w_mm * _MM_TO_PT, h_mm * _MM_TO_PT)
Page = tuple['list[DxfPolyline]', 'list[DxfCircle]', 'list[DxfLabel]', 'list[DxfSolid]']

def _num(v: float) -> str:
    if abs(v) < 5e-05:
        return '0'
    return f'{v:.4f}'.rstrip('0').rstrip('.')

def _rgb01(rgb: tuple[int, int, int], op: str) -> str:
    r, g, b = (max(0, min(255, int(c))) / 255.0 for c in rgb)
    return f'{_num(r)} {_num(g)} {_num(b)} {op}'

def _pdf_string(text: str) -> str:
    latin = text.encode('cp1252', errors='replace').decode('cp1252')
    return latin.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')

def _page_layout(polylines: list[DxfPolyline], circles: list[DxfCircle], labels: list[DxfLabel], solids: list[DxfSolid]) -> dict:
    all_points: list[np.ndarray] = []
    for pl in polylines:
        if pl.points.shape[0]:
            all_points.append(np.asarray(pl.points, dtype=float))
    for circle in circles:
        cx, cy = circle.center
        r = max(circle.radius, 0.0)
        all_points.append(np.array([[cx - r, cy - r], [cx + r, cy + r]]))
    for solid in solids:
        if solid.points.shape[0]:
            all_points.append(np.asarray(solid.points, dtype=float))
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
    return {'origin_x': min_x - margin, 'origin_y': min_y - margin, 'page_w_mm': width + margin * 2, 'page_h_mm': height + margin * 2}

def _bucket_by_layer(polylines: list[DxfPolyline], circles: list[DxfCircle], labels: list[DxfLabel], solids: list[DxfSolid]) -> tuple[list[str], dict[str, dict[str, list]]]:
    layer_order: list[str] = []
    buckets: dict[str, dict[str, list]] = {}

    def bucket(name: str) -> dict[str, list]:
        b = buckets.get(name)
        if b is None:
            b = {'pl': [], 'ci': [], 'so': [], 'la': []}
            buckets[name] = b
            layer_order.append(name)
        return b
    for pl in polylines:
        if pl.points.shape[0] >= 2:
            bucket(pl.layer)['pl'].append(pl)
    for circle in circles:
        bucket(circle.layer)['ci'].append(circle)
    for solid in solids:
        if solid.points.shape[0] >= 3:
            bucket(solid.layer)['so'].append(solid)
    for label in labels:
        bucket(label.layer)['la'].append(label)
    return (layer_order, buckets)

def _placement(layout: dict, page_size: tuple[float, float] | None, scale: float=1.0) -> dict:
    ox = layout['origin_x']
    oy = layout['origin_y']
    draw_w_mm = layout['page_w_mm']
    draw_h_mm = layout['page_h_mm']
    k = _MM_TO_PT * scale
    if page_size is None:
        media_w = draw_w_mm * k
        media_h = draw_h_mm * k
        tx = -ox * k
        ty = -oy * k
    else:
        media_w, media_h = page_size
        tx = (media_w - draw_w_mm * k) / 2.0 - ox * k
        ty = (media_h - draw_h_mm * k) / 2.0 - oy * k
    return {'media_w': media_w, 'media_h': media_h, 'k': k, 'tx': tx, 'ty': ty}

def _page_content_stream(layout: dict, layer_order: list[str], buckets: dict[str, dict[str, list]], layer_index: dict[str, int], placement: dict, line_widths: tuple[float, float] | None=None) -> bytes:
    k = placement['k']
    body: list[str] = ['q', '1 1 1 rg', f"0 0 {_num(placement['media_w'])} {_num(placement['media_h'])} re f", f"{k:.8f} 0 0 {k:.8f} {_num(placement['tx'])} {_num(placement['ty'])} cm", '1 J 1 j']
    for name in layer_order:
        b = buckets[name]
        body.append(f'/OC /OC{layer_index[name]} BDC')
        if name == MODEL_HIDDEN_LAYER:
            _hdash = max(layout['page_w_mm'], layout['page_h_mm']) * 0.006
            body.append(f'[{_num(_hdash)} {_num(_hdash * 0.6)}] 0 d')
        else:
            body.append('[] 0 d')
        body.append(f'{_num(line_width_mm(name, line_widths) * _MM_TO_PT / k)} w')
        for pl in b['pl']:
            pts = pl.points
            body.append(_rgb01(pl.rgb, 'RG'))
            body.append(f'{_num(float(pts[0][0]))} {_num(float(pts[0][1]))} m')
            for x, y in pts[1:]:
                body.append(f'{_num(float(x))} {_num(float(y))} l')
            body.append('S')
        for circle in b['ci']:
            cx = float(circle.center[0])
            cy = float(circle.center[1])
            r = max(float(circle.radius), 0.0)
            ck = _BEZIER_K * r
            body.append(_rgb01(circle.rgb, 'RG'))
            body.append(f'{_num(cx + r)} {_num(cy)} m')
            body.append(f'{_num(cx + r)} {_num(cy + ck)} {_num(cx + ck)} {_num(cy + r)} {_num(cx)} {_num(cy + r)} c')
            body.append(f'{_num(cx - ck)} {_num(cy + r)} {_num(cx - r)} {_num(cy + ck)} {_num(cx - r)} {_num(cy)} c')
            body.append(f'{_num(cx - r)} {_num(cy - ck)} {_num(cx - ck)} {_num(cy - r)} {_num(cx)} {_num(cy - r)} c')
            body.append(f'{_num(cx + ck)} {_num(cy - r)} {_num(cx + r)} {_num(cy - ck)} {_num(cx + r)} {_num(cy)} c')
            body.append('S')
        for solid in b['so']:
            pts = solid.points
            body.append(_rgb01(solid.rgb, 'RG'))
            body.append(_rgb01(solid.rgb, 'rg'))
            body.append(f'{_num(float(pts[0][0]))} {_num(float(pts[0][1]))} m')
            for x, y in pts[1:]:
                body.append(f'{_num(float(x))} {_num(float(y))} l')
            body.append('b')
        for label in b['la']:
            x = float(label.position[0])
            y = float(label.position[1])
            body.append('BT')
            body.append(f'/F1 {_num(max(label.height, 0.001))} Tf')
            body.append(_rgb01(label.rgb, 'rg'))
            body.append(f'1 0 0 1 {_num(x)} {_num(y)} Tm')
            body.append(f'({_pdf_string(label.text)}) Tj')
            body.append('ET')
        body.append('EMC')
    body.append('Q')
    return ('\n'.join(body) + '\n').encode('latin-1', errors='replace')

def write_pdf(path: str, polylines: list[DxfPolyline], circles: list[DxfCircle], labels: list[DxfLabel], solids: list[DxfSolid]=(), page_size: tuple[float, float] | None=None, scale: float=1.0, line_widths: tuple[float, float] | None=None) -> None:
    write_pdf_document(path, [(polylines, circles, labels, solids)], page_size=page_size, scale=scale, line_widths=line_widths)

def write_pdf_document(path: str, pages: list[Page], page_size: tuple[float, float] | None=None, scale: float=1.0, line_widths: tuple[float, float] | None=None) -> None:
    if not pages:
        pages = [([], [], [], [])]
    global_order: list[str] = []
    seen: set[str] = set()
    prepared: list[tuple[dict, list[str], dict[str, dict[str, list]]]] = []
    for polylines, circles, labels, solids in pages:
        layout = _page_layout(polylines, circles, labels, solids)
        layer_order, buckets = _bucket_by_layer(polylines, circles, labels, solids)
        for name in layer_order:
            if name not in seen:
                seen.add(name)
                global_order.append(name)
        prepared.append((layout, layer_order, buckets))
    layer_index = {name: i for i, name in enumerate(global_order)}
    n_layers = len(global_order)
    n_pages = len(prepared)
    font_obj = 3
    ocg_first = 4
    first_page_obj = ocg_first + n_layers

    def page_obj_num(p: int) -> int:
        return first_page_obj + 2 * p
    ocg_array = '[' + ' '.join((f'{ocg_first + i} 0 R' for i in range(n_layers))) + ']'
    if n_layers:
        oc_properties = f' /OCProperties << /OCGs {ocg_array} /D << /Order {ocg_array} /ON {ocg_array} /BaseState /ON >> >>'
        properties_res = ' /Properties << ' + ' '.join((f'/OC{i} {ocg_first + i} 0 R' for i in range(n_layers))) + ' >>'
    else:
        oc_properties = ''
        properties_res = ''
    kids = ' '.join((f'{page_obj_num(p)} 0 R' for p in range(n_pages)))
    bodies: dict[int, bytes] = {1: f'<< /Type /Catalog /Pages 2 0 R{oc_properties} >>'.encode('latin-1'), 2: f'<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>'.encode('latin-1'), font_obj: b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>'}
    for i, name in enumerate(global_order):
        bodies[ocg_first + i] = f'<< /Type /OCG /Name ({_pdf_string(name)}) >>'.encode('latin-1')
    for p, (layout, layer_order, buckets) in enumerate(prepared):
        placement = _placement(layout, page_size, scale)
        content = _page_content_stream(layout, layer_order, buckets, layer_index, placement, line_widths)
        pnum = page_obj_num(p)
        bodies[pnum] = f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {_num(placement['media_w'])} {_num(placement['media_h'])}] /Contents {pnum + 1} 0 R /Resources << /Font << /F1 {font_obj} 0 R >>{properties_res} >> >>".encode('latin-1')
        bodies[pnum + 1] = f'<< /Length {len(content)} >>\nstream\n'.encode('latin-1') + content + b'endstream'
    total = 3 + n_layers + 2 * n_pages
    out = bytearray(b'%PDF-1.5\n%\xe2\xe3\xcf\xd3\n')
    xref_offsets: list[int] = [0] * (total + 1)
    for num in range(1, total + 1):
        xref_offsets[num] = len(out)
        out += f'{num} 0 obj\n'.encode('latin-1')
        out += bodies[num]
        out += b'\nendobj\n'
    xref_pos = len(out)
    out += f'xref\n0 {total + 1}\n'.encode('latin-1')
    out += b'0000000000 65535 f \n'
    for num in range(1, total + 1):
        out += f'{xref_offsets[num]:010d} 00000 n \n'.encode('latin-1')
    out += b'trailer\n'
    out += f'<< /Size {total + 1} /Root 1 0 R >>\n'.encode('latin-1')
    out += f'startxref\n{xref_pos}\n'.encode('latin-1')
    out += b'%%EOF\n'
    with open(path, 'wb') as f:
        f.write(out)
