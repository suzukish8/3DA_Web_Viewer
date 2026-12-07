from __future__ import annotations
from typing import Optional
import numpy as np
from qif_viewer.model.brep import CylinderSurface, Face, PlaneSurface
from qif_viewer.model.document import QifDocument
from qif_viewer.model.features import CylinderFeatureNominal, FeatureNominal, GenericFeatureNominal, PlaneFeatureNominal
from qif_viewer.parsing.xml_utils import id_list
from qif_viewer.tessellate.curves import rodrigues_rotate
from qif_viewer.tessellate.geometry_utils import loop_chain_tolerance
from qif_viewer.tessellate.loops import loop_to_polyline
from qif_viewer.tessellate.surfaces import tessellate_face
Anchor = tuple[np.ndarray, np.ndarray]

def _outer_loop_vertex_centroid(face, doc: QifDocument) -> Optional[np.ndarray]:
    loop_id = next((lid for lid in face.loop_ids if (loop := doc.loops.get(lid)) is not None and loop.form == 'OUTER'), face.loop_ids[0] if face.loop_ids else None)
    loop = doc.loops.get(loop_id) if loop_id is not None else None
    if loop is None:
        return None
    points = []
    for coedge in loop.coedges:
        edge = doc.edges.get(coedge.edge_id)
        if edge is None:
            continue
        for vid in (edge.vertex_beg_id, edge.vertex_end_id):
            vertex = doc.vertices.get(vid)
            if vertex is not None:
                points.append(vertex.point)
    return np.mean(points, axis=0) if points else None

def _planar_interior_point(face: Face, surface: PlaneSurface, doc: QifDocument) -> Optional[np.ndarray]:
    tol = loop_chain_tolerance(doc)
    loop_polylines: list[np.ndarray] = []
    loop_forms: list[str] = []
    local_warnings: list[str] = []
    for loop_id in face.loop_ids:
        loop = doc.loops.get(loop_id)
        if loop is None:
            continue
        poly = loop_to_polyline(loop, doc, local_warnings, tol=tol)
        if len(poly) >= 2:
            loop_polylines.append(poly)
            loop_forms.append(loop.form)
    if not loop_polylines:
        return None
    soup = tessellate_face(face, surface, loop_polylines, loop_forms, local_warnings)
    if soup.triangles is None or len(soup.triangles) == 0:
        return None
    p0 = soup.points[soup.triangles[:, 0]]
    p1 = soup.points[soup.triangles[:, 1]]
    p2 = soup.points[soup.triangles[:, 2]]
    areas = np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    best = int(np.argmax(areas))
    return (p0[best] + p1[best] + p2[best]) / 3.0

def _face_anchor(face_id: str, doc: QifDocument) -> Optional[Anchor]:
    face = doc.faces.get(face_id)
    if face is None:
        return None
    surface = doc.surfaces.get(face.surface_id)
    centroid = _outer_loop_vertex_centroid(face, doc)
    if isinstance(surface, PlaneSurface):
        direction = np.cross(surface.dir_u, surface.dir_v)
        point = _planar_interior_point(face, surface, doc)
        if point is None:
            point = centroid if centroid is not None else surface.origin
    elif isinstance(surface, CylinderSurface):
        if centroid is None:
            return None
        axis_dir = surface.axis_dir / np.linalg.norm(surface.axis_dir)
        axial_offset = np.dot(centroid - surface.axis_point, axis_dir)
        axis_point_here = surface.axis_point + axial_offset * axis_dir
        mid_angle = (surface.domain_angle[0] + surface.domain_angle[1]) / 2
        direction = rodrigues_rotate(surface.dir_beg, axis_dir, mid_angle)
        point = axis_point_here + surface.diameter / 2 * direction
    else:
        return None
    if face.turned:
        direction = -direction
    norm = np.linalg.norm(direction)
    if norm < 1e-09 or point is None:
        return None
    return (point, direction / norm)

def resolve_anchor(feature_nominal: FeatureNominal, doc: QifDocument, _seen: Optional[set]=None) -> Optional[Anchor]:
    face_ids = resolve_face_ids(feature_nominal, doc)
    for face_id in face_ids:
        anchor = _face_anchor(face_id, doc)
        if anchor is not None:
            return anchor
    if isinstance(feature_nominal, PlaneFeatureNominal):
        return (feature_nominal.location, feature_nominal.normal)
    if isinstance(feature_nominal, CylinderFeatureNominal):
        return (feature_nominal.axis_point, feature_nominal.axis_dir)
    if isinstance(feature_nominal, GenericFeatureNominal):
        if feature_nominal.location is not None:
            direction = feature_nominal.axis_dir if feature_nominal.axis_dir is not None else np.array([0.0, 0.0, 1.0])
            return (feature_nominal.location, direction)
        if feature_nominal.kind == 'Group':
            seen = _seen if _seen is not None else set()
            if feature_nominal.id in seen:
                return None
            seen.add(feature_nominal.id)
            sub_ids = id_list(feature_nominal.raw_element, 'FeatureNominalIds')
            points: list[np.ndarray] = []
            directions: list[np.ndarray] = []
            for sub_id in sub_ids:
                sub = doc.feature_nominals.get(sub_id)
                if sub is None:
                    continue
                anchor = resolve_anchor(sub, doc, seen)
                if anchor is not None:
                    points.append(anchor[0])
                    directions.append(anchor[1])
            if not points:
                return None
            centroid = np.mean(points, axis=0)
            direction = np.mean(directions, axis=0) if directions else np.array([0.0, 0.0, 1.0])
            norm = np.linalg.norm(direction)
            direction = direction / norm if norm > 1e-09 else np.array([0.0, 0.0, 1.0])
            return (centroid, direction)
        return None
    return None

def dimension_face_options(face_ids: list[str], doc: QifDocument, pair: tuple[np.ndarray, np.ndarray]) -> list[tuple[str, tuple[np.ndarray, np.ndarray]]]:
    face_ids = list(dict.fromkeys(face_ids or []))
    faces = []
    for face_id in face_ids:
        face = doc.faces.get(face_id)
        surface = doc.surfaces.get(face.surface_id) if face else None
        if surface is None:
            return []
        faces.append(surface)
    if not faces:
        return []
    boundary: list[np.ndarray] = []
    for face_id in face_ids:
        boundary.extend(_face_boundary_points(face_id, doc))
    if not boundary:
        return []
    p1, p2 = (np.asarray(pair[0], dtype=float), np.asarray(pair[1], dtype=float))
    span_len = float(np.linalg.norm(p2 - p1))
    through_dir: Optional[np.ndarray] = None
    if all((isinstance(s, CylinderSurface) for s in faces)):
        axis = None
        for s in faces:
            n = np.linalg.norm(s.axis_dir)
            if n < 1e-09:
                return []
            d = np.asarray(s.axis_dir, dtype=float) / n
            if axis is None:
                axis = d
            elif abs(abs(float(np.dot(axis, d))) - 1.0) > 0.001:
                return []
        through_dir = axis
    elif all((isinstance(s, PlaneSurface) for s in faces)) and span_len > 1e-09:
        span_dir = (p2 - p1) / span_len
        seed = np.array([1.0, 0.0, 0.0]) if abs(span_dir[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = seed - float(np.dot(seed, span_dir)) * span_dir
        u /= np.linalg.norm(u)
        v = np.cross(span_dir, u)
        arr = np.asarray(boundary, dtype=float)
        range_u = float(np.dot(arr, u).max() - np.dot(arr, u).min())
        range_v = float(np.dot(arr, v).max() - np.dot(arr, v).min())
        through_dir, through_range = (u, range_u) if range_u <= range_v else (v, range_v)
        if through_range >= 0.5 * span_len:
            return []
    if through_dir is None:
        return []
    proj = [float(np.dot(np.asarray(b, dtype=float) - p1, through_dir)) for b in boundary]
    lo, hi = (min(proj), max(proj))
    if abs(hi - lo) < 1e-06:
        return []
    mid = float(np.dot((p1 + p2) / 2.0 - p1, through_dir))
    axis_letter = 'XYZ'[int(np.argmax(np.abs(through_dir)))]
    options = []
    for end in (lo, hi):
        shift = (end - mid) * through_dir
        q1, q2 = (p1 + shift, p2 + shift)
        coord = float((q1 + q2)[int(np.argmax(np.abs(through_dir)))] / 2.0)
        options.append((f'{axis_letter} = {coord:.3f}', (q1, q2)))
    return options

def resolve_dimension_endpoints(feature_nominal_ids: list[str], doc: QifDocument, nominal_value: Optional[float]=None, type_name: Optional[str]=None) -> Optional[tuple[np.ndarray, np.ndarray]]:
    resolved = _resolve_dimension_pair(feature_nominal_ids, doc, nominal_value, type_name)
    return resolved[0] if resolved is not None else None

def resolve_dimension_end_normal_sign(feature_nominal_ids: list[str], doc: QifDocument, nominal_value: Optional[float]=None, type_name: Optional[str]=None) -> int:
    resolved = _resolve_dimension_pair(feature_nominal_ids, doc, nominal_value, type_name)
    return resolved[1] if resolved is not None else 0

def _resolve_dimension_pair(feature_nominal_ids: list[str], doc: QifDocument, nominal_value: Optional[float], type_name: Optional[str]=None) -> Optional[tuple[tuple[np.ndarray, np.ndarray], int]]:
    points: list[np.ndarray] = []
    directions: list[np.ndarray] = []
    for fid in feature_nominal_ids:
        fn = doc.feature_nominals.get(fid)
        if fn is None:
            continue
        for face_id in resolve_face_ids(fn, doc):
            anchor = _face_anchor(face_id, doc)
            if anchor is not None:
                points.append(anchor[0])
                directions.append(anchor[1])
    if not points:
        return None
    if type_name == 'Diameter':
        cyl = resolve_cylinder_axis(feature_nominal_ids, doc)
        if cyl is not None:
            axis_point, axis_dir, _radius = cyl
            p1, d1 = (points[0], directions[0])
            axial_offset = float(np.dot(p1 - axis_point, axis_dir))
            axis_point_here = axis_point + axial_offset * axis_dir
            p2 = 2.0 * axis_point_here - p1
            measured = float(np.dot(p2 - p1, d1))
            sign = 1 if measured > 1e-09 else -1 if measured < -1e-09 else 0
            return ((p1, p1 + d1 * measured), sign)
    if len(points) < 2:
        return None
    best: Optional[tuple[tuple[np.ndarray, np.ndarray], int]] = None
    best_score = None
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            sign = 0
            if np.dot(directions[i], directions[j]) < -0.9:
                measured = float(np.dot(points[j] - points[i], directions[i]))
                candidate = (points[i], points[i] + directions[i] * measured)
                dist = abs(measured)
                if dist > 1e-09:
                    sign = 1 if measured > 0 else -1
            else:
                candidate = (points[i], points[j])
                dist = float(np.linalg.norm(points[j] - points[i]))
            score = abs(dist - nominal_value) if nominal_value is not None else -dist
            if best_score is None or score < best_score:
                best_score = score
                best = (candidate, sign)
    return best

def resolve_cylinder_axis(feature_nominal_ids: list[str], doc: QifDocument) -> Optional[tuple[np.ndarray, np.ndarray, float]]:
    for fid in feature_nominal_ids:
        fn = doc.feature_nominals.get(fid)
        if fn is None:
            continue
        for face_id in resolve_face_ids(fn, doc):
            face = doc.faces.get(face_id)
            if face is None:
                continue
            surface = doc.surfaces.get(face.surface_id)
            if isinstance(surface, CylinderSurface):
                norm = np.linalg.norm(surface.axis_dir)
                if norm < 1e-09:
                    continue
                return (surface.axis_point, surface.axis_dir / norm, surface.diameter / 2)
    return None

def _face_boundary_points(face_id: str, doc: QifDocument) -> list[np.ndarray]:
    face = doc.faces.get(face_id)
    if face is None:
        return []
    points: list[np.ndarray] = []
    for loop_id in face.loop_ids:
        loop = doc.loops.get(loop_id)
        if loop is None:
            continue
        for coedge in loop.coedges:
            edge = doc.edges.get(coedge.edge_id)
            if edge is None:
                continue
            for vid in (edge.vertex_beg_id, edge.vertex_end_id):
                vertex = doc.vertices.get(vid)
                if vertex is not None:
                    points.append(vertex.point)
    return points

def _face_loops_2d(face_id: str, doc: QifDocument, origin: np.ndarray, u_axis: np.ndarray, v_axis: np.ndarray) -> list[np.ndarray]:
    face = doc.faces.get(face_id)
    if face is None:
        return []
    tol = loop_chain_tolerance(doc)
    warnings: list[str] = []
    loops_2d: list[np.ndarray] = []
    for loop_id in face.loop_ids:
        loop = doc.loops.get(loop_id)
        if loop is None:
            continue
        poly = loop_to_polyline(loop, doc, warnings, tol=tol)
        if len(poly) < 3:
            continue
        rel = poly - origin
        loops_2d.append(np.column_stack((rel @ u_axis, rel @ v_axis)))
    return loops_2d

def _ray_polyline_first_t(p: tuple[float, float], d: tuple[float, float], loops_2d: list[np.ndarray]) -> Optional[float]:
    px, py = p
    dx, dy = d
    best: Optional[float] = None
    for poly in loops_2d:
        n = len(poly)
        for k in range(n):
            ax, ay = poly[k]
            bx, by = poly[(k + 1) % n]
            ex, ey = (bx - ax, by - ay)
            denom = dx * ey - dy * ex
            if abs(denom) < 1e-12:
                continue
            apx, apy = (ax - px, ay - py)
            t = (apx * ey - apy * ex) / denom
            s = (apx * dy - apy * dx) / denom
            if t > 1e-07 and -1e-09 <= s <= 1.0 + 1e-09:
                if best is None or t < best:
                    best = t
    return best

def resolve_sub_anchor_recipe(feature_nominal_ids: list[str], doc: QifDocument) -> Optional[dict]:
    cyl: Optional[tuple[np.ndarray, np.ndarray, list[np.ndarray]]] = None
    planes: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
    for fid in feature_nominal_ids:
        fn = doc.feature_nominals.get(fid)
        if fn is None:
            continue
        for face_id in resolve_face_ids(fn, doc):
            face = doc.faces.get(face_id)
            if face is None:
                continue
            surface = doc.surfaces.get(face.surface_id)
            if isinstance(surface, CylinderSurface):
                pts = _face_boundary_points(face_id, doc)
                if not pts:
                    continue
                norm = np.linalg.norm(surface.axis_dir)
                if norm < 1e-09:
                    continue
                axis_dir = surface.axis_dir / norm
                if cyl is None:
                    cyl = (surface.axis_point, axis_dir, list(pts))
                elif abs(abs(float(np.dot(axis_dir, cyl[1]))) - 1.0) < 1e-06 and float(np.linalg.norm(np.cross(cyl[1], surface.axis_point - cyl[0]))) < 1e-06 * (1.0 + float(np.linalg.norm(cyl[0]))):
                    cyl[2].extend(pts)
            elif isinstance(surface, PlaneSurface):
                normal = np.cross(surface.dir_u, surface.dir_v)
                nnorm = np.linalg.norm(normal)
                du = np.linalg.norm(surface.dir_u)
                dv = np.linalg.norm(surface.dir_v)
                if nnorm < 1e-09 or du < 1e-09 or dv < 1e-09:
                    continue
                normal = normal / nnorm
                if face.turned:
                    normal = -normal
                planes.append((normal, surface.dir_u / du, surface.dir_v / dv, face_id))
    if cyl is not None:
        axis_point, axis_dir, pts = cyl
        proj = np.asarray([float(np.dot(np.asarray(p) - axis_point, axis_dir)) for p in pts])
        return {'kind': 'cylinder', 'axis_point': np.asarray(axis_point, dtype=float), 'axis_dir': np.asarray(axis_dir, dtype=float), 'proj_min': float(proj.min()), 'proj_max': float(proj.max())}
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            if float(np.dot(planes[i][0], planes[j][0])) >= -0.9:
                continue
            _n, dir_u, dir_v, _face_i = planes[i]
            u_axis = np.asarray(dir_u, dtype=float)
            v_axis = np.asarray(dir_v, dtype=float)
            faces = []
            for normal, _du, _dv, face_id in (planes[i], planes[j]):
                surface = doc.surfaces.get(doc.faces[face_id].surface_id)
                origin = np.asarray(surface.origin, dtype=float)
                loops_2d = _face_loops_2d(face_id, doc, origin, u_axis, v_axis)
                if not loops_2d:
                    continue
                faces.append({'origin': origin, 'normal': np.asarray(normal, dtype=float), 'loops_2d': loops_2d})
            if not faces:
                continue
            return {'kind': 'planes', 'axes': [u_axis, v_axis], 'faces': faces}
    return None

def sub_anchor_points(recipe: Optional[dict], anchor_point: np.ndarray) -> list[np.ndarray]:
    if recipe is None:
        return []
    anchor_point = np.asarray(anchor_point, dtype=float)
    if recipe['kind'] == 'cylinder':
        axis_point = recipe['axis_point']
        axis_dir = recipe['axis_dir']
        anchor_proj = float(np.dot(anchor_point - axis_point, axis_dir))
        k = int(np.argmax(np.abs(axis_dir)))
        out: list[np.ndarray] = []
        for end_proj in (recipe['proj_min'], recipe['proj_max']):
            point = anchor_point.copy()
            point[k] = anchor_point[k] + (end_proj - anchor_proj) * float(axis_dir[k])
            out.append(point)
        return out
    if recipe['kind'] == 'planes':
        faces = recipe['faces']
        if not faces:
            return []
        u_axis, v_axis = recipe['axes']
        axes = (np.asarray(u_axis, dtype=float), np.asarray(v_axis, dtype=float))
        face = min(faces, key=lambda f: abs(float(np.dot(anchor_point - f['origin'], f['normal']))))
        origin = np.asarray(face['origin'], dtype=float)
        loops_2d = face['loops_2d']
        rel = anchor_point - origin
        au0, av0 = (float(np.dot(rel, axes[0])), float(np.dot(rel, axes[1])))
        out: list[np.ndarray] = []
        for axis_idx, sign in ((0, -1.0), (0, 1.0), (1, -1.0), (1, 1.0)):
            d = (sign, 0.0) if axis_idx == 0 else (0.0, sign)
            t = _ray_polyline_first_t((au0, av0), d, loops_2d)
            if t is None:
                t_back = _ray_polyline_first_t((au0, av0), (-d[0], -d[1]), loops_2d)
                t = -t_back if t_back is not None else 0.0
            out.append(anchor_point + t * axes[axis_idx] * sign)
        return out
    return []

def _point_in_polygon(pt: tuple[float, float], poly: np.ndarray) -> bool:
    x, y = (float(pt[0]), float(pt[1]))
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = (float(poly[i][0]), float(poly[i][1]))
        xj, yj = (float(poly[j][0]), float(poly[j][1]))
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi or 1e-30) + xi:
            inside = not inside
        j = i
    return inside
_ANCHOR_CANDIDATE_CORNER_COS = 0.94
_ANCHOR_CANDIDATE_INSET_SCALES = (0.62, 0.35)
_ANCHOR_CANDIDATE_SPACING_FRAC = 0.065
_ANCHOR_CANDIDATE_HARD_CAP = 220

def set_anchor_candidate_params(spacing_frac: Optional[float]=None, hard_cap: Optional[int]=None) -> None:
    global _ANCHOR_CANDIDATE_SPACING_FRAC, _ANCHOR_CANDIDATE_HARD_CAP
    if spacing_frac is not None and spacing_frac > 0:
        _ANCHOR_CANDIDATE_SPACING_FRAC = float(spacing_frac)
    if hard_cap is not None and hard_cap >= 1:
        _ANCHOR_CANDIDATE_HARD_CAP = int(hard_cap)

def anchor_candidate_params() -> tuple[float, int]:
    return (_ANCHOR_CANDIDATE_SPACING_FRAC, _ANCHOR_CANDIDATE_HARD_CAP)

def resolve_anchor_candidates(feature_nominal_ids: list[str], doc: QifDocument, face_anchor: np.ndarray, spacing_frac: Optional[float]=None, min_spacing_frac: float=0.02, hard_cap: Optional[int]=None) -> list[tuple[np.ndarray, np.ndarray]]:
    if spacing_frac is None:
        spacing_frac = _ANCHOR_CANDIDATE_SPACING_FRAC
    if hard_cap is None:
        hard_cap = _ANCHOR_CANDIDATE_HARD_CAP
    face_ids: list[str] = []
    for fid in feature_nominal_ids:
        fn = doc.feature_nominals.get(fid)
        if fn is None:
            continue
        for face_id in resolve_face_ids(fn, doc):
            if face_id not in face_ids:
                face_ids.append(face_id)
    if not face_ids:
        return []
    model_diag = 0.0
    vpoints = [v.point for v in doc.vertices.values() if v.point is not None]
    if vpoints:
        varr = np.asarray(vpoints, dtype=float)
        model_diag = float(np.linalg.norm(varr.max(axis=0) - varr.min(axis=0)))
    if model_diag < 1e-09:
        all_boundary: list[np.ndarray] = []
        for face_id in face_ids:
            all_boundary.extend(_face_boundary_points(face_id, doc))
        if all_boundary:
            arr = np.asarray(all_boundary, dtype=float)
            model_diag = float(np.linalg.norm(arr.max(axis=0) - arr.min(axis=0)))
    if model_diag < 1e-09:
        model_diag = 1.0
    cand_spacing = max(spacing_frac * model_diag, 1e-09)
    min_spacing = max(min_spacing_frac * model_diag, 1e-09)
    edge_dedup = 0.4 * min_spacing
    edge_pts: list[tuple[np.ndarray, np.ndarray, bool]] = []
    interior_pts: list[tuple[np.ndarray, np.ndarray]] = []
    interior_centre: Optional[np.ndarray] = None

    def _add_edge(point: np.ndarray, normal: np.ndarray, is_corner: bool) -> None:
        nn = float(np.linalg.norm(normal))
        if nn < 1e-09:
            return
        point = np.asarray(point, dtype=float)
        for idx, (kp, _kn, kc) in enumerate(edge_pts):
            if float(np.linalg.norm(kp - point)) < edge_dedup:
                if is_corner and (not kc):
                    edge_pts.pop(idx)
                    break
                return
        edge_pts.append((point, np.asarray(normal, dtype=float) / nn, is_corner))

    def _add_interior(point: np.ndarray, normal: np.ndarray) -> None:
        nn = float(np.linalg.norm(normal))
        if nn < 1e-09:
            return
        point = np.asarray(point, dtype=float)
        for kp, _kn, _kc in edge_pts:
            if float(np.linalg.norm(kp - point)) < min_spacing:
                return
        for kp, _kn in interior_pts:
            if float(np.linalg.norm(kp - point)) < min_spacing:
                return
        interior_pts.append((point, np.asarray(normal, dtype=float) / nn))

    def _resample_loop_2d(poly: np.ndarray, spacing: float, to_3d, normal: np.ndarray) -> None:
        m = len(poly)
        for k in range(m):
            prev_v = poly[k] - poly[(k - 1) % m]
            seg = poly[(k + 1) % m] - poly[k]
            lp = float(np.linalg.norm(prev_v))
            seg_len = float(np.linalg.norm(seg))
            if lp > 1e-09 and seg_len > 1e-09:
                cos_turn = float(np.dot(prev_v / lp, seg / seg_len))
                if cos_turn < _ANCHOR_CANDIDATE_CORNER_COS:
                    _add_edge(to_3d(poly[k]), normal, True)
            if seg_len <= spacing:
                continue
            n_steps = int(seg_len // spacing)
            for s in range(n_steps + 1):
                t = s * spacing / seg_len
                if t >= 1.0:
                    break
                _add_edge(to_3d(poly[k] + t * seg), normal, False)
    for face_id in face_ids:
        face = doc.faces.get(face_id)
        if face is None:
            continue
        surface = doc.surfaces.get(face.surface_id)
        if isinstance(surface, PlaneSurface):
            du_norm = np.linalg.norm(surface.dir_u)
            dv_norm = np.linalg.norm(surface.dir_v)
            if du_norm < 1e-09 or dv_norm < 1e-09:
                continue
            du = surface.dir_u / du_norm
            dv = surface.dir_v / dv_norm
            normal = np.cross(du, dv)
            n_norm = np.linalg.norm(normal)
            if n_norm < 1e-09:
                continue
            normal = normal / n_norm
            if face.turned:
                normal = -normal
            origin = np.asarray(surface.origin, dtype=float)
            loops_2d = _face_loops_2d(face_id, doc, origin, du, dv)
            if not loops_2d:
                continue
            stacked = np.vstack(loops_2d)
            lo = stacked.min(axis=0)
            hi = stacked.max(axis=0)
            span_u = float(hi[0] - lo[0])
            span_v = float(hi[1] - lo[1])
            face_diag = float(np.hypot(span_u, span_v))
            to_3d = lambda uv: origin + uv[0] * du + uv[1] * dv
            for poly in loops_2d:
                _resample_loop_2d(poly, cand_spacing, to_3d, normal)
            interior = _planar_interior_point(face, surface, doc)
            centre_2d = None
            if interior is not None:
                interior = np.asarray(interior, dtype=float)
                interior_centre = interior
                _add_interior(interior, normal)
                rel = interior - origin
                centre_2d = np.array([float(rel @ du), float(rel @ dv)])
            if centre_2d is not None and face_diag > 3.0 * cand_spacing:
                outer = max(loops_2d, key=lambda p: float((p[:, 0].max() - p[:, 0].min()) * (p[:, 1].max() - p[:, 1].min())))
                for inset in _ANCHOR_CANDIDATE_INSET_SCALES:
                    m = len(outer)
                    for k in range(m):
                        a2 = outer[k]
                        seg2 = outer[(k + 1) % m] - a2
                        seg2_len = float(np.linalg.norm(seg2))
                        n_steps = max(1, int(seg2_len // cand_spacing))
                        for s in range(n_steps):
                            p2 = a2 + s / n_steps * seg2
                            q = centre_2d + inset * (p2 - centre_2d)
                            if sum((1 for poly in loops_2d if _point_in_polygon((q[0], q[1]), poly))) % 2 == 1:
                                _add_interior(origin + q[0] * du + q[1] * dv, normal)
            n_u = max(1, int(round(span_u / cand_spacing)))
            n_v = max(1, int(round(span_v / cand_spacing)))
            for i in range(n_u):
                for j in range(n_v):
                    u = lo[0] + (i + 0.5) / n_u * span_u
                    v = lo[1] + (j + 0.5) / n_v * span_v
                    if sum((1 for poly in loops_2d if _point_in_polygon((u, v), poly))) % 2 == 1:
                        _add_interior(origin + u * du + v * dv, normal)
        elif isinstance(surface, CylinderSurface):
            axis_norm = np.linalg.norm(surface.axis_dir)
            if axis_norm < 1e-09:
                continue
            axis_dir = surface.axis_dir / axis_norm
            pts = _face_boundary_points(face_id, doc)
            if not pts:
                continue
            proj = [float(np.dot(np.asarray(p, dtype=float) - surface.axis_point, axis_dir)) for p in pts]
            proj_min, proj_max = (min(proj), max(proj))
            a0, a1 = surface.domain_angle
            radius = surface.diameter / 2
            axial_len = abs(proj_max - proj_min)
            arc_len = abs(a1 - a0) * radius

            def _cyl(axial: float, angle: float, _s=surface, _ad=axis_dir, _r=radius, _f=face):
                radial = rodrigues_rotate(_s.dir_beg, _ad, angle)
                rn = float(np.linalg.norm(radial))
                if rn < 1e-09:
                    return None
                radial = radial / rn
                point = _s.axis_point + axial * _ad + _r * radial
                return (point, -radial if _f.turned else radial)
            n_ring = max(1, int(round(arc_len / cand_spacing)))
            n_seam = max(1, int(round(axial_len / cand_spacing)))
            for end_proj in (proj_min, proj_max):
                for t in range(n_ring + 1):
                    pn = _cyl(end_proj, a0 + t / n_ring * (a1 - a0))
                    if pn is not None:
                        _add_edge(pn[0], pn[1], False)
            if abs(abs(a1 - a0) - 2 * np.pi) > 0.001:
                for angle in (a0, a1):
                    for t in range(n_seam + 1):
                        pn = _cyl(proj_min + t / n_seam * (proj_max - proj_min), angle)
                        if pn is not None:
                            _add_edge(pn[0], pn[1], False)
            n_axial = max(1, int(round(axial_len / cand_spacing)))
            n_ang = max(1, int(round(arc_len / cand_spacing)))
            for i in range(n_axial):
                axial = proj_min + (i + 0.5) / n_axial * (proj_max - proj_min)
                for j in range(n_ang):
                    pn = _cyl(axial, a0 + (j + 0.5) / n_ang * (a1 - a0))
                    if pn is not None:
                        _add_interior(pn[0], pn[1])
    corners = [(p, n) for p, n, c in edge_pts if c]
    fills = [(p, n) for p, n, c in edge_pts if not c]
    fill_budget = max(0, min(len(fills), max(len(interior_pts), 8), hard_cap // 3))
    if len(fills) > fill_budget:
        if fill_budget == 0:
            fills = []
        else:
            step = len(fills) / fill_budget
            fills = [fills[int(k * step)] for k in range(fill_budget)]
    edge_final = corners + fills
    interior_budget = max(1, hard_cap - len(edge_final))
    if len(interior_pts) > interior_budget:
        centre = interior_centre if interior_centre is not None else np.asarray(face_anchor, dtype=float)
        interior_pts.sort(key=lambda pn: float(np.linalg.norm(pn[0] - centre)))
        step = len(interior_pts) / interior_budget
        interior_pts = [interior_pts[int(k * step)] for k in range(interior_budget)]
    return edge_final + interior_pts

def resolve_face_ids(feature_nominal: FeatureNominal, doc: QifDocument, _seen: Optional[set]=None) -> list[str]:
    if isinstance(feature_nominal, (PlaneFeatureNominal, CylinderFeatureNominal)):
        return list(feature_nominal.entity_internal_ids)
    if isinstance(feature_nominal, GenericFeatureNominal):
        if feature_nominal.entity_internal_ids:
            return list(feature_nominal.entity_internal_ids)
        if feature_nominal.kind == 'Group':
            seen = _seen if _seen is not None else set()
            if feature_nominal.id in seen:
                return []
            seen.add(feature_nominal.id)
            sub_ids = id_list(feature_nominal.raw_element, 'FeatureNominalIds')
            face_ids: list[str] = []
            for sub_id in sub_ids:
                sub = doc.feature_nominals.get(sub_id)
                if sub is None:
                    continue
                face_ids.extend(resolve_face_ids(sub, doc, seen))
            return face_ids
        return []
    return []

def count_feature_instances(feature_nominal: FeatureNominal, doc: QifDocument, _seen: Optional[set]=None) -> int:
    if isinstance(feature_nominal, GenericFeatureNominal) and feature_nominal.kind == 'Group':
        seen = _seen if _seen is not None else set()
        if feature_nominal.id in seen:
            return 0
        seen.add(feature_nominal.id)
        sub_ids = id_list(feature_nominal.raw_element, 'FeatureNominalIds')
        total = 0
        for sub_id in sub_ids:
            sub = doc.feature_nominals.get(sub_id)
            if sub is None:
                continue
            total += count_feature_instances(sub, doc, seen)
        return total
    return 1
