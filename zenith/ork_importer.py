"""Import a supported subset of OpenRocket designs as VTK geometry."""

import math
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import vtk


_SEGMENTS = 64
_COMPONENT_COLORS = {
    "bodytube": (150, 150, 155),
    "nosecone": (70, 145, 235),
    "trapezoidfinset": (155, 95, 220),
    "ellipticalfinset": (155, 95, 220),
    "freeformfinset": (155, 95, 220),
}
_DEFAULT_COLOR = (185, 185, 190)


@dataclass
class ComponentAppearance:
    name: str
    tag: str
    start: int
    count: int
    color: tuple[int, int, int]


def set_component_color(actor: vtk.vtkActor, component: ComponentAppearance,
                        color: tuple[int, int, int]) -> None:
    colors = actor.GetMapper().GetInput().GetCellData().GetScalars()
    for cell in range(component.start, component.start + component.count):
        colors.SetTuple3(cell, *color)
    colors.Modified()
    component.color = color


class _MeshBuilder:
    def __init__(self) -> None:
        self.points = vtk.vtkPoints()
        self.triangles = vtk.vtkCellArray()

    def triangle(self, first: tuple[float, float, float],
                 second: tuple[float, float, float],
                 third: tuple[float, float, float]) -> None:
        ids = [self.points.InsertNextPoint(point) for point in (first, second, third)]
        self.triangles.InsertNextCell(3)
        for point_id in ids:
            self.triangles.InsertCellPoint(point_id)

    def quad(self, first: tuple[float, float, float],
             second: tuple[float, float, float],
             third: tuple[float, float, float],
             fourth: tuple[float, float, float]) -> None:
        self.triangle(first, second, third)
        self.triangle(first, third, fourth)

    def ring(self, radius: float, z: float, x: float, y: float) -> list[tuple[float, float, float]]:
        return [
            (x + radius * math.cos(2 * math.pi * index / _SEGMENTS),
             y + radius * math.sin(2 * math.pi * index / _SEGMENTS), z)
            for index in range(_SEGMENTS)
        ]

    def annular_cylinder(self, outer_radius: float, inner_radius: float, length: float,
                         z: float, x: float, y: float) -> None:
        outer_start = self.ring(outer_radius, z, x, y)
        outer_end = self.ring(outer_radius, z + length, x, y)
        inner_start = self.ring(inner_radius, z, x, y) if inner_radius else None
        inner_end = self.ring(inner_radius, z + length, x, y) if inner_radius else None
        for index in range(_SEGMENTS):
            next_index = (index + 1) % _SEGMENTS
            self.quad(outer_start[index], outer_start[next_index],
                      outer_end[next_index], outer_end[index])
            if inner_start is not None and inner_end is not None:
                self.quad(inner_start[next_index], inner_start[index],
                          inner_end[index], inner_end[next_index])
            if inner_start is not None:
                self.quad(outer_start[next_index], outer_start[index],
                          inner_start[index], inner_start[next_index])
                self.quad(outer_end[index], outer_end[next_index],
                          inner_end[next_index], inner_end[index])
            else:
                center_start = (x, y, z)
                center_end = (x, y, z + length)
                self.triangle(center_start, outer_start[next_index], outer_start[index])
                self.triangle(center_end, outer_end[index], outer_end[next_index])

    def tapered_tube(self, fore_radius: float, aft_radius: float, thickness: float,
                     length: float, z: float, x: float, y: float) -> None:
        outer_start = self.ring(fore_radius, z, x, y)
        outer_end = self.ring(aft_radius, z + length, x, y)
        inner_start = self.ring(fore_radius - thickness, z, x, y)
        inner_end = self.ring(aft_radius - thickness, z + length, x, y)
        for index in range(_SEGMENTS):
            next_index = (index + 1) % _SEGMENTS
            self.quad(outer_start[index], outer_start[next_index],
                      outer_end[next_index], outer_end[index])
            self.quad(inner_start[next_index], inner_start[index],
                      inner_end[index], inner_end[next_index])
            self.quad(outer_start[next_index], outer_start[index],
                      inner_start[index], inner_start[next_index])
            self.quad(outer_end[index], outer_end[next_index],
                      inner_end[next_index], inner_end[index])

    def nose_cone(self, radius: float, length: float, z: float, x: float, y: float,
                  shape: str, parameter: float) -> None:
        if shape not in {"conical", "ellipsoid", "parabolic", "power", "haack", "ogive"}:
            raise ValueError(f"Unsupported nose cone shape: {shape}")
        if shape == "ogive":
            parameter = radius / length
        rings = []
        for index in range(1, _SEGMENTS + 1):
            fraction = index / _SEGMENTS
            profile = _nose_profile(shape, fraction, parameter)
            rings.append(self.ring(radius * profile, z - length + length * fraction, x, y))
        tip = (x, y, z - length)
        previous = [tip] * _SEGMENTS
        for current in rings:
            for index in range(_SEGMENTS):
                next_index = (index + 1) % _SEGMENTS
                if previous[index] == previous[next_index]:
                    self.triangle(previous[index], current[next_index], current[index])
                else:
                    self.quad(previous[index], previous[next_index],
                              current[next_index], current[index])
            previous = current

    def fin(self, outline: list[tuple[float, float]], leading_z: float, radius: float,
            angle: float, thickness: float, cant: float) -> None:
        triangles = _triangulate_polygon(outline)
        radial = (math.cos(angle), math.sin(angle))
        tangent = (-radial[1], radial[0])
        cant_angle = math.radians(cant)
        extrusion = (
            tangent[0] * math.cos(cant_angle) - radial[0] * math.sin(cant_angle),
            tangent[1] * math.cos(cant_angle) - radial[1] * math.sin(cant_angle),
        )

        def point(vertex: tuple[float, float], side: float) -> tuple[float, float, float]:
            axial, span = vertex
            radial_distance = radius + span * math.cos(cant_angle)
            circumferential_distance = span * math.sin(cant_angle)
            return (
                radial[0] * radial_distance + tangent[0] * circumferential_distance
                + side * thickness / 2 * extrusion[0],
                radial[1] * radial_distance + tangent[1] * circumferential_distance
                + side * thickness / 2 * extrusion[1],
                leading_z + axial,
            )

        front = [point(vertex, 1.0) for vertex in outline]
        back = [point(vertex, -1.0) for vertex in outline]
        for first, second, third in triangles:
            self.triangle(front[first], front[second], front[third])
            self.triangle(back[third], back[second], back[first])
        for index in range(len(outline)):
            next_index = (index + 1) % len(outline)
            self.quad(front[index], front[next_index], back[next_index], back[index])

    def polydata(self) -> vtk.vtkPolyData:
        mesh = vtk.vtkPolyData()
        mesh.SetPoints(self.points)
        mesh.SetPolys(self.triangles)
        cleaner = vtk.vtkCleanPolyData()
        cleaner.SetInputData(mesh)
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputConnection(cleaner.GetOutputPort())
        normals.AutoOrientNormalsOn()
        normals.ConsistencyOn()
        normals.Update()
        return normals.GetOutput()


def _nose_profile(shape: str, fraction: float, parameter: float) -> float:
    if shape == "conical":
        return fraction
    if shape == "ellipsoid":
        return math.sqrt(max(0.0, 2 * fraction - fraction * fraction))
    if shape == "parabolic":
        return 2 * fraction - fraction * fraction
    if shape == "power":
        return fraction ** parameter
    if shape == "haack":
        theta = math.acos(1 - 2 * fraction)
        value = theta - math.sin(2 * theta) / 2 + parameter * math.sin(theta) ** 3
        return math.sqrt(max(0.0, value / math.pi))
    if shape == "ogive":
        # Tangent-ogive profile with the specified base radius and length.
        radius_ratio = max(parameter, 1e-6)
        nose_radius = (1 + radius_ratio * radius_ratio) / (2 * radius_ratio)
        return (math.sqrt(max(0.0, nose_radius ** 2 - (1 - fraction) ** 2)) - (
            nose_radius - radius_ratio
        )) / radius_ratio
    return fraction


def _triangulate_polygon(points: list[tuple[float, float]]) -> list[tuple[int, int, int]]:
    if len(points) < 3:
        raise ValueError("A fin outline must contain at least three points.")
    area = sum(
        points[index][0] * points[(index + 1) % len(points)][1]
        - points[(index + 1) % len(points)][0] * points[index][1]
        for index in range(len(points))
    )
    if abs(area) < 1e-12:
        raise ValueError("Fin outline has zero area.")
    orientation = 1 if area > 0 else -1
    remaining = list(range(len(points)))
    triangles = []

    def cross(a: tuple[float, float], b: tuple[float, float],
              c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def inside(point: tuple[float, float], a: tuple[float, float],
               b: tuple[float, float], c: tuple[float, float]) -> bool:
        return (
            orientation * cross(a, b, point) >= -1e-12
            and orientation * cross(b, c, point) >= -1e-12
            and orientation * cross(c, a, point) >= -1e-12
        )

    while len(remaining) > 3:
        for offset, current in enumerate(remaining):
            previous = remaining[offset - 1]
            following = remaining[(offset + 1) % len(remaining)]
            a, b, c = points[previous], points[current], points[following]
            if orientation * cross(a, b, c) <= 1e-12:
                continue
            if any(
                inside(points[index], a, b, c)
                for index in remaining
                if index not in (previous, current, following)
            ):
                continue
            triangles.append((previous, current, following))
            del remaining[offset]
            break
        else:
            raise ValueError("Fin outline must be a simple, non-degenerate polygon.")
    triangles.append(tuple(remaining))
    if orientation < 0:
        triangles = [(first, third, second) for first, second, third in triangles]
    return triangles


def _fin_outline(element: ET.Element, label: str) -> tuple[list[tuple[float, float]], float]:
    tag = element.tag.lower()
    if tag == "trapezoidfinset":
        root_chord = _number(element, "rootchord", label)
        tip_chord = _number(element, "tipchord", label)
        sweep = _number(element, "sweeplength", label)
        height = _number(element, "height", label)
        if None in (root_chord, tip_chord, sweep, height):
            raise ValueError(f"{label} is missing trapezoidal fin dimensions.")
        if root_chord is None or tip_chord is None or sweep is None or height is None:
            raise ValueError(f"{label} is missing trapezoidal fin dimensions.")
        if root_chord <= 0 or tip_chord <= 0 or height <= 0:
            raise ValueError(f"{label} fin chords and height must be positive.")
        return [(0.0, 0.0), (root_chord, 0.0),
                (sweep + tip_chord, height), (sweep, height)], root_chord
    if tag == "ellipticalfinset":
        root_chord = _number(element, "rootchord", label)
        height = _number(element, "height", label)
        if root_chord is None or height is None or root_chord <= 0 or height <= 0:
            raise ValueError(f"{label} must have positive root chord and height.")
        outline = [(0.0, 0.0), (root_chord, 0.0)]
        for index in range(1, _SEGMENTS):
            theta = math.pi * index / _SEGMENTS
            outline.append((
                root_chord * (1 + math.cos(theta)) / 2,
                height * math.sin(theta),
            ))
        return outline, root_chord
    points_element = element.find("finpoints")
    points = []
    if points_element is not None:
        for point in points_element.findall("point"):
            try:
                x = float(point.attrib["x"])
                y = float(point.attrib["y"])
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{label} has an invalid freeform fin point.") from exc
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError(f"{label} has a non-finite freeform fin point.")
            points.append((x, y))
    if len(points) < 3:
        raise ValueError(f"{label} must contain at least three freeform fin points.")
    root_points = [x for x, y in points if abs(y) <= 1e-9]
    if len(root_points) < 2:
        raise ValueError(f"{label} freeform outline must include two root-edge points.")
    root_leading = min(root_points)
    root_trailing = max(root_points)
    root_chord = root_trailing - root_leading
    if root_chord <= 0:
        raise ValueError(f"{label} freeform root chord must be positive.")
    return [(x - root_leading, y) for x, y in points], root_chord


def _text(element: ET.Element, name: str, default: str = "") -> str:
    child = element.find(name)
    return child.text.strip() if child is not None and child.text else default


def _number(element: ET.Element, name: str, component: str,
            default: float | None = None) -> float | None:
    text = _text(element, name)
    if not text:
        return default
    parts = text.split()
    if parts[0].lower() == "auto":
        if len(parts) == 1:
            return default
        if len(parts) != 2:
            raise ValueError(f"Invalid {name} value on {component}: {text}")
        text = parts[1]
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"Invalid {name} value on {component}: {text}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Invalid {name} value on {component}: {text}")
    return value


def _component_label(element: ET.Element) -> str:
    return _text(element, "name", element.tag)


def _component_length(element: ET.Element) -> float:
    length = _number(element, "length", _component_label(element))
    if length is None or length <= 0:
        raise ValueError(f"{_component_label(element)} must have a positive length.")
    return length


def _component_thickness(element: ET.Element, label: str, radius: float) -> float:
    thickness = _number(element, "thickness", label)
    if thickness is None or thickness < 0 or thickness >= radius:
        raise ValueError(f"{label} must have a wall thickness from 0 up to (but not including) its radius.")
    return thickness


def _instance_positions(element: ET.Element, z: float, label: str) -> list[float]:
    count = _number(element, "instancecount", label, 1.0)
    separation = _number(element, "instanceseparation", label, 0.0)
    if count is None or not count.is_integer() or count < 1:
        raise ValueError(f"{label} must have a positive integer instance count.")
    if separation is None or separation < 0:
        raise ValueError(f"{label} must have a non-negative instance separation.")
    return [z + index * separation for index in range(int(count))]


def _axial_start(element: ET.Element, parent_start: float,
                 parent_length: float, length: float) -> float:
    offset_element = element.find("axialoffset")
    if offset_element is not None and offset_element.text:
        offset_text = offset_element.text.strip()
        method = offset_element.get("method", "top").lower()
    else:
        offset_element = element.find("position")
        offset_text = offset_element.text.strip() if offset_element is not None and offset_element.text else "0"
        method = offset_element.get("type", "top").lower() if offset_element is not None else "top"
    try:
        offset = float(offset_text)
    except ValueError as exc:
        raise ValueError(f"Invalid axial offset on {_component_label(element)}: {offset_text}") from exc
    if not math.isfinite(offset):
        raise ValueError(f"Invalid axial offset on {_component_label(element)}: {offset_text}")
    if method == "bottom":
        return parent_start + parent_length + offset - length
    if method == "middle":
        return parent_start + (parent_length - length) / 2 + offset
    if method == "absolute":
        return offset
    if method == "top":
        return parent_start + offset
    raise ValueError(f"Unsupported axial position method on {_component_label(element)}: {method}")


def _radius(element: ET.Element, names: tuple[str, ...], label: str,
            fallback: float | None = None) -> float:
    radius = None
    for name in names:
        if element.find(name) is not None:
            radius = _number(element, name, label)
            if radius is not None:
                break
    if radius is None:
        radius = fallback
    if radius is None or radius <= 0:
        raise ValueError(f"Could not determine a positive radius for {label}.")
    return radius


def _radial_center(element: ET.Element) -> tuple[float, float]:
    distance = _number(element, "radialposition", _component_label(element), 0.0)
    angle = _number(element, "radialdirection", _component_label(element), 0.0)
    if distance is None or angle is None:
        raise ValueError(f"Invalid radial placement on {_component_label(element)}.")
    angle = math.radians(angle)
    return distance * math.cos(angle), distance * math.sin(angle)


def _direct_sibling_radius(children: list[ET.Element]) -> float | None:
    for child in children:
        if child.tag.lower() == "nosecone":
            radius = _number(child, "aftradius", _component_label(child))
            if radius is not None and radius > 0:
                return radius
    for child in children:
        if child.tag.lower() == "bodytube":
            radius = _number(child, "radius", _component_label(child))
            if radius is not None and radius > 0:
                return radius
    return None


def load_ork(path: Path, reduction: float = 0.0) -> vtk.vtkActor:
    """Load supported OpenRocket components into one navigable VTK actor."""
    if not math.isfinite(reduction) or not 0 <= reduction < 1:
        raise ValueError("Mesh reduction must be at least 0 and less than 1.")
    if not path.is_file():
        raise FileNotFoundError(f"OpenRocket file not found: {path}")
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                entries = [name for name in archive.namelist() if name.lower().endswith(".ork")]
                if not entries:
                    raise ValueError(f"OpenRocket archive contains no .ork document: {path}")
                entry = "rocket.ork" if "rocket.ork" in entries else entries[0]
                root = ET.fromstring(archive.read(entry))
        else:
            root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Could not parse OpenRocket XML: {path}") from exc
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid OpenRocket archive: {path}") from exc
    rocket = root.find("rocket")
    if rocket is None:
        raise ValueError(f"OpenRocket file has no rocket definition: {path}")

    parts = []
    rendered = 0

    def add_part(builder: _MeshBuilder, element: ET.Element, tag: str) -> None:
        mesh = builder.polydata()
        if mesh.GetNumberOfPoints() == 0 or mesh.GetNumberOfCells() == 0:
            raise ValueError(f"{_component_label(element)} produced no readable geometry.")
        if reduction:
            decimator = vtk.vtkQuadricDecimation()
            decimator.SetInputData(mesh)
            decimator.SetTargetReduction(reduction)
            decimator.Update()
            mesh = decimator.GetOutput()
            if mesh is None or mesh.GetNumberOfCells() == 0:
                raise ValueError(f"Mesh reduction produced no triangles for {_component_label(element)}.")
        parts.append((mesh, element.findtext("name") or tag, tag))

    def stage_layout(stage: ET.Element, stage_start: float) -> tuple[dict[ET.Element, float], float]:
        children_element = stage.find("subcomponents")
        children = list(children_element) if children_element is not None else []
        axial_components = {"bodytube", "nosecone", "transition"}
        nominal_length = sum(
            _component_length(child)
            for child in children
            if child.tag.lower() in axial_components and child.tag.lower() != "nosecone"
        )
        cursor = stage_start
        positions = {}
        for child in children:
            tag = child.tag.lower()
            if tag not in axial_components:
                continue
            length = _component_length(child)
            position = child.find("axialoffset")
            if position is None:
                position = child.find("position")
            if position is not None and position.text:
                z = _axial_start(child, stage_start, nominal_length, length)
            else:
                z = cursor
            positions[child] = z
            if tag != "nosecone":
                cursor = max(cursor, z + length)
        return positions, cursor

    def visit(parent: ET.Element, parent_start: float, parent_length: float,
              parent_outer: float | None = None, parent_inner: float | None = None,
              stage_positions: dict[ET.Element, float] | None = None) -> None:
        nonlocal rendered
        children_element = parent.find("subcomponents")
        if children_element is None:
            return
        children = list(children_element)
        if parent.tag.lower() == "rocket":
            stage_start = parent_start
            for child in children:
                if child.tag.lower() == "stage":
                    positions, stage_end = stage_layout(child, stage_start)
                    visit(child, stage_start, stage_end - stage_start,
                          parent_outer, parent_inner, positions)
                    stage_start = stage_end
                else:
                    visit(child, parent_start, parent_length, parent_outer, parent_inner)
            return
        sibling_radius = _direct_sibling_radius(children)
        motor_radii = [
            radius for child in children if child.tag.lower() == "innertube"
            for radius in [_number(child, "outerradius", _component_label(child))]
            if radius is not None and radius > 0
        ]
        for element in children:
            tag = element.tag.lower()
            builder = _MeshBuilder()
            label = _component_label(element)
            finset = tag in {"trapezoidfinset", "ellipticalfinset", "freeformfinset"}
            supported = tag in {
                "bodytube", "nosecone", "transition", "innertube", "centeringring", "bulkhead",
                "trapezoidfinset", "ellipticalfinset", "freeformfinset",
            }
            if finset:
                outline, root_chord = _fin_outline(element, label)
                if parent_outer is None or parent_outer <= 0:
                    raise ValueError(f"Could not determine the body radius for {label}.")
                thickness = _number(element, "thickness", label)
                count = _number(element, "fincount", label, 3.0)
                if thickness is None or thickness <= 0:
                    raise ValueError(f"{label} must have positive fin thickness.")
                if count is None or not count.is_integer() or count < 1:
                    raise ValueError(f"{label} must have a positive integer fin count.")
                rotation = _number(element, "rotation", label, 0.0)
                cant = _number(element, "cant", label, 0.0)
                radius_offset = _number(element, "radiusoffset", label, 0.0)
                if rotation is None or cant is None or radius_offset is None:
                    raise ValueError(f"Invalid fin placement on {label}.")
                position_element = element.find("radiusoffset")
                radius_method = position_element.get("method", "surface").lower() if position_element is not None else "surface"
                if radius_method == "absolute":
                    fin_radius = radius_offset
                elif radius_method in {"surface", "free"}:
                    fin_radius = parent_outer + radius_offset
                else:
                    raise ValueError(f"Unsupported radial position method on {label}: {radius_method}")
                if fin_radius <= 0:
                    raise ValueError(f"{label} must have a positive root radius.")
                z = _axial_start(element, parent_start, parent_length, root_chord)
                first_angle = math.radians(rotation)
                for index in range(int(count)):
                    angle = first_angle + 2 * math.pi * index / int(count)
                    builder.fin(outline, z, fin_radius, angle, thickness, cant)
                add_part(builder, element, tag)
                rendered += 1
                continue
            length = _component_length(element) if supported else 0.0
            if stage_positions is not None and element in stage_positions:
                z = stage_positions[element]
            else:
                z = _axial_start(element, parent_start, parent_length, length) if supported else parent_start
            x, y = _radial_center(element) if supported else (0.0, 0.0)
            outer = None
            inner = None

            if tag == "bodytube":
                outer = _radius(element, ("radius", "outerradius"), label,
                                sibling_radius or parent_outer or parent_inner)
                thickness = _component_thickness(element, label, outer)
                inner = outer - thickness
                builder.annular_cylinder(outer, inner, length, z, x, y)
            elif tag == "innertube":
                outer = _radius(element, ("outerradius", "radius"), label, parent_inner)
                thickness = _component_thickness(element, label, outer)
                inner = outer - thickness
                builder.annular_cylinder(outer, inner, length, z, x, y)
            elif tag == "centeringring":
                outer = _radius(element, ("outerradius",), label, parent_inner)
                inner_fallback = max(
                    (radius for radius in motor_radii if radius < outer),
                    default=None,
                )
                inner = _radius(element, ("innerradius",), label, inner_fallback)
                if inner >= outer:
                    raise ValueError(f"Inner radius must be smaller than outer radius on {label}.")
                for instance_z in _instance_positions(element, z, label):
                    builder.annular_cylinder(outer, inner, length, instance_z, x, y)
            elif tag == "bulkhead":
                outer = _radius(element, ("outerradius",), label, parent_inner)
                for instance_z in _instance_positions(element, z, label):
                    builder.annular_cylinder(outer, 0.0, length, instance_z, x, y)
            elif tag == "nosecone":
                outer = _radius(element, ("aftradius", "radius"), label,
                                sibling_radius or parent_outer or parent_inner)
                shape = _text(element, "shape", "conical").lower()
                parameter = _number(element, "shapeparameter", label, 0.5)
                if parameter is None:
                    raise ValueError(f"Nose cone shape parameter is missing on {label}.")
                if shape == "power" and parameter <= 0:
                    raise ValueError(f"Nose cone shape parameter must be positive on {label}.")
                builder.nose_cone(outer, length, z, x, y, shape, parameter)
            elif tag == "transition":
                fore = _radius(element, ("foreradius",), label, parent_inner)
                outer = _radius(element, ("aftradius",), label, parent_outer)
                thickness = _number(element, "thickness", label)
                if thickness is None or thickness < 0 or thickness >= min(fore, outer):
                    raise ValueError(
                        f"{label} must have a wall thickness from 0 up to (but not including) its end radii."
                    )
                builder.tapered_tube(fore, outer, thickness, length, z, x, y)

            if supported:
                add_part(builder, element, tag)
                rendered += 1
                child_outer = outer if outer is not None else parent_outer
                child_inner = inner if inner is not None else parent_inner
                visit(element, z, length, child_outer, child_inner)
            else:
                visit(element, parent_start, parent_length, parent_outer, parent_inner)

    visit(rocket, 0.0, 0.0)
    if rendered == 0:
        raise ValueError("OpenRocket file contains none of the supported components.")

    append = vtk.vtkAppendPolyData()
    components = []
    start = 0
    for part, name, tag in parts:
        count = part.GetNumberOfCells()
        color = _COMPONENT_COLORS.get(tag, _DEFAULT_COLOR)
        colors = vtk.vtkUnsignedCharArray()
        colors.SetName("Component colors")
        colors.SetNumberOfComponents(3)
        colors.SetNumberOfTuples(count)
        for cell in range(count):
            colors.SetTuple3(cell, *color)
        part.GetCellData().SetScalars(colors)
        components.append(ComponentAppearance(name, tag, start, count, color))
        start += count
        append.AddInputData(part)
    append.Update()
    mesh = append.GetOutput()
    if mesh.GetNumberOfPoints() == 0 or mesh.GetNumberOfCells() == 0:
        raise ValueError("OpenRocket components produced no readable geometry.")
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(mesh)
    mapper.SetScalarModeToUseCellData()
    mapper.SetColorModeToDirectScalars()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.zenith_components = components
    actor.GetProperty().SetColor(0.35, 0.72, 0.95)
    actor.GetProperty().SetInterpolationToPhong()
    actor.SetOrigin(mesh.GetCenter())
    return actor
