from __future__ import annotations

from typing import Dict, List, Tuple, Set
import math


# ============================================================
# Label groups
# ============================================================

SOURCE_LABELS = {
    "battery",
    "cell",
    "voltage_source",
    "current_source",
    "source",
    "vin",
    "vout",
}

LOAD_LABELS = {
    "resistor",
    "capacitor",
    "inductor",
    "diode",
    "led",
    "switch",
    "potentiometer",
    "transformer",
    "opamp",
    "transistor",
    "ic",
}

WIRE_LABELS = {
    "wire",
}

JUNCTION_LABELS = {
    "junction",
    "node",
}

GROUND_LABELS = {
    "ground",
    "gnd",
}


# ============================================================
# Basic geometry helpers
# ============================================================

def _norm(s: str) -> str:
    return str(s or "").strip().lower()


def _bbox_center(bbox: List[int]) -> Tuple[int, int]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def _bbox_size(bbox: List[int]) -> Tuple[int, int]:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1), max(0, y2 - y1)


def _bbox_intersects(a: List[int], b: List[int], pad: int = 0) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ax1 -= pad
    ay1 -= pad
    ax2 += pad
    ay2 += pad

    bx1 -= pad
    by1 -= pad
    bx2 += pad
    by2 += pad

    return not (ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1)


def _point_to_bbox_distance(px: int, py: int, bbox: List[int]) -> float:
    x1, y1, x2, y2 = bbox

    dx = max(x1 - px, 0, px - x2)
    dy = max(y1 - py, 0, py - y2)
    return math.hypot(dx, dy)


def _bbox_to_bbox_distance(a: List[int], b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    dx = max(ax1 - bx2, bx1 - ax2, 0)
    dy = max(ay1 - by2, by1 - ay2, 0)
    return math.hypot(dx, dy)


# ============================================================
# Component helpers
# ============================================================

def _is_wire(det: Dict) -> bool:
    return _norm(det.get("label")) in WIRE_LABELS


def _is_junction(det: Dict) -> bool:
    return _norm(det.get("label")) in JUNCTION_LABELS


def _is_ground(det: Dict) -> bool:
    return _norm(det.get("label")) in GROUND_LABELS


def _is_source(det: Dict) -> bool:
    return _norm(det.get("label")) in SOURCE_LABELS


def _is_load(det: Dict) -> bool:
    return _norm(det.get("label")) in LOAD_LABELS


def _is_component(det: Dict) -> bool:
    return _is_source(det) or _is_load(det) or _is_ground(det)


def _component_name(det: Dict, index: int) -> str:
    short_label = str(det.get("short_label", "")).strip()
    label = str(det.get("label", "")).strip()

    if short_label and short_label not in {"Wire", "Junction", "Label"}:
        return f"{short_label}{index + 1}"

    return label or f"Component{index + 1}"


def _orientation(det: Dict) -> str:
    w, h = _bbox_size(det["bbox"])
    if w >= h:
        return "horizontal"
    return "vertical"


def _estimate_terminals(det: Dict) -> List[Tuple[int, int]]:
    """
    Estimate 2 terminal points from the bbox.
    Good enough for basic heuristics.
    """
    x1, y1, x2, y2 = det["bbox"]
    cx, cy = _bbox_center(det["bbox"])
    w, h = _bbox_size(det["bbox"])

    if _orientation(det) == "horizontal":
        inset = max(3, min(12, w // 6))
        return [
            (x1 + inset, cy),
            (x2 - inset, cy),
        ]
    else:
        inset = max(3, min(12, h // 6))
        return [
            (cx, y1 + inset),
            (cx, y2 - inset),
        ]


def _ocr_texts(det: Dict) -> List[str]:
    out = []
    for x in det.get("labels", []) or []:
        txt = str(x.get("text", "")).strip()
        if txt:
            out.append(txt)
    return out


# ============================================================
# Connectivity heuristics
# ============================================================

def _near_any_wire_or_junction(
    point: Tuple[int, int],
    wires: List[Dict],
    junctions: List[Dict],
    max_dist: int = 18,
) -> bool:
    px, py = point

    for w in wires:
        if _point_to_bbox_distance(px, py, w["bbox"]) <= max_dist:
            return True

    for j in junctions:
        if _point_to_bbox_distance(px, py, j["bbox"]) <= max_dist:
            return True

    return False


def _count_connected_terminals(
    det: Dict,
    wires: List[Dict],
    junctions: List[Dict],
    max_dist: int = 18,
) -> int:
    terminals = _estimate_terminals(det)
    connected = 0

    for pt in terminals:
        if _near_any_wire_or_junction(pt, wires, junctions, max_dist=max_dist):
            connected += 1

    return connected


def _nearest_neighbors(det: Dict, others: List[Dict], max_dist: float = 90.0) -> List[Dict]:
    out = []
    for other in others:
        if other is det:
            continue
        dist = _bbox_to_bbox_distance(det["bbox"], other["bbox"])
        if dist <= max_dist:
            out.append(other)
    return out


def _build_component_adjacency(
    components: List[Dict],
    wires: List[Dict],
    junctions: List[Dict],
) -> Dict[int, Set[int]]:
    """
    Very simple adjacency:
    two components are considered connected if they both sit near the same wire/junction
    region or their bboxes are very close through wire space.
    """
    adjacency: Dict[int, Set[int]] = {i: set() for i in range(len(components))}

    comp_touch_items: Dict[int, List[List[int]]] = {}

    for i, comp in enumerate(components):
        touched: List[List[int]] = []

        for w in wires:
            if _bbox_intersects(comp["bbox"], w["bbox"], pad=16) or \
               _count_connected_terminals(comp, [w], [], max_dist=18) > 0:
                touched.append(w["bbox"])

        for j in junctions:
            if _bbox_intersects(comp["bbox"], j["bbox"], pad=18) or \
               _count_connected_terminals(comp, [], [j], max_dist=18) > 0:
                touched.append(j["bbox"])

        comp_touch_items[i] = touched

    for i in range(len(components)):
        for k in range(i + 1, len(components)):
            linked = False

            # Shared touched wire/junction region
            for a in comp_touch_items[i]:
                for b in comp_touch_items[k]:
                    if _bbox_intersects(a, b, pad=12) or _bbox_to_bbox_distance(a, b) <= 18:
                        linked = True
                        break
                if linked:
                    break

            # Fallback: if both components are close and there are wires around them
            if not linked:
                if _bbox_to_bbox_distance(components[i]["bbox"], components[k]["bbox"]) <= 45:
                    linked = True

            if linked:
                adjacency[i].add(k)
                adjacency[k].add(i)

    return adjacency


def _connected_components(adjacency: Dict[int, Set[int]]) -> List[Set[int]]:
    seen = set()
    groups: List[Set[int]] = []

    for node in adjacency:
        if node in seen:
            continue

        stack = [node]
        group = set()

        while stack:
            cur = stack.pop()
            if cur in seen:
                continue

            seen.add(cur)
            group.add(cur)

            for nxt in adjacency.get(cur, set()):
                if nxt not in seen:
                    stack.append(nxt)

        groups.append(group)

    return groups


# ============================================================
# Circuit type guess
# ============================================================

def _guess_circuit_type(
    components: List[Dict],
    wires: List[Dict],
    junctions: List[Dict],
    adjacency: Dict[int, Set[int]],
) -> str:
    if not components:
        return "Unknown circuit"

    source_count = sum(1 for d in components if _is_source(d))
    load_count = sum(1 for d in components if _is_load(d))
    ground_count = sum(1 for d in components if _is_ground(d))
    junction_count = len(junctions)
    wire_count = len(wires)

    if source_count == 0 and load_count > 0:
        return "Incomplete circuit"

    if source_count >= 1 and load_count >= 1 and wire_count == 0:
        return "Unconnected circuit"

    if source_count >= 1 and load_count >= 1 and junction_count == 0:
        return "Possible series circuit"

    if source_count >= 1 and load_count >= 2 and junction_count >= 1:
        return "Possible parallel or series-parallel circuit"

    if source_count >= 1 and ground_count >= 1 and load_count >= 1:
        return "Ground-referenced circuit"

    return "Unknown circuit"


# ============================================================
# Main analyzer
# ============================================================

def analyze_circuit(detections: List[Dict]) -> Dict:
    """
    Returns:
    {
        "circuit_type": str,
        "status": "ok" | "error" | "unknown",
        "errors": [
            {
                "type": str,
                "component": str,
                "message": str,
                "fix": str
            }
        ]
    }
    """
    if not detections:
        return {
            "circuit_type": "Unknown circuit",
            "status": "unknown",
            "errors": [],
        }

    wires = [d for d in detections if _is_wire(d)]
    junctions = [d for d in detections if _is_junction(d)]
    components = [d for d in detections if _is_component(d)]

    circuit_type = _guess_circuit_type(components, wires, junctions, {})
    errors: List[Dict] = []

    source_components = [d for d in components if _is_source(d)]
    load_components = [d for d in components if _is_load(d)]
    ground_components = [d for d in components if _is_ground(d)]

    # --------------------------------------------------------
    # Basic presence checks
    # --------------------------------------------------------
    if not components:
        return {
            "circuit_type": "Unknown circuit",
            "status": "unknown",
            "errors": [],
        }

    if not source_components:
        errors.append({
            "type": "Missing source",
            "component": "Power source",
            "message": "No battery or source component was detected in the circuit.",
            "fix": "Add a valid voltage source or battery to complete the circuit.",
        })

    if not load_components:
        errors.append({
            "type": "Missing load",
            "component": "Load component",
            "message": "No load component such as resistor, LED, capacitor, or similar part was detected.",
            "fix": "Add a valid load component to form a meaningful circuit.",
        })

      # --------------------------------------------------------
    # Terminal connection checks
    # --------------------------------------------------------
    name_map: Dict[int, str] = {}
    comp_connected_terminals: Dict[int, int] = {}

    for i, comp in enumerate(components):
        name_map[i] = _component_name(comp, i)
        comp_connected_terminals[i] = _count_connected_terminals(
            comp,
            wires=wires,
            junctions=junctions,
            max_dist=18,
        )

    for i, comp in enumerate(components):
        cname = name_map[i]
        connected_terminals = comp_connected_terminals[i]

        # Ground can have one visible connection in many drawings
        if _is_ground(comp):
            if connected_terminals == 0:
                errors.append({
                    "type": "Disconnected ground",
                    "component": cname,
                    "message": "The ground symbol does not appear connected to any wire or node.",
                    "fix": "Connect the ground symbol to the intended return path.",
                })
            continue

        # Generic 2-terminal / component checks
        if connected_terminals == 0:
            errors.append({
                "type": "Unconnected component",
                "component": cname,
                "message": f"{cname} does not appear connected to the circuit.",
                "fix": f"Connect both terminals of {cname} to the proper wire path.",
            })
        elif connected_terminals == 1:
            errors.append({
                "type": "Open circuit",
                "component": cname,
                "message": f"Only one terminal of {cname} appears connected.",
                "fix": f"Connect the open terminal of {cname} to the intended node or wire.",
            })

    # --------------------------------------------------------
    # OCR label quality check
    # Only for passive / commonly labelled components
    # --------------------------------------------------------
    for i, comp in enumerate(components):
        cname = name_map[i]
        label = _norm(comp.get("label"))

        if label in {"resistor", "capacitor", "inductor", "battery", "led", "diode", "switch"}:
            texts = _ocr_texts(comp)
            if label in {"resistor", "capacitor", "inductor", "battery"} and len(texts) == 0:
                errors.append({
                    "type": "Missing or unreadable label",
                    "component": cname,
                    "message": f"The value or text near {cname} is missing or unreadable.",
                    "fix": f"Write the label or value of {cname} more clearly near the component.",
                })

    # --------------------------------------------------------
    # Connectivity group analysis
    # --------------------------------------------------------
    adjacency = _build_component_adjacency(components, wires, junctions)
    groups = _connected_components(adjacency) if adjacency else []

    circuit_type = _guess_circuit_type(components, wires, junctions, adjacency)

    if len(groups) > 1:
        # If there are multiple isolated groups with actual components, circuit is fragmented
        nontrivial_groups = [g for g in groups if len(g) > 0]
        if len(nontrivial_groups) > 1:
            errors.append({
                "type": "Fragmented circuit",
                "component": "Multiple components",
                "message": "The detected components appear split into separate unconnected parts.",
                "fix": "Check the wiring and join all intended components into the same circuit path.",
            })

    # --------------------------------------------------------
    # Source isolation checks
    # --------------------------------------------------------
    for i, comp in enumerate(components):
        if not _is_source(comp):
            continue

  
        cname = name_map[i]
        neighbors = adjacency.get(i, set()) if adjacency else set()
        if len(neighbors) == 0 and len(load_components) > 0:
            errors.append({
                "type": "Isolated source",
                "component": cname,
                "message": f"{cname} does not appear connected to the rest of the circuit.",
                "fix": f"Connect {cname} to the intended circuit path.",
            })

    # --------------------------------------------------------
    # Optional ground return check
    # --------------------------------------------------------
    if ground_components and source_components and load_components:
        any_ground_link = False
        for i, comp in enumerate(components):
            if _is_ground(comp) and comp_connected_terminals.get(i, 0) > 0:
                any_ground_link = True
                break

        if not any_ground_link:
            errors.append({
                "type": "Ground not connected",
                "component": "GND",
                "message": "A ground symbol was detected but it does not appear connected.",
                "fix": "Connect the ground symbol to the intended return line.",
            })

    # --------------------------------------------------------
    # Final status
    # --------------------------------------------------------
    # Remove duplicates while preserving order
    seen = set()
    deduped_errors = []
    for err in errors:
        key = (
            err.get("type", "").strip().lower(),
            err.get("component", "").strip().lower(),
            err.get("message", "").strip().lower(),
            err.get("fix", "").strip().lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped_errors.append(err)

    if deduped_errors:
        return {
            "circuit_type": circuit_type,
            "status": "error",
            "errors": deduped_errors,
        }

    # If components exist but there are no strong errors from heuristic analysis
    if components:
        return {
            "circuit_type": circuit_type,
            "status": "ok",
            "errors": [],
        }

    return {
        "circuit_type": "Unknown circuit",
        "status": "unknown",
        "errors": [],
    }