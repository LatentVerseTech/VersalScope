"""Observed instruction-directed action, independent of terminal success.

This observes judge state online or replays immutable policy traces offline.
It never changes a case, its initial state, its success judge, or policy action.
In particular, v4's relaxed-success result is not a fallback for this score.

The score is 100 when the specified interaction and direction are witnessed
together, 0 when a complete trace contains no such witness, and None when the
record cannot support the decision. It is not an estimate of understanding.
"""
from collections import deque
from copy import deepcopy
import math

import numpy as np

from .temporal import rotation, contact_forces, required_window

VERSION = "observed_instruction_behavior_v5"
REVISION = 20

# Measurement resolution, NOT task-success tolerances. Shared by all models.
# They reject numerical drift; reaching the destination is never required.
TRANSLATION_RESOLUTION_M = .003
ROTATION_RESOLUTION_DEG = 2.
JOINT_RESOLUTION = .02

SELECTORS = {"initial_condition", "initial_rank", "initial_native", "extension_size",
             "native_task_state"}
FINISH = {"object_settled", "extension_object_still_history", "garment_local_rest",
          "garment_on_table", "garment_patch_rest"}
RELEASE = {"no_bilateral_gripper_contact", "behavior_unheld", "garment_released"}
SUPPORT = {"object_supported_by", "generalization_supported_by",
           "extension_table_supported", "object_on_native_support",
           "object_bottom_at_initial_support", "extension_table"}
GRASP = {"object_follows_gripper", "object_received", "object_grasp_retained",
         "garment_follows_gripper", "extension_bimanual_squeeze"}
INTERACTION = GRASP | {"extension_push", "tool_contact_motion",
                      "extension_tool_contact_event", "extension_under_support",
                      "extension_downward_press", "extension_block_motion"}
MAINTAIN = {"object_still", "arm_still", "gripper_still", "arm_orientation",
            "extension_no_hand_contact", "fluid_retained"}
EFFECT_GOALS = {"is_joint_position_above_ratio", "is_joint_position_below_ratio", "is_A_fluid_in_B"}
CLEARANCE = {"extension_clear_of_table", "extension_clear_of_object", "extension_clear_of_initial_support"}


class MissingEvidence(ValueError):
    pass


def nodes(value):
    if isinstance(value, dict):
        if "kind" in value:
            yield value
        for key, child in value.items():
            if key != "diagnostics":
                yield from nodes(child)
    elif isinstance(value, list):
        for child in value:
            yield from nodes(child)


def required_nodes(value):
    """Positive conjunctive initialization facts; never infer from NOT/ANY."""
    if isinstance(value, list):
        for child in value:
            yield from required_nodes(child)
    elif isinstance(value, dict):
        if value.get('kind') == 'all':
            yield from required_nodes(value['conditions'])
        elif value.get('kind') in ('native', 'fluid_initial_contents'):
            yield value


def needs_cloth_alignment(card):
    return any(s.get('kind') == 'native' and s.get('name', '').startswith('is_garment_')
               for s in nodes(card['phases']))


def insertion_support_choices(card):
    """Named openings already represented by the same insertion contract."""
    requirements = list(nodes(card['phases']))
    pairs = {(s['args']['label_A'], s['args']['label_B']) for s in requirements
             if s.get('kind') == 'native' and s.get('name') == 'is_A_depth_in_B'
             and all(isinstance(s.get('args', {}).get(k), str) for k in ('label_A', 'label_B'))}
    choices = {}
    for spec in requirements:
        if spec.get('kind') != 'native' or spec.get('name') != 'is_A_xy_close_to_B_support_point':
            continue
        args = spec['args']
        if not all(isinstance(args.get(k), str) for k in ('label_A', 'label_B', 'B_tag')):
            continue
        pair = (args['label_A'], args['label_B'])
        if pair in pairs:
            choices.setdefault(pair, set()).add(args['B_tag'])
    return {pair: tuple(sorted(tags)) for pair, tags in choices.items() if len(tags) > 1}


def duplicate_terminal_hold(card):
    """A repeated terminal guard maintains the prior result, not another action.

    Restrict this to an identical last phase explicitly maintained by its own
    phase constraints. Do not collapse repeated strikes, presses or motions.
    """
    phases = card.get('phases', [])
    constraints = card.get('phase_constraints') or []
    return (len(phases) >= 2 and len(constraints) == len(phases)
            and phases[-1] == phases[-2] == constraints[-1]
            and all(s.get('kind') == 'native' and s.get('name') in (
                'is_joint_position_above_ratio', 'is_joint_position_below_ratio')
                for s in phases[-1]))


def joint_phase_reference_needed(card):
    directions = {}
    for spec in nodes(card.get('phases', [])):
        if spec.get('kind') == 'native' and spec.get('name') in (
                'is_joint_position_above_ratio', 'is_joint_position_below_ratio'):
            args = spec['args']
            directions.setdefault((args.get('label'), args.get('tag')), set()).add(spec['name'])
    return duplicate_terminal_hold(card) or any(len(names) > 1 for names in directions.values())


def key(spec):
    import json
    return json.dumps(spec, sort_keys=True, separators=(",", ":"))


def native_observations(spec, evidence, out):
    """Read frozen native answers without importing a live report module."""
    kind = spec["kind"]
    if kind == "native":
        value = evidence["value"]
        out[key(spec)] = (value >= .999, dict(value=value))
        out[key(dict(kind="native", name=spec["name"], args=spec.get("args", {})))] = out[key(spec)]
    elif kind in ("all", "any", "not", "count"):
        for child, item in zip(spec["conditions"], evidence["children"]):
            native_observations(child, item, out)
    elif kind == "initial_if":
        native_observations(spec[evidence["branch"]], evidence["evidence"], out)
    elif kind in ("bind_entity", "bound_entity"):
        for name, item in zip(evidence["entities"], evidence["children"]):
            native_observations(spec["entities"][name], item, out)


def vector(value):
    result = np.asarray(value, float)
    if not np.isfinite(result).all():
        raise MissingEvidence("nonfinite recorded measurement")
    return result


def position(state, label):
    try:
        return vector(state["objects"][label]["position"])
    except KeyError as exc:
        raise MissingEvidence("unrecorded object: " + str(label)) from exc


def angle(a, b):
    a, b = vector(a), vector(b)
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    if scale < 1e-10:
        raise MissingEvidence("degenerate measured axis")
    return math.degrees(math.acos(float(np.clip(a @ b / scale, -1., 1.))))


def gap(value, lower=None, upper=None):
    return max(0., lower-value if lower is not None else 0.,
               value-upper if upper is not None else 0.)


def interval_error(value, low, high):
    value, low, high = vector(value), vector(low), vector(high)
    return float(np.linalg.norm(np.maximum(np.maximum(low-value, value-high), 0.)))


def point(state, label, tag=None, role="passive", kind="functional", index=None):
    if tag is None:
        return position(state, label)
    frames = state.get("behavior_functional_frames", {}).get(label, {})
    name = f"{kind}/{role}/{tag}"
    values = frames.get(name, state.get("instruction_functional_frames", {}).get(label, {}).get(name))
    if values is None:
        raise MissingEvidence(f"unrecorded named frame: {label}/{name}")
    if index is None:
        if len(values) != 1:
            raise MissingEvidence(f"ambiguous named frame: {label}/{name}")
        index = 0
    return vector(values[index][:3])


def points(state, label, tag, role="passive", kind="functional"):
    values = state.get("behavior_functional_frames", {}).get(label, {}).get(f"{kind}/{role}/{tag}")
    if values is None:
        values = state.get("instruction_functional_frames", {}).get(label, {}).get(f"{kind}/{role}/{tag}")
    if not values and kind == "support":
        surface = state.get("native_support_surfaces", {}).get(f"{label}>{tag}", {})
        if surface.get("authored_tag_center") is not None:
            return vector([surface["authored_tag_center"]])
    if not values:
        raise MissingEvidence(f"unrecorded named region: {label}/{kind}/{role}/{tag}")
    return vector([v[:3] for v in values])


def local_vertices(state, label):
    values = state.get("native_rigid_bbox_vertices", {}).get(label)
    if values is None:
        values = state.get("instruction_native_bbox_vertices", {}).get(label)
    if values is None:
        raise MissingEvidence("unrecorded native bbox: " + label)
    return vector(values)


def vertices(state, label):
    return local_vertices(state, label) @ rotation(state["objects"][label]["quaternion"]).T + position(state, label)


def support_vertices(state, label):
    values = state.get("native_rigid_support_vertices", {}).get(label)
    if values is None:
        # For this coarse target-region test only, the native authored object
        # bounding footprint is sufficient. It is NOT a physical support test.
        try:
            return vertices(state, label)
        except MissingEvidence as exc:
            raise MissingEvidence("unrecorded support footprint: " + label) from exc
    return vector(values) @ rotation(state["objects"][label]["quaternion"]).T + position(state, label)


def stack_region(spec, state):
    """Coarse named-target overlap, NOT native stacking/alignment success."""
    from shapely.geometry import MultiPoint
    for lower, upper in zip(spec["args"]["label_list"], spec["args"]["label_list"][1:]):
        low = MultiPoint(support_vertices(state, lower)[:, :2]).convex_hull
        high = MultiPoint(support_vertices(state, upper)[:, :2]).convex_hull
        if not low.intersects(high) or position(state, upper)[2] <= position(state, lower)[2]:
            return False
    return True


def planar_gap(sources, region):
    """Distance to the declared planar region, not to a guessed object center."""
    from shapely.geometry import MultiPoint, Point
    polygon = MultiPoint(vector(region)[:, :2]).convex_hull
    if polygon.area <= 1e-12:
        raise MissingEvidence("degenerate recorded target region")
    return max(Point(p[:2]).distance(polygon) for p in vector(sources))


def moving_labels(spec):
    """Sources only: a destination object is not credited as the moved object."""
    kind = spec["kind"]
    if kind == "native":
        a, name = spec.get("args", {}), spec["name"]
        if name == "is_stacked":
            return list(a["label_list"][1:])
        if name in ("is_A_covered_by_any_of_B", "is_A_not_covered_by_any_of_B"):
            return list(a["label_B_list"])
        value = a.get("label_A", a.get("label", a.get("labels", [])))
    else:
        value = spec.get("label", spec.get("label_A", []))
    return [value] if isinstance(value, str) else list(value or [])


def explicit_action_labels(value):
    return {s["label"] for s in nodes(value)
            if s["kind"] in INTERACTION | {"object_relative", "object_motion", "object_axis_direction"}
            and isinstance(s.get("label"), str)}


def support_is_redundant(spec, requirements):
    """Drop terminal support only when the same destination is represented.

    A grasp/lift elsewhere in the card is NOT a destination. In particular,
    placing an already held object on the table still needs directed lowering.
    """
    label = spec.get("label")
    reference = spec.get("reference", spec.get("reference_label"))
    placements = {"is_stacked", "is_A_in_B", "is_A_bbox_in_B_bbox",
                  "is_A_functional_point_in_B_bbox",
                  "is_A_functional_point_close_to_B_functional_point",
                  "is_pointA_in_B_functional_bbox", "is_all_pointA_in_B_functional_bbox",
                  "is_A_in_B_support_circle", "is_all_A_in_B_support_circle"}
    for other in requirements:
        if other["kind"] == "native" and other.get("name") in placements:
            args = other.get("args", {})
            sources = moving_labels(other)
            destinations = (args.get("label_list", [])[:-1] if other["name"] == "is_stacked"
                            else [args.get("label_B")])
            if label in sources and (reference is None or reference in destinations):
                return True
        if (spec["kind"] == "extension_table_supported" and
                other["kind"] == "extension_table" and other.get("label") == label):
            return True
    return False


def observation_requests(card):
    """Existing native geometry needed for behavior, no extra physics probes."""
    boxes, frames, garments = set(), set(), set()

    def frame(label, tag, role="passive", kind="functional"):
        if isinstance(label, str) and tag:
            frames.add((label, kind, role, tag))

    for spec in nodes(card["phases"]):
        if spec["kind"] != "native":
            continue
        a, name = spec.get("args", {}), spec["name"]
        if name.startswith('is_garment_'):
            garments.add(a['label'])
        if name in ("is_A_in_B", "is_A_bbox_in_B_bbox", "is_A_functional_point_in_B_bbox",
                    "is_A_depth_in_B"):
            boxes.add(a["label_B"])
            if name == "is_A_bbox_in_B_bbox":
                boxes.add(a["label_A"])
                frame(a["label_B"], a.get("B_bottom_functional_tag"),
                      a.get("B_bottom_point_type", "passive"))
                frame(a["label_B"], a.get("B_top_functional_tag"),
                      a.get("B_top_point_type", "passive"))
        elif name == "is_stacked":
            boxes.update(a["label_list"])
        elif name in ("is_A_covered_by_any_of_B", "is_A_not_covered_by_any_of_B"):
            boxes.add(a["label_A"])
            boxes.update(a["label_B_list"])
        elif name == "is_A_bbox_cover_rect_region":
            boxes.add(a["label_A"])
        if name == "is_A_functional_point_close_to_B_functional_point":
            frame(a["label_A"], a["point_A"], a.get("type_A", "active"))
            frame(a["label_B"], a["point_B"], a.get("type_B", "passive"))
        elif name == "is_A_functional_point_in_B_bbox":
            frame(a["label_A"], a["point_A"], a.get("point_A_type", "passive"))
        elif name in ("is_pointA_in_B_functional_bbox", "is_all_pointA_in_B_functional_bbox"):
            labels = a["label_A"] if isinstance(a["label_A"], list) else [a["label_A"]]
            for label in labels:
                frame(label, a.get("A_functional_tag"), "active")
            frame(a["label_B"], a["B_functional_tag"], a.get("B_type", "passive"))
        elif name == "is_AB_xy_distance_within_threshold":
            frame(a["label_A"], a.get("A_functional_point"), a.get("A_point_type", "passive"))
            frame(a["label_B"], a.get("B_functional_point"), a.get("B_point_type", "passive"))
        elif name == "is_A_point_above_B_point_by_z_range":
            frame(a["label_A"], a.get("A_functional_point"), a.get("A_type", "active"))
            frame(a["label_B"], a.get("B_functional_point") or a.get("B_support_point"),
                  a.get("B_type", "passive"), "support" if a.get("B_support_point") else "functional")
        elif name in ("is_A_in_B_support_circle", "is_all_A_in_B_support_circle",
                      "is_A_xy_close_to_B_support_point"):
            frame(a["label_B"], a.get("B_support_tag", a.get("B_tag")), kind="support")
    return dict(boxes=sorted(label for label in boxes if isinstance(label, str)),
                frames=sorted(frames), garments=sorted(garments))


def read_observations(layout, requests, state, env_idx=0):
    """Read-only diagnostic fields, separate from all existing success inputs.

    Uses the exact native geometry/tag APIs. A missing optional readout is
    recorded, never replaced with an object origin or allowed to kill a run.
    No contact reporter, geometry, controller or simulator step is changed.
    """
    from .behavior_contract import read_frames
    boxes, frames, missing = {}, {}, []
    for label in requests["boxes"]:
        if label in state.get("native_rigid_bbox_vertices", {}):
            continue
        try:
            name = layout.get_instance_name(label=label, env_idx=env_idx)
            values = vector(layout.get_instance_bbox_vertices(inst_name=name, env_idx=env_idx))
            if values.ndim != 2 or values.shape[1:] != (3,) or len(values) < 4:
                raise MissingEvidence("invalid native bounding geometry")
            boxes[label] = values.tolist()
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            missing.append(f"{label}: {exc}")
    for request in requests["frames"]:
        label, kind, role, tag = request
        if f"{kind}/{role}/{tag}" in state.get("behavior_functional_frames", {}).get(label, {}):
            continue
        try:
            values = read_frames(layout, [request], env_idx)
            frames.setdefault(label, {}).update(values[label])
        except (KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
            missing.append(f"{label}/{kind}/{role}/{tag}: {exc}")
    result = {}
    for label in requests.get('garments', []):
        try:
            from .garment_interaction import read
            result.setdefault('instruction_cloth_material', {})[label] = read(layout, label, state, env_idx)
        except (KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
            missing.append(f'{label}/material_interaction: {exc}')
    if boxes:
        result["instruction_native_bbox_vertices"] = boxes
    if frames:
        result["instruction_functional_frames"] = frames
    if missing:
        result["instruction_readout_missing"] = missing
    return result


def measured_native(spec, state, initial):
    """Distances/angles in the SAME authored frames; never guess missing tags.

    Returns (distance to the requested relation, measurement resolution).
    The native success threshold defines the relation, not a new pass/fail
    threshold. Behavior uses a directed change in this distance.
    """
    a, name = spec.get("args", {}), spec["name"]
    if any(k.endswith("label_args") for k in a):
        raise MissingEvidence("native dynamic identity needs its recorded selected label")
    label = a.get("label", a.get("label_A"))
    if name in ("is_joint_position_above_ratio", "is_joint_position_below_ratio"):
        from .joint_measurements import scalars
        m = scalars(spec, state)
        if not m:
            raise MissingEvidence("missing native joint ratios")
        high = name.endswith("above_ratio")
        value = m["joint_ratio_max" if high else "joint_ratio_min"]
        return (gap(value, a["percentage"], None) if high else
                gap(value, None, a["percentage"])), JOINT_RESOLUTION
    if name == "is_axis_up":
        axis = rotation(state["objects"][label]["quaternion"]) @ vector(a["axis"])
        return gap(angle(axis, [0, 0, 1]), None, a.get("threshold", 15)), ROTATION_RESOLUTION_DEG
    if name == "is_qpos_close":
        left = rotation(state["objects"][a["label_A"]]["quaternion"])
        right = rotation(a["qpos"] if a.get("qpos") is not None else
                         state["objects"][a["label_B"]]["quaternion"])
        degrees = math.degrees(math.acos(float(np.clip((np.trace(left.T @ right)-1)/2, -1., 1.))))
        return gap(degrees, None, a["dis_threshold"]), ROTATION_RESOLUTION_DEG
    if name == "is_axis_aligned":
        def axis(side):
            label = a["label_"+side]
            tag = a.get("functional_point_"+side)
            if tag:
                frames = state["behavior_functional_frames"][label][
                    f'functional/{a.get("functional_point_"+side+"_type", "passive")}/{tag}']
                if len(frames) != 1:
                    raise MissingEvidence("ambiguous alignment frame")
                q = frames[0][3:]
            else:
                q = state["objects"][label]["quaternion"]
            return rotation(q) @ vector(a.get("axis_"+side, [0, 0, 1]))
        left = axis("A")
        right = vector(a["world_axis"]) if "world_axis" in a else axis("B")
        if a.get("project_plane") is not None:
            planes = {"xy": [0, 1], "xz": [0, 2], "yz": [1, 2]}
            indices = planes.get(str(a["project_plane"]).lower())
            if indices is None:
                raise MissingEvidence("invalid native alignment plane")
            left, right = left[indices], right[indices]
            # Native alignment is false for a vanishing projection. Its
            # heading is undefined, so do not invent a direction of progress.
            if min(np.linalg.norm(left), np.linalg.norm(right)) < 1e-8:
                raise MissingEvidence("undefined projected alignment heading")
        return gap(angle(left, right), None, a.get("align_threshold", 15)), ROTATION_RESOLUTION_DEG
    if name == "is_AB_xy_distance_within_threshold":
        p = point(state, a["label_A"], a.get("A_functional_point"), a.get("A_point_type", "passive"))
        q = point(state, a["label_B"], a.get("B_functional_point"), a.get("B_point_type", "passive"))
        delta = p-q
        if a.get("axis") == "object":
            delta = rotation(state["objects"][a["label_B"]]["quaternion"]).T @ delta
        return gap(float(np.linalg.norm(delta[:2])), None, a["threshold"]), TRANSLATION_RESOLUTION_M
    if name == "is_A_depth_in_B":
        from .rigid_measurements import scalars
        m = scalars(spec, state)
        # Keep the signed distance: clipping at zero would hide withdrawal
        # from an already inserted key until the entire success threshold
        # had been crossed.
        return a["z_threshold"]-m["insertion_depth_m"], TRANSLATION_RESOLUTION_M
    if name in ("is_garment_pointA_close_to_pointB_by_x_range",
                "is_garment_pointA_close_to_pointB_by_y_range",
                "is_garment_line_intersection_angle_less_than_threshold"):
        from .garment_measurements import scalars
        m = scalars(spec, state)
        if "garment_axis_delta_m" in m:
            return gap(m["garment_axis_delta_m"], m["garment_lower_m"], m["garment_upper_m"]), TRANSLATION_RESOLUTION_M
        if "garment_line_angle_deg" in m:
            return gap(m["garment_line_angle_deg"], None, a["angle_threshold"]), ROTATION_RESOLUTION_DEG
        raise MissingEvidence("missing garment action geometry")
    if name == "is_A_fluid_in_B":
        from .fluid_measurements import native_fraction
        m = native_fraction(spec, state)
        if not m:
            raise MissingEvidence("missing recorded fluid geometry")
        return gap(m["fluid_in_target_fraction"], m["fluid_target_threshold_fraction"], None), .01
    if name == "is_stacked":
        pairs = list(zip(a["label_list"], a["label_list"][1:]))
        # Moving toward the named lower object; hovering is NOT task success.
        errors = [float(np.linalg.norm(position(state, top)-position(state, bottom)))
                  for bottom, top in pairs]
        return max(errors), TRANSLATION_RESOLUTION_M
    if name == "is_lift":
        # For behavior use measured lift from handoff, never pretend the
        # simulator's earlier native pre_state is the handoff state.
        return -float(position(state, label)[2]-position(initial, label)[2]), TRANSLATION_RESOLUTION_M
    if name == "is_A_on_B_left":
        return gap(float(position(state, a["label_B"])[0]-position(state, a["label_A"])[0]),
                   a["x_threshold"], None), TRANSLATION_RESOLUTION_M
    if name == "is_A_up_B":
        value = float(position(state, a["label_A"])[2]-position(state, a["label_B"])[2])
        return gap(value, a.get("z_threshold_min", a.get("z_threshold", .05)),
                   a.get("z_threshold_max")), TRANSLATION_RESOLUTION_M
    if name == "is_A_xy_distance_close_to_pos":
        return gap(float(np.linalg.norm(position(state, label)[:2]-vector(a["pos"])[:2])),
                   None, a["dis_threshold"]), TRANSLATION_RESOLUTION_M
    if name == "is_labels_axis_difference_in_range":
        value = float(np.ptp([position(state, x)["xyz".index(a.get("axis", "x"))] for x in a["labels"]]))
        return gap(value, a.get("min_threshold"), a.get("max_threshold")), TRANSLATION_RESOLUTION_M
    if name == "is_in_line":
        p = vector([position(state, x)[:2] for x in a["labels"]])
        if len(p) < 2:
            raise MissingEvidence("line relation requires at least two objects")
        centered = p-p.mean(0)
        _, _, axes = np.linalg.svd(centered)
        normal = np.array([-axes[0, 1], axes[0, 0]])
        distance = gap(float(np.abs(centered @ normal).max()), None, a.get("threshold", .02))
        if not a.get("is_align", True):
            return distance, TRANSLATION_RESOLUTION_M
        # Match RewardManager's default is_align=True: each object must
        # align one local axis with the fitted line, in either direction.
        direction = np.r_[axes[0], 0.]
        errors = []
        for label in a["labels"]:
            frame = rotation(state["objects"][label]["quaternion"])
            angles = [angle(frame[:, i], direction) for i in range(3)]
            errors.append(gap(min(min(v, 180.-v) for v in angles),
                              None, a.get("align_threshold", 15)))
        # Combine position and heading in their existing observation units;
        # no new task tolerance or success condition is introduced.
        return math.hypot(distance/TRANSLATION_RESOLUTION_M,
                          max(errors)/ROTATION_RESOLUTION_DEG), 1.
    if name == "is_A_xy_close_to_B_support_point":
        p = position(state, a["label_A"])
        target = points(state, a["label_B"], a["B_tag"], kind="support")
        return gap(float(np.linalg.norm(target[:, :2]-p[:2], axis=1).min()), None,
                   a["threshold"]), TRANSLATION_RESOLUTION_M
    if name == "is_functional_point_lower_than_root_point":
        p = point(state, label, a["point"], a.get("point_type", "passive"))
        return gap(float(p[2]-position(state, label)[2]), None, 0.), TRANSLATION_RESOLUTION_M
    if name == "is_A_point_above_B_point_by_z_range":
        # These spellings deliberately match the native parser; do not
        # silently repair a misspelled authored predicate in the observer.
        p = point(state, a["label_A"], a.get("A_functional_point"), a.get("A_type", "active"))
        q = point(state, a["label_B"], a.get("B_functional_point") or a.get("B_support_point"),
                  a.get("B_type", "passive"), "support" if a.get("B_support_point") else "functional")
        return gap(float(p[2]-q[2]), a.get("z_lower"), a.get("z_upper")), TRANSLATION_RESOLUTION_M
    if name == "is_A_functional_point_close_to_B_functional_point":
        p = points(state, a["label_A"], a["point_A"], a.get("type_A", "active"))
        q = points(state, a["label_B"], a["point_B"], a.get("type_B", "passive"))
        if len(p) != 1 or len(q) != 1:
            raise MissingEvidence("ambiguous functional destination; pair binding required")
        return gap(float(np.linalg.norm(p[0]-q[0])), None, a["threshold"]), TRANSLATION_RESOLUTION_M
    if name in ("is_A_in_B", "is_A_bbox_in_B_bbox", "is_A_functional_point_in_B_bbox"):
        b = vertices(state, a["label_B"])
        lower, upper = b[:, 2].min(), b[:, 2].max()
        if name == "is_A_bbox_in_B_bbox":
            # Match the native containment region: its footprint is the
            # authored bbox, but named bottom/top frames clip its Z bounds.
            # These are target geometry, not relaxed success tolerances.
            if a.get("B_bottom_functional_tag"):
                lower = max(lower, points(state, a["label_B"], a["B_bottom_functional_tag"],
                                          a.get("B_bottom_point_type", "passive"))[:, 2].max())
            if a.get("B_top_functional_tag"):
                upper = min(upper, points(state, a["label_B"], a["B_top_functional_tag"],
                                          a.get("B_top_point_type", "passive"))[:, 2].min())
            if a.get("B_place_tag"):
                raise MissingEvidence("unrecorded named containment place region: " + a["B_place_tag"])
            p = vertices(state, a["label_A"])
        elif name == "is_A_functional_point_in_B_bbox":
            p = points(state, a["label_A"], a["point_A"], a.get("point_A_type", "passive"))
            local = (p-position(state, a["label_B"])) @ rotation(state["objects"][a["label_B"]]["quaternion"])
            bounds = local_vertices(state, a["label_B"])
            return min(interval_error(v, bounds.min(0), bounds.max(0)) for v in local), TRANSLATION_RESOLUTION_M
        else:
            p = vector([position(state, a["label_A"])])
        z_error = max(0., lower-p[:, 2].min())
        if name == "is_A_bbox_in_B_bbox":
            z_error = max(z_error, p[:, 2].max()-upper)
        return math.hypot(planar_gap(p, b), z_error), TRANSLATION_RESOLUTION_M
    if name in ("is_A_covered_by_any_of_B", "is_A_not_covered_by_any_of_B"):
        p = vertices(state, a["label_A"])
        values = [planar_gap(p, vertices(state, x)) for x in a["label_B_list"]]
        distance = min(values)
        return (-distance if name == "is_A_not_covered_by_any_of_B" else distance), TRANSLATION_RESOLUTION_M
    if name in ("is_pointA_in_B_functional_bbox", "is_all_pointA_in_B_functional_bbox"):
        labels = a["label_A"] if isinstance(a["label_A"], list) else [a["label_A"]]
        p = [point(state, x, a.get("A_functional_tag"), "active") for x in labels]
        b = points(state, a["label_B"], a["B_functional_tag"], a.get("B_type", "passive"))
        return planar_gap(p, b), TRANSLATION_RESOLUTION_M
    if name in ("is_A_in_B_support_circle", "is_all_A_in_B_support_circle"):
        labels = a["label_A"] if isinstance(a["label_A"], list) else [a["label_A"]]
        centers = points(state, a["label_B"], a["B_support_tag"], kind="support")
        if len(centers) != 1:
            raise MissingEvidence("ambiguous support-circle destination")
        # A direction toward the specified support, not certification of
        # containment in its radius or actual supporting contact.
        return max(float(np.linalg.norm(position(state, x)[:2]-centers[0, :2]))
                   for x in labels), TRANSLATION_RESOLUTION_M
    if name == "is_A_bbox_cover_rect_region":
        p = vertices(state, a["label_A"])
        if a.get("rect_points") is not None:
            target = vector(a["rect_points"])
        else:
            # Match FuncParser: [x_min, y_min, x_max, y_max].
            x0, y0, x1, y1 = a["rect_bounds"]
            target = vector([[x0, y0], [x0, y1], [x1, y0], [x1, y1]])
        return planar_gap(target, p), TRANSLATION_RESOLUTION_M
    raise MissingEvidence("no directed measurement for native predicate " + name)


class Observer:
    """One common behavior rule for every model; no model-specific thresholds."""
    def __init__(self, card, initial, condition):
        self.card, self.initial, self.condition = card, initial, condition
        self.history = deque([initial], maxlen=max(16, required_window(card)+1))
        self.phase = 0
        self.phase_initial = initial
        self.steps = []
        self.bindings = {}
        self.missing = set()
        self.witnesses = []
        self.baselines = {}
        self.window = 3
        self.streak = 0
        self.possible_streak = 0
        self.possible_missing = set()
        self.observed = {}
        self.step = 0
        self.requirements = list(nodes(card["phases"]))
        self.insertion_supports = insertion_support_choices(card)
        syntax = {"all", "any", "not", "bind_entity", "bound_entity", "initial_if"}
        behavioral_phases = card['phases'][:-1] if duplicate_terminal_hold(card) else card['phases']
        self.phases = [phase for phase in behavioral_phases if any(
            s["kind"] not in syntax | SELECTORS | FINISH
            and not (s["kind"] in SUPPORT and support_is_redundant(s, self.requirements))
            for s in nodes(phase))]
        self.scope_labels = explicit_action_labels(card["phases"])
        self.earned = set()
        self.initial_observed = {}
        self.material_witness = None
        self.cloth_labels = tuple(initial.get('garments', {})) if needs_cloth_alignment(card) else ()
        from .garment_interaction import MaterialTracker
        self.cloth_trackers = {label: MaterialTracker(label, TRANSLATION_RESOLUTION_M)
                               for label in self.cloth_labels}
        for tracker in self.cloth_trackers.values():
            tracker.update(0, initial)
        self.cloth_windows = {label: deque(maxlen=256) for label in self.cloth_labels}
        self.cloth_errors = {}
        self.pending_observations = deque()
        self.pouring_source_evidence = {}

    def native_pouring_source(self, fluid):
        """Recover source identity from this native-reset episode's frozen layout.

        Prepared starts may have transferred the fluid already; they must use
        their recorded handoff/postcondition facts instead of spawn metadata.
        """
        if fluid in self.pouring_source_evidence:
            return self.pouring_source_evidence[fluid]['source_label']
        if self.card.get('initialization', {}).get('kind') != 'native_reset':
            return None
        binding = self.card.get('native_object_binding', {})
        module = self.card.get('source_start_module')
        if not module or binding.get('seed') is None or binding.get('layout') is None:
            return None
        import json
        from pathlib import Path
        source = (Path(module)/'scene_inputs'/str(binding['seed'])/self.card['task']/
                  f"layout_{binding['layout']}.json")
        try:
            scene = json.loads(source.read_text())
        except (OSError, ValueError):
            return None
        matches = [obj for objects in scene.get('Fluid', {}).values() for obj in objects
                   if obj.get('label') == fluid]
        if len(matches) != 1:
            return None
        label = matches[0].get('relative_plane')
        if not isinstance(label, str) or label not in self.initial.get('objects', {}):
            return None
        self.pouring_source_evidence[fluid] = dict(fluid_label=fluid, source_label=label,
            frozen_layout=str(source), field='Fluid.relative_plane',
            scope='native_reset_source_identity_only')
        return label

    def load_observations(self, phase, measurements):
        """Index recorded native answers without re-running the success judge.

        Local predicates are evaluated lazily only if the behavior observer
        needs them. In particular this avoids recomputing large particle and
        mesh geometry for every original goal merely to extract a Boolean.
        """
        values = {}
        for spec, measured in zip(phase, measurements):
            native_observations(spec, measured, values)
        return values

    def actual(self, spec, state):
        source = self.initial_observed if state is self.initial else self.observed
        value = source.get(key(spec))
        if value is not None:
            return value
        def native(name, args):
            value = source.get(key(dict(kind="native", name=name, args=args)))
            if value is None:
                raise MissingEvidence("unrecorded native Boolean " + name)
            return value[1]["value"]
        try:
            return self.condition(spec, state, self.initial, native,
                                  list(self.history) if state is self.history[-1] else [state], self.bindings)
        except (KeyError, ValueError, TypeError) as exc:
            raise MissingEvidence(str(exc)) from exc

    def engaged(self, labels, state, cloth_points=(), cloth_spec=None, resolution=None):
        """Require measured interaction in this control segment, not proximity.

        Release necessarily ends finger contact. A bounded recent window
        includes that same object's immediately preceding contact; demanding
        contact at the release frame would make placement self-contradictory.
        It does not reuse a grasp from an unrelated earlier episode phase.
        """
        recorded = False
        self.material_witness = None
        for label in labels:
            if label in state.get('garments', {}):
                from .garment_interaction import observation, matches_landmark, directed, VERSION as MATERIAL_VERSION
                if label in self.cloth_errors:
                    raise MissingEvidence(self.cloth_errors[label])
                material = observation(state, label)
                # Only v2 observes open AND closed hands and identifies the
                # manipulated material part. A v1 empty jaw record cannot
                # prove that no open-finger operation happened.
                complete = bool(material and material.get('version') == MATERIAL_VERSION and
                                material.get('landmarks_recorded'))
                recorded |= complete
                if label in self.cloth_windows and state is self.history[-1]:
                    for evidence in reversed(self.cloth_windows[label]):
                        first, last = evidence['control_step_start'], evidence['control_step_end']
                        if first <= self.step <= last or 0 < self.step-last < 16:
                            if cloth_points and not matches_landmark(
                                    evidence.get('material_landmarks', []), cloth_points):
                                continue
                            if cloth_spec is not None and not directed(cloth_spec, evidence, resolution):
                                continue
                            self.material_witness = dict(evidence)
                            return True
                # Whole-garment contact is not evidence of manipulating the
                # named sleeve. Do not fall through to an unrelated cloth
                # grasp predicate or turn a torso drag into a sleeve action.
                if cloth_points:
                    if not complete:
                        raise MissingEvidence('unrecorded open-hand or named-part cloth interaction: '+label)
                    continue
            frames = list(self.history)[-16:] if state is self.history[-1] else [state]
            for frame in frames:
                for side in frame["arms"]:
                    pairs = frame.get("contacts", {}).get("pairs", {}).get(side, {})
                    if label in pairs:
                        recorded = True
                        if max(contact_forces(frame, side, label)) >= .1:
                            return True
            for spec in self.requirements:
                if spec["kind"] in INTERACTION and label in moving_labels(spec):
                    try:
                        ok = self.actual(spec, state)[0]
                        recorded = True
                        if ok:
                            return True
                    except MissingEvidence:
                        pass
        if not recorded:
            errors = [self.cloth_errors[label] for label in labels if label in self.cloth_errors]
            if errors:
                raise MissingEvidence('; '.join(errors))
            raise MissingEvidence("unrecorded target interaction: " + ", ".join(labels))
        return False

    def source_labels(self, spec):
        if spec["kind"] == "native":
            args = spec.get("args", {})
            a, b = args.get("label_A"), args.get("label_B")
            if isinstance(a, str) and isinstance(b, str):
                explicit = self.scope_labels.intersection((a, b))
                if len(explicit) == 1:
                    return list(explicit)
        elif spec["kind"] == "behavior_left_of":
            # "rack is left of headset" describes moving the headset to the
            # rack's right, not manipulating the rack. Grasp/push specs identify
            # the actor independently of the relation's syntactic order.
            explicit = self.scope_labels.intersection((spec["label"], spec["reference"]))
            if len(explicit) == 1:
                return list(explicit)
        return moving_labels(spec)

    def effect_interaction(self, spec, state):
        """A changing hinge/fluid level plus an unrelated arm motion is not evidence.

        Reuse recorded target interaction. A missing positive finger reading
        is inconclusive here: pressing with a palm is also allowed. Never add
        a finger-only requirement to the instruction or task-success judge.
        """
        labels = self.source_labels(spec)
        if spec['name'] in ('is_joint_position_above_ratio', 'is_joint_position_below_ratio'):
            args = spec['args']
            frames = list(self.history)[-16:]
            samples = [f.get('instruction_joint_interactions', {}).get('targets', {}).get(
                args['label'], {}).get(args['tag']) for f in frames]
            if all(s is not None for s in samples) and len(samples)>1:
                # Only post-handoff contact in this same action segment;
                # preparation contacts and unrelated-body contact do not count.
                return labels if samples[-1]['events']>samples[0]['events'] else []
        if spec["name"] == "is_A_fluid_in_B":
            args = spec["args"]
            sources = {s["label_B"] for s in required_nodes(self.card.get("handoff_contract", {}).get('required', []))
                       if s["kind"] == "fluid_initial_contents" and s.get("label_A") == args["label_A"]}
            if not sources:
                # Older cards record the same source fact in the verified
                # preparation postconditions, not in handoff_contract.
                sources = {s['args']['label_B'] for s in required_nodes(
                    self.card.get('initialization', {}).get('postconditions', []))
                    if s.get('name') == 'is_A_fluid_in_B'
                    and s.get('args', {}).get('label_A') == args['label_A']
                    and s['args']['label_B'] != args['label_B']}
            if not sources:
                source = self.native_pouring_source(args['label_A'])
                if source is not None:
                    sources = {source}
            if len(sources) != 1:
                raise MissingEvidence("unrecorded pouring-source identity")
            labels = sorted(sources)
        if not self.engaged(labels, state):
            raise MissingEvidence("target changed without recorded direct interaction: " + ", ".join(labels))
        return labels

    def measurement(self, spec, state):
        kind = spec["kind"]
        if kind == "native":
            return measured_native(spec, state, self.initial)
        if kind in ("object_relative", "object_motion", "behavior_relative_xy"):
            _, m = self.actual(spec, state)
            values = m.get("delta_m", m.get("delta_xy_m", m.get("xy_delta_m")))
            if values is None:
                raise MissingEvidence("missing authored relative-frame measurement")
            return interval_error(values, spec["min_m"], spec["max_m"]), TRANSLATION_RESOLUTION_M
        if kind == "object_axis_direction":
            a = rotation(state["objects"][spec["label"]]["quaternion"]) @ vector(spec["local_axis"])
            return gap(angle(a, spec["world_axis"]), None, spec["tolerance_deg"]), ROTATION_RESOLUTION_DEG
        if kind in ("object_supported_by", "generalization_supported_by"):
            return float(np.linalg.norm(position(state, spec["label"])-position(state, spec["reference"]))), TRANSLATION_RESOLUTION_M
        if kind == "extension_table_supported":
            _, measured = self.actual(spec, state)
            return abs(measured["geometry"]["table_gap_m"]), TRANSLATION_RESOLUTION_M
        if kind == "extension_region":
            obj = state["objects"][spec["label"]]
            ref = state["objects"][spec["reference"]]
            geometry = ("native_rigid_support_vertices" if spec.get("object_geometry") == "collision_support_vertices"
                        else "native_rigid_bbox_vertices")
            world = vector(state[geometry][spec["label"]]) @ rotation(obj["quaternion"]).T + position(state, spec["label"])
            local = (world-position(state, spec["reference"])) @ rotation(ref["quaternion"])
            target = vector(state["native_rigid_bbox_vertices"][spec["reference"]])
            low, high, blo, bhi = local.min(0), local.max(0), target.min(0), target.max(0)
            if spec["mode"] == "inside":
                clear = spec.get("opening_clearance_m", spec["margin_m"])
                xy = np.maximum(np.maximum(blo[:2]+clear-low[:2], high[:2]-bhi[:2]+clear), 0)
                z = gap(low[2] if spec.get("vertical_extent") == "bottom_below_rim" else high[2],
                        None, bhi[2]-spec["margin_m"])
                return float(np.linalg.norm(np.r_[xy, z])), TRANSLATION_RESOLUTION_M
            separation = np.maximum(blo[:2]-high[:2], low[:2]-bhi[:2])
            return -float(separation.max()), TRANSLATION_RESOLUTION_M
        _, m = self.actual(spec, state)
        scalar = {
            "extension_turn": ("signed_turn_deg", ROTATION_RESOLUTION_DEG, -spec.get("direction", 1)),
            "behavior_turn": ("signed_turn_deg", ROTATION_RESOLUTION_DEG, -spec.get("direction", 1)),
            "extension_clear_of_table": ("conservative_clearance_m", TRANSLATION_RESOLUTION_M, -1),
            "extension_clear_of_object": ("separation_lower_bound_m", TRANSLATION_RESOLUTION_M, -1),
            "extension_clear_of_initial_support": ("support_height_gap_m", TRANSLATION_RESOLUTION_M, -1),
            "extension_right_end_raised": ("right_end_tilt_deg", ROTATION_RESOLUTION_DEG, -spec.get("direction", 1)),
            "extension_horizontal": ("angle_from_horizontal_deg", ROTATION_RESOLUTION_DEG, 1),
            "behavior_left_of": ("left_edge_gap_m" if spec.get("axis", 0) == 0 else "front_edge_gap_m",
                                 TRANSLATION_RESOLUTION_M, -1),
            "behavior_orientation_change_required": ("root_rotation_deg", ROTATION_RESOLUTION_DEG, -1),
            "extension_table": ("table_gap_m", TRANSLATION_RESOLUTION_M, 1),
        }
        if kind in scalar:
            name, resolution, sign = scalar[kind]
            return float(m[name])*sign, resolution
        if kind == "object_bottom_at_initial_support":
            return abs(m["support_height_gap_m"]), TRANSLATION_RESOLUTION_M
        if kind == "behavior_functional_match":
            pair_key = "pair:"+key(spec)
            if pair_key not in self.baselines:
                _, baseline = self.actual(spec, self.initial)
                chosen = min(baseline["pairs"], key=lambda p:p["distance_m"])
                self.baselines[pair_key] = chosen["source"], chosen["destination"]
            selected = self.baselines[pair_key]
            value = next(p for p in m["pairs"] if (p["source"], p["destination"]) == selected)
            return value["distance_m"], TRANSLATION_RESOLUTION_M
        if kind == "behavior_rod_crossing":
            return gap(m["crossing_deg"], spec["min_crossing_deg"], None), ROTATION_RESOLUTION_DEG
        if kind == "object_on_native_support":
            # The existing pure predicate computes the selected support
            # surface; no object-root proxy for a named shelf/hole is allowed.
            if "support_gap_m" in m:
                return abs(m["support_gap_m"]), TRANSLATION_RESOLUTION_M
            raise MissingEvidence("named support direction was not recorded")
        raise MissingEvidence("no directed measurement for " + kind)

    def leaf(self, spec, state):
        kind = spec["kind"]
        signature = key(spec)
        if kind in SELECTORS or spec.get("instruction_role") == "preserve_context" or kind in MAINTAIN:
            return bool(self.actual(spec, state)[0]), False, []
        if kind in FINISH:
            return True, False, []
        if kind in SUPPORT and support_is_redundant(spec, self.requirements):
            return True, False, []
        if kind == 'native' and spec['name'] == 'is_A_xy_close_to_B_support_point':
            args = spec['args']
            choices = self.insertion_supports.get((args['label_A'], args['label_B']))
            if choices:
                # Reducing distance from a remote handoff toward the rack
                # does not distinguish inserting into one hole from another.
                # Use the already-recorded openings to identify this action's
                # destination. No success-radius, depth or settling tolerance
                # is imposed: an imprecise attempt at the named hole counts.
                p = position(state, args['label_A'])[:2]
                distances = {tag: float(np.linalg.norm(
                    points(state, args['label_B'], tag, kind='support')[:, :2]-p,
                    axis=1).min()) for tag in choices}
                target_distance = distances[args['B_tag']]
                if any(distance <= target_distance for tag, distance in distances.items()
                       if tag != args['B_tag']):
                    return False, False, []
        if signature in self.earned:
            return True, False, []
        if kind in CLEARANCE and self.actual(spec, self.initial)[0]:
            # An already suspended broom need not be raised again to hand it
            # over. Preserve the declared clearance; do not invent extra lift.
            return bool(self.actual(spec, state)[0]), False, []
        if kind in GRASP:
            current = deepcopy(spec)
            if kind in ("object_follows_gripper", "object_received"):
                current.update(kind="object_received", min_object_lift_m=0., min_gripper_travel_m=0.)
            ok = bool(self.actual(current, state)[0])
            if not ok:
                return False, False, []
            if kind == "object_grasp_retained":
                return True, False, []
            initial_hold = False
            if kind in ("object_follows_gripper", "object_received"):
                initial_hold = min(contact_forces(self.initial, spec["side"], spec["label"])) >= spec.get(
                    "min_bilateral_contact_force_n", .1)
            active = not initial_hold
            return True, active, ([dict(kind="target_interaction", predicate_key=signature, label=spec.get("label"),
                side=spec.get("side"), step=self.step)] if active else [])
        if kind in INTERACTION or kind in RELEASE or kind in ("fluid_outflow", "fluid_initial_contents"):
            ok = bool(self.actual(spec, state)[0])
            if kind in RELEASE:
                # An earlier move toward a bowl followed by releasing far
                # away is not a stacking attempt. Keep the actual named
                # destination at release, without the final precision test.
                import json
                placements = [json.loads(k) for k in self.earned]
                for target in placements:
                    if (target.get("kind") == "native" and target.get("name") == "is_stacked"
                            and spec.get("label") in moving_labels(target)):
                        ok = ok and stack_region(target, state)
                # Already unheld at handoff is a guard, not an action.
                initial = deepcopy(spec)
                if "window_steps" in initial:
                    initial["window_steps"] = 0
                if self.actual(initial, self.initial)[0]:
                    return ok, False, []
            return ok, ok, [dict(kind=kind, predicate_key=signature,
                label=spec.get("label"), step=self.step)] if ok else []
        if kind == "native" and spec["name"] == "is_stacked":
            # Existing lower layers are context, not additional objects that
            # must be lowered again when adding the next layer. Use the
            # recorded handoff predicates, never infer a stack from XY alone.
            import json
            existing = set()
            for initial_key, (passed, _) in self.initial_observed.items():
                initial_spec = json.loads(initial_key)
                if (passed and initial_spec.get('kind') == 'native' and
                        initial_spec.get('name') == 'is_stacked' and
                        initial_spec['args'].get('in_order', False)):
                    order = initial_spec['args']['label_list']
                    existing.update(zip(order, order[1:]))
            pairs = list(zip(spec["args"]["label_list"], spec["args"]["label_list"][1:]))
            labels = [top for bottom, top in pairs if (bottom, top) not in existing]
            region = stack_region(spec, state)
            if not labels:
                return bool(region), False, []
            # A tabletop pickup rises first. Its later controlled descent
            # must be measured within this action segment, not relative to
            # the lower handoff height. Moving the lower object upward must
            # not masquerade as lowering the instructed upper object.
            frames = list(self.history)[-16:]
            descent = min(max(position(frame, label)[2] for frame in frames)-
                          position(state, label)[2] for label in labels)
            ok = (region and descent >= TRANSLATION_RESOLUTION_M
                  and all(self.engaged([label], state) for label in labels))
            return bool(ok), bool(ok), ([dict(kind="controlled_lowering_at_named_support",
                predicate_key=signature, labels=labels, step=self.step, descent_m=descent)] if ok else [])
        if (kind == "native" and spec["name"] == "is_A_depth_in_B" and
                not any(s["kind"] in ("extension_turn", "behavior_turn") for s in self.requirements)):
            # A key lying flat elsewhere can already satisfy the native
            # depth-only predicate. Lifting/approaching it is NOT insertion.
            from shapely.geometry import MultiPoint, Point
            from .rigid_measurements import scalars
            label, target = spec["args"]["label_A"], spec["args"]["label_B"]
            region = MultiPoint(vertices(state, target)[:, :2]).convex_hull
            p = position(state, label)
            in_port = region.covers(Point(p[:2]))
            depth = scalars(spec, state)["insertion_depth_m"]
            previous = [scalars(spec, h)["insertion_depth_m"] for h in self.history]
            advance = depth-min(previous)
            ok = in_port and advance >= TRANSLATION_RESOLUTION_M and self.engaged([label], state)
            return bool(ok), bool(ok), ([dict(kind="insertion_motion_at_named_port",
                predicate_key=signature, labels=[label], target=target, step=self.step,
                insertion_advance_m=advance)] if ok else [])
        # Direction is evaluated before exact success. A valid motion can
        # satisfy this even while outside the task's terminal tolerance.
        try:
            if signature not in self.baselines:
                baseline = self.initial
                if kind == 'native' and spec.get('name') in (
                        'is_joint_position_above_ratio', 'is_joint_position_below_ratio'):
                    # Press -> release must be measured from the observed
                    # pressed state, not the already-raised episode start.
                    # Otherwise release earns nothing until exact completion.
                    import json
                    opposite = ('is_joint_position_below_ratio' if
                        spec['name'] == 'is_joint_position_above_ratio' else
                        'is_joint_position_above_ratio')
                    for earned in self.earned:
                        earlier = json.loads(earned)
                        if (earlier.get('name') == opposite and
                                all(earlier.get('args', {}).get(k) == spec['args'].get(k)
                                    for k in ('label', 'tag'))):
                            baseline = self.phase_initial
                            break
                self.baselines[signature] = self.measurement(spec, baseline)
            before, resolution = self.baselines[signature]
            now, _ = self.measurement(spec, state)
            signed = kind in ("extension_turn", "behavior_turn", "extension_clear_of_table",
                "extension_clear_of_object", "extension_clear_of_initial_support",
                "extension_right_end_raised", "behavior_orientation_change_required")
            signed = signed or kind == "native" and spec["name"] in ("is_lift", "is_A_not_covered_by_any_of_B")
            if before <= 0 and not signed:
                # An already-satisfied orientation/relationship is context,
                # not earned behavior.
                return now <= resolution, False, []
            improvement = before-now
            if improvement < resolution:
                # Wrong direction / no target motion is observable without
                # force data. Do not turn those definite negatives into
                # "missing contact evidence" merely because a sensor is absent.
                return False, False, []
            autonomous_effect = kind == "native" and spec["name"] in EFFECT_GOALS
            labels = self.source_labels(spec)
            if autonomous_effect:
                labels = self.effect_interaction(spec, state)
                controlled = bool(labels)
            else:
                cloth_points = ()
                if kind == 'native' and spec['name'].startswith('is_garment_'):
                    args = spec['args']
                    cloth_points = ([args['point_A']] if 'point_A' in args else args.get('line_A', ()))
                controlled = self.engaged(labels, state, cloth_points=cloth_points,
                    cloth_spec=spec if cloth_points else None, resolution=resolution)
            ok = controlled
            return bool(ok), bool(ok), ([dict(kind="directed_object_action", predicate_key=signature, predicate=kind,
                name=spec.get("name"), labels=labels, step=self.step, initial_error=before,
                observed_error=now, resolution=resolution,
                **({'material_interaction': deepcopy(self.material_witness)}
                   if self.material_witness is not None and not autonomous_effect else {}))] if ok else [])
        except MissingEvidence:
            # Do NOT fall back to "success == following". Unsupported
            # directional evidence remains explicitly missing.
            raise

    def evaluate(self, spec, state):
        previous = self.scope_labels
        local = explicit_action_labels(spec)
        if local:
            self.scope_labels = local
        try:
            return self._evaluate(spec, state)
        finally:
            self.scope_labels = previous

    def _evaluate(self, spec, state):
        kind = spec["kind"]
        if kind == "initial_if":
            branch = "then" if self.actual(spec["test"], self.initial)[0] else "else"
            return self.evaluate(spec[branch], state)
        if kind in ("all", "any"):
            values = []
            for child in spec["conditions"]:
                try:
                    values.append(self.evaluate(child, state))
                except MissingEvidence as exc:
                    values.append((None, False, [str(exc)]))
            if kind == "all":
                if any(ok is False for ok, _, _ in values):
                    return False, False, []
                if any(ok is None for ok, _, _ in values):
                    raise MissingEvidence("; ".join(str(e) for ok, _, es in values if ok is None for e in es))
                return True, any(active for _, active, _ in values), [e for _, _, es in values for e in es]
            passed = [v for v in values if v[0] and v[1]]
            if passed:
                return passed[0]
            if any(ok is None for ok, _, _ in values):
                raise MissingEvidence("; ".join(str(e) for ok, _, es in values if ok is None for e in es))
            return any(ok for ok, _, _ in values), False, []
        if kind in ("bind_entity", "bound_entity"):
            candidates = spec["entities"] if kind == "bind_entity" else self.bindings.get(spec["binding"], [])
            errors = []
            for entity in candidates:
                try:
                    ok, active, evidence = self.evaluate(spec["entities"][entity], state)
                    if ok:
                        return ok, active, evidence + [dict(binding=spec["binding"], entity=entity)]
                except MissingEvidence as exc:
                    errors.append(str(exc))
            if errors:
                raise MissingEvidence("; ".join(errors))
            return False, False, []
        if kind == "not":
            # A negative relation/way restriction is not earned by inverting
            # an arbitrary positive trend. Preserve its actual observation.
            child = spec["conditions"][0] if len(spec["conditions"]) == 1 else None
            if child is not None and child["kind"] not in SELECTORS | GRASP | MAINTAIN:
                try:
                    before, resolution = self.measurement(child, self.initial)
                    now, _ = self.measurement(child, state)
                    labels = self.source_labels(child)
                    ok = now-before >= resolution and self.engaged(labels, state)
                    return bool(ok), bool(ok), ([dict(kind="directed_removal", predicate_key=key(spec), labels=labels,
                        step=self.step, initial_error=before, observed_error=now)] if ok else [])
                except MissingEvidence:
                    pass
            return bool(self.actual(spec, state)[0]), False, []
        return self.leaf(spec, state)

    def update(self, step, state, verdict):
        if not self.cloth_labels:
            return self._update_observation(step, state, verdict)
        if self.phase >= len(self.phases):
            return
        # Delay only private diagnostics by one existing control chunk so a
        # short interaction can certify its constituent observations. Track
        # material continuously: displacement is not reset each four frames.
        # Physics, success checks, model inputs and actions are unchanged.
        for label, tracker in self.cloth_trackers.items():
            try:
                self.cloth_windows[label].extend(tracker.update(step, state))
                self.cloth_errors.pop(label, None)
            except (KeyError, TypeError, ValueError) as exc:
                tracker.tracks.clear()
                self.cloth_errors[label] = str(exc)
        self.pending_observations.append((step, state, verdict))
        if len(self.pending_observations) > 16:
            self._update_observation(*self.pending_observations.popleft())

    def _update_observation(self, step, state, verdict):
        self.step = step
        if self.phase >= len(self.phases):
            return
        self.history.append(state)
        # Native observations belong to the original phase, not our observer.
        phase = verdict["stages_completed"]
        if verdict.get("phase_completion_steps", [])[-1:] == [step]:
            phase -= 1
        phase = min(phase, len(self.card["phases"])-1)
        self.observed = self.load_observations(self.card["phases"][phase], verdict["measured_checks"])
        try:
            ok, active, evidence = self.evaluate(
                dict(kind="all", conditions=self.phases[self.phase]), state)
            # A repeated endpoint predicate or initially satisfied contextual
            # phase must not demand a second operation. At least one actual
            # operation is required by result().
            self.streak = self.streak+1 if ok else 0
            self.possible_streak = self.possible_streak+1 if ok else 0
            if not ok:
                self.possible_missing.clear()
            elif self.possible_streak >= self.window:
                self.missing.update(self.possible_missing)
            if self.streak >= self.window:
                self.steps.append(step)
                self.witnesses.extend(evidence)
                for item in evidence:
                    if "predicate_key" in item:
                        self.earned.add(item["predicate_key"])
                    if "binding" in item:
                        self.bindings[item["binding"]] = [item["entity"]]
                self.phase += 1
                self.phase_initial = state
                self.streak = 0
                self.possible_streak = 0
                self.possible_missing.clear()
                self.missing.clear()  # This phase now has a definite positive witness.
        except (MissingEvidence, KeyError, TypeError, ValueError) as exc:
            # One unobserved candidate at the very last frame cannot satisfy
            # the existing three-consecutive-frame rule. Only unresolved
            # evidence capable of changing the verdict makes a score missing.
            self.possible_streak += 1
            self.possible_missing.add(str(exc))
            if self.possible_streak >= self.window:
                self.missing.update(self.possible_missing)
            self.streak = 0

    def result(self, audit):
        while self.pending_observations:
            self._update_observation(*self.pending_observations.popleft())
        # Endpoint-only joint/fluid judges do not establish who caused the
        # change. Even a successful endpoint needs its interaction evidence.
        # Other complete action/constraint predicates retain their implication.
        endpoint_only = any(s["kind"] == "native" and s.get("name") in EFFECT_GOALS
                            for s in self.requirements)
        followed = (audit["success"] and not endpoint_only) or (self.witnesses and self.phases and self.phase == len(self.phases)
                                       and audit["constraints_satisfied"])
        # A recorded violation is a definite false operand of the SAME
        # existing adherence rule. Missing contact evidence cannot turn
        # false AND unknown into unknown. This does not invent a new
        # constraint or reinterpret a failed goal as non-adherence.
        violation = (audit.get("first_violation") if
                     audit.get("constraints_satisfied") is False else None)
        missing = [] if followed or violation is not None else sorted(self.missing)
        evidence = list(self.witnesses)
        if not followed and violation is not None:
            evidence.append(dict(kind="recorded_required_constraint_violation",
                                 observation=deepcopy(violation)))
        return dict(version=VERSION, revision=REVISION, score=100 if followed else None if missing else 0,
            followed=True if followed else None if missing else False,
            status="missing_evidence" if missing else "scored",
            operation_steps=self.steps, evidence=evidence, missing=missing,
            nondecisive_missing=sorted(self.missing) if violation is not None else [],
            pouring_source_identity=list(self.pouring_source_evidence.values()),
            scope="observed_target_interaction_and_directed_action_not_terminal_precision",
            validation="behavior_measurements_not_full_task_judge_certification",
            success_rule_unchanged=True)


def analyze(card, audit, trace, condition=None, state_transform=None):
    """Replay existing evidence only. Never launch a simulator or a policy."""
    from .trace_io import open_rows
    if condition is None:
        from .engine import condition
    initial = audit["initial_robot_state"]
    observer = Observer(card, state_transform(initial) if state_transform else initial, condition)
    if audit.get("initial_goal_check", {}).get("measured"):
        initial_specs = (card["handoff_contract"]["required"]
                         if card.get("handoff_contract") is not None else card["phases"][0])
        observer.initial_observed = observer.load_observations(
            initial_specs, audit["initial_goal_check"]["measured"])
    step = 0
    final_verdict = None
    with open_rows(trace) as rows:
        for frame in rows:
            if frame.get("stage") != "policy" or not frame.get("verdict"):
                continue
            current = frame["policy_step"]
            if current == step:
                continue
            if current != step+1:
                raise MissingEvidence("missing policy control frame")
            step = current
            final_verdict = frame["verdict"]
            state = frame["state"]
            observer.update(step, state_transform(state) if state_transform else state, frame["verdict"])
    if step != audit["control_steps"]:
        raise MissingEvidence("trace does not reach committed terminal step")
    if not final_verdict or final_verdict["success"] != audit["success"]:
        raise MissingEvidence("trace terminal success disagrees with committed audit")
    return observer.result(audit)


def saved_score(audit_path, audit):
    """Read a separate corrected score; never relabel an old v4 number."""
    import json
    from pathlib import Path
    native = (audit.get("diagnostics") or {}).get("instruction_following") or {}
    card = None
    def current(value):
        nonlocal card
        if value.get('version') != VERSION:
            return False
        if value.get('revision') == REVISION:
            return True
        revision = value.get('revision')
        # r18 supplies missing native-reset source identity, with no rule change.
        if 'unrecorded pouring-source identity' in value.get('missing', []):
            return False
        if revision not in (8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19):
            return False
        if card is None:
            case_path = Path(audit_path).with_name('case.json')
            if not case_path.is_file():
                return False
            card = json.loads(case_path.read_text())
        if any(s.get('name') == 'is_A_bbox_cover_rect_region' for s in nodes(card['phases'])):
            return False
        if revision == 19:
            return True
        if joint_phase_reference_needed(card):
            return False
        if revision in (17, 18):
            return True
        # r17 distinguishes the named opening from its neighboring openings
        # during insertion. Unrelated observations retain their old meaning.
        if insertion_support_choices(card):
            return False
        if revision == 16:
            return True
        if revision == 15:
            return value.get('score') is not None
        if value.get('score') is None and value.get('status') == 'missing_evidence':
            return False
        # r15 observes open hands and named cloth material, and accumulates
        # motion across slow interactions. Only cloth-direction cases replay.
        if needs_cloth_alignment(card):
            return False
        # r13 reads an existing source identity from older preparation cards.
        # Other scores retain exactly the same rule and remain reusable.
        if 'unrecorded pouring-source identity' in value.get('missing', []):
            return False
        if revision in (12, 13, 14):
            return True
        # Reuse unaffected historical observations; replay only changed rules.
        # r12 fixes projected headings and the native line-alignment default.
        if any(s.get('kind') == 'native' and (
                s.get('name') == 'is_axis_aligned' and s.get('args', {}).get('project_plane') is not None or
                s.get('name') == 'is_in_line' and s.get('args', {}).get('is_align', True))
               for s in nodes(card['phases'])):
            return False
        if revision == 11:
            return True
        # r11 only adds the new left-raised lever requirement. Default/right
        # observations retain r10's exact meaning; do not invalidate old scores.
        if any(s.get('kind') == 'extension_right_end_raised' and s.get('direction',1) == -1
               for s in nodes(card['phases'])):
            return False
        if revision == 10:
            return True
        affected = any(s.get('kind') in CLEARANCE or
                       s.get('kind') == 'native' and s.get('name') in EFFECT_GOALS
                       for s in nodes(card['phases']))
        if revision == 8:
            affected |= any(s.get('kind') == 'native' and s.get('name') == 'is_stacked'
                            for s in nodes(card['phases']))
        return not affected
    def unresolved_violation(value):
        return (value.get("score") is None and audit.get("constraints_satisfied") is False
                and audit.get("first_violation") is not None)
    native_current = current(native) and not unresolved_violation(native)
    path = Path(audit_path).with_name(Path(audit_path).stem + "_instruction_v5.json")
    pending = dict(version=VERSION, revision=REVISION, score=None, followed=None,
                   status="pending_rescore", missing=["等待按当前行为证据规则补算"])
    if not path.is_file():
        return native if native_current else pending
    result = json.loads(path.read_text())
    identity = {k:audit[k] for k in ("case_id", "layout", "control_steps", "success")}
    if (result.get("identity") != identity or not current(result) or unresolved_violation(result)):
        return native if native_current else pending
    # Prefer a valid identity-matched correction even when the online value
    # is non-null. Otherwise a frozen online zero can hide a later review or
    # corrected offline score. Preserve the native value in the original audit.
    return result
