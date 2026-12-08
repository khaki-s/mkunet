"""GT-free, signed 3D proposals for the frozen nnInteractive corrector."""
from __future__ import annotations

from operator import index

import numpy as np
from scipy import ndimage

from ....prompt_sampling import _negative_rectangle

HEADS = ("WT", "TC", "ET")
BOUNDARY_SOURCE = "boundary_expansion"
CONTEXT_SOURCE = "appearance_context"
BOUNDARY_TILE = 16
V3_MIN_COMPONENT_VOXELS = (30, 15, 5)
V3_ADD_ERROR_THRESHOLDS = (0.45, 0.45, 0.25)
V3_PROTECTED_PROBABILITY = 0.80
PROPOSAL_FEATURE_NAMES = (
    "head", "positive", "log_region_voxels", "log_component_voxels", "component_region_fraction",
    "axial_span", "baseline_support", "r3d_support", "absolute_probability_disagreement",
    "sam_coverage", "sam_support", "anchor_baseline_support", "anchor_r3d_support",
    "prompt_area_fraction",
)


def _side(probability, positive):
    return probability if positive else 1.0 - probability


def _probability(values, shape, source):
    result = np.asarray(values)
    if (result.shape != shape or result.dtype.kind not in "buif" or not np.isfinite(result).all()
            or result.min() < 0 or result.max() > 1):
        raise ValueError(f"{source} must contain probabilities on the native grid {shape}")
    return result


def _suppress(volumes, history, radius):
    shape = np.asarray(volumes[0][0].shape)
    width = int(np.ceil(radius))
    for previous in history:
        head = previous["head"]
        head = HEADS.index(head) if isinstance(head, str) else index(head)
        point = np.asarray(previous["point"], dtype=int)
        if head not in range(len(HEADS)) or point.shape != (3,) or np.any(point < 0) or np.any(point >= shape):
            raise ValueError("Prompt history has an invalid native point or head")
        lo, hi = np.maximum(0, point - width), np.minimum(shape, point + width + 1)
        section = tuple(slice(start, stop) for start, stop in zip(lo, hi))
        offsets = np.ogrid[tuple(slice(start, stop) for start, stop in zip(lo - point, hi - point))]
        keep = sum(offset ** 2 for offset in offsets) > radius ** 2
        for mask in volumes[head]:
            mask[section] &= keep


def _sam_planes(current, baseline, r3d, seeds, planes, query, budget):
    if query is None or budget == 0:
        return planes
    priorities = []
    for head, (add, remove) in enumerate(seeds):
        first = []
        for mask in (add, remove):
            sizes = np.count_nonzero(mask, axis=(0, 1))
            if sizes.any():
                first.append(int(sizes.argmax()))
        if not first:
            active = current > head
            uncertainty = active & ((np.abs(baseline[head] - 0.5) <= 0.2)
                                    | (np.abs(r3d[head] - 0.5) <= 0.2))
            sizes = np.count_nonzero(uncertainty, axis=(0, 1))
            if not sizes.any():
                sizes = np.count_nonzero(active, axis=(0, 1))
            if sizes.any():
                first.append(int(sizes.argmax()))
        priorities.append(list(dict.fromkeys(z for z in first if (head, z) not in planes)))
    for rank in range(2):
        for head, locations in enumerate(priorities):
            if rank >= len(locations):
                continue
            z = locations[rank]
            result = query(head, z, current[:, :, z] > head)
            if result is not None:
                planes[head, z] = _probability(result, current.shape[:2], "SAM")
            budget -= 1
            if budget == 0:
                return planes
    return planes


def _prompt_box(component, anchor, offset, shape, padding, max_extent):
    z = anchor[2] - offset[2]
    connected, _ = ndimage.label(component[:, :, z])
    local_xy = tuple(anchor[:2] - offset[:2])
    points = np.argwhere(connected == connected[local_xy]) + offset[:2]
    lo = np.maximum(0, points.min(0) - padding)
    hi = np.minimum(shape[:2], points.max(0) + padding + 1)
    lo = np.maximum(lo, np.minimum(anchor[:2] - max_extent // 2, hi - max_extent))
    hi = np.minimum(hi, lo + max_extent)
    return [[int(a), int(b)] for a, b in zip(lo, hi)] + [[int(anchor[2]), int(anchor[2] + 1)]]


def _components(mask, head, positive, volume, baseline, r3d, sam, count, minimum,
                padding, max_extent, include_support, *, origin=None, native_shape=None,
                proposal=None):
    boundary_tile = origin is not None
    origin = np.zeros(3, dtype=int) if origin is None else origin
    native_shape = mask.shape if native_shape is None else native_shape
    extent, = ndimage.find_objects(mask.astype(np.uint8), max_label=1)
    if extent is None:
        return []
    labels, n = ndimage.label(mask[extent])
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    eligible = np.flatnonzero(sizes[1:] >= minimum) + 1
    nested_windows = ndimage.find_objects(labels)
    ranked = eligible[np.argsort(-sizes[eligible], kind="stable")[:count * 3]]
    candidates = []
    for i in ranked:
        window = nested_windows[i - 1]
        component = labels[window] == i
        offset = np.array([outer.start + inner.start for outer, inner in zip(extent, window)])
        support_box = [[int(a), int(a + n)] for a, n in zip(offset + origin, component.shape)]
        local = np.argwhere(component) + offset
        coords = local + origin if boundary_tile else local
        patch = tuple(local.T)
        base_side = _side(baseline[patch], positive)
        r3d_side = _side(r3d[patch], positive)
        voxel_quality = 0.35 * base_side + 0.65 * r3d_side
        if proposal is not None:
            voxel_quality = 0.55 * voxel_quality + 0.45 * _side(proposal[patch], positive)
        depth = ndimage.distance_transform_edt(np.pad(component, 1))[1:-1, 1:-1, 1:-1][component]
        center = int(np.argmax(depth * (0.75 + 0.25 * voxel_quality)))
        anchor = coords[center]
        box = _prompt_box(component, anchor, offset + origin, native_shape, padding, max_extent)
        sam_values = []
        for z in range(*support_box[2]):
            if (head, z) in sam:
                xy = coords[coords[:, 2] == z, :2]
                if len(xy):
                    sam_values.append(_side(sam[head, z][tuple(xy.T)], positive))
        size, span = len(coords), component.shape[2]
        sampled = np.concatenate(sam_values) if sam_values else np.empty(0)
        area = (box[0][1] - box[0][0]) * (box[1][1] - box[1][0])
        features = [head, positive, np.log1p(volume), np.log1p(size), size / max(1, volume),
                    span, base_side.mean(), r3d_side.mean(), np.abs(base_side - r3d_side).mean(),
                    len(sampled) / size, sampled.mean() if len(sampled) else 0.5,
                    base_side[center], r3d_side[center], area / (native_shape[0] * native_shape[1])]
        quality = voxel_quality.mean()
        score = np.sqrt(size) * (0.5 + 0.5 * quality) * np.sqrt(min(4, span) / 4)
        if boundary_tile:
            score *= quality
        candidate = {"head": head, "point": anchor.tolist(), "box": box, "positive": positive,
                     "kind": "point_box", "support_box": support_box, "component_voxels": size,
                     "component_slices": span, "features": [float(v) for v in features],
                     "rank_score": float(score)}
        if include_support:
            candidate["support_indices"] = np.ravel_multi_index(tuple(coords.T), native_shape)
        candidates.append(candidate)
    return sorted(candidates, key=lambda row: (-row["rank_score"], row["point"]))[:count]


def _boundary_tiles(mask, head, volume, baseline, r3d, sam, minimum, padding,
                    max_extent, include_support, proposal):
    native = np.nonzero(mask)
    if len(native[0]) < minimum:
        return []
    tiles = tuple((dim + BOUNDARY_TILE - 1) // BOUNDARY_TILE for dim in mask.shape)
    tile_indices = np.ravel_multi_index(tuple(axis // BOUNDARY_TILE for axis in native), tiles)
    quality = 0.35 * baseline[native] + 0.65 * r3d[native]
    if proposal is not None:
        quality = 0.55 * quality + 0.45 * proposal[native]
    sizes = np.bincount(tile_indices, minlength=int(np.prod(tiles)))
    eligible = np.flatnonzero(sizes >= minimum)
    weight = np.bincount(tile_indices, weights=quality, minlength=len(sizes))
    ranks = weight[eligible] / np.sqrt(sizes[eligible])
    choices = []
    for tile_index in eligible[np.argsort(-ranks, kind="stable")[:8]]:
        origin = BOUNDARY_TILE * np.asarray(np.unravel_index(tile_index, tiles))
        block = tuple(slice(i, i + BOUNDARY_TILE) for i in origin)
        extra = proposal[block] if proposal is not None else None
        choices.extend(_components(mask[block], head, True, volume, baseline[block], r3d[block],
                                   sam, 1, minimum, padding, max_extent, include_support,
                                   origin=origin, native_shape=mask.shape, proposal=extra))
    if not choices:
        return []
    candidate = min(choices, key=lambda row: (-row["rank_score"], row["point"]))
    return [{**candidate, "source": BOUNDARY_SOURCE}]


def _context_disagreements(current, baseline, r3d, context, scope, seeds, history, radius):
    disagreements = []
    for head in range(len(HEADS)):
        pair = []
        for direction, positive in enumerate((True, False)):
            wrong_side = (current <= head) if positive else (current > head)
            appearance = _side(context[head], positive)
            support = (_side(baseline[head], positive) >= .35) | (_side(r3d[head], positive) >= .35)
            pair.append(wrong_side & scope[head] & ~seeds[head][direction]
                        & ((appearance >= .65) | ((appearance >= .50) & support)))
        disagreements.append(pair)
    _suppress(disagreements, history, radius)
    return disagreements


def _context_proposals(current, r3d, context, disagreements, seeds, sam, minimum,
                       padding, max_extent, include_support):
    """Offer spatially distinct corrections, including direct multi-head transitions."""
    proposals = []
    for head, pair in enumerate(disagreements):
        volume = int(np.count_nonzero(current > head))
        for direction, (positive, mask) in enumerate(zip((True, False), pair)):
            candidates = _components(mask & ~seeds[head][direction], head, positive, volume,
                                     context[head], r3d[head], sam,
                                     1, minimum, padding, max_extent, include_support, proposal=context[head])
            proposals.extend({**candidate, "source": CONTEXT_SOURCE} for candidate in candidates)
    return sorted(proposals, key=lambda row: (-row["rank_score"], row["head"], not row["positive"], row["point"]))


def propose_interactions(current, baseline_probability, r3d_probability, *, sam_probabilities=None,
                         sam_query=None, history=(), per_head_direction=2, max_sam_queries=6,
                         min_component_voxels=5, support_threshold=0.55, sam_threshold=0.65,
                         box_padding=2, box_max_extent=64, repeat_radius=5.0, include_support=False,
                         expand_boundary=False, proposal_probability=None, context_evidence=None):
    """Generate signed point/box candidates with no reference-label input.

    Grid order is [X,Y,Z], with region probabilities [3,X,Y,Z]. A candidate
    crosses one label boundary: h→h+1 for an add, h+1→h for a removal. The
    prompt box spans one axial plane; support_box describes its 3D component.
    SAM accepts a mapping {(head,z): [X,Y]} or a bounded lazy callback
    ``sam_query(head, z, current_head_plane)``. Existing SAM planes are reused.
    Set include_support for exact flat component indices, which are NumPy arrays.
    Optional expansion returns one separate near-boundary add per region when
    supported, drawing from Legacy probabilities in [0.20, 0.55). A native
    independent proposal field may help rank these additions. Optional
    context_evidence contains probabilities and their learned spatial scope,
    supplying candidates that can cross more than one nested boundary.
    """
    current = np.asarray(current)
    if (current.ndim != 3 or min(current.shape) < 1 or current.dtype.kind not in "ui"
            or current.min() < 0 or current.max() > len(HEADS)):
        raise ValueError("Expected native nested integer labels [X,Y,Z] in 0..3")
    shape = (len(HEADS), *current.shape)
    baseline = _probability(baseline_probability, shape, "Baseline")
    r3d = _probability(r3d_probability, shape, "R3D")
    proposal = (_probability(proposal_probability, shape, "Independent proposal")
                if expand_boundary and proposal_probability is not None else None)
    if context_evidence is not None:
        context, scope = context_evidence
        context = _probability(context, shape, "Appearance context")
        scope = np.asarray(scope, dtype=bool)
        if scope.shape != shape:
            raise ValueError("Appearance context scope must match the three native-grid probabilities")
    count, budget, minimum, padding, max_extent = map(index, (per_head_direction, max_sam_queries,
                                                              min_component_voxels, box_padding, box_max_extent))
    if (min(count, minimum, max_extent) < 1 or min(budget, padding) < 0
            or not 0.5 <= support_threshold < 0.95 or not 0.5 <= sam_threshold <= 1.0
            or not np.isfinite(repeat_radius) or repeat_radius < 0):
        raise ValueError("Invalid proposal thresholds, component budget or prompt geometry")
    planes = {}
    for key, values in (sam_probabilities or {}).items():
        head, z = map(index, key)
        if not (0 <= head < len(HEADS) and 0 <= z < current.shape[2]):
            raise ValueError("SAM plane outside the native grid or region range")
        planes[head, z] = _probability(values, current.shape[:2], "SAM")

    seeds = []
    for head in range(len(HEADS)):
        pair = []
        for positive in (True, False):
            b, r = _side(baseline[head], positive), _side(r3d[head], positive)
            enough = (r >= support_threshold) | ((b >= support_threshold + 0.05) & (r >= 0.35))
            pair.append((current == head + int(not positive)) & enough)
        seeds.append(pair)
    history = tuple(history)
    _suppress(seeds, history, repeat_radius)
    query_seeds = seeds
    if context_evidence is not None:
        disagreements = _context_disagreements(current, baseline, r3d, context, scope, seeds,
                                               history, repeat_radius)
        query_seeds = [[primary | learned for primary, learned in zip(head, extra)]
                       for head, extra in zip(seeds, disagreements)]
    planes = _sam_planes(current, baseline, r3d, query_seeds, planes, sam_query, budget)
    for (head, z), plane in planes.items():
        for direction, positive in enumerate((True, False)):
            b, r = _side(baseline[head, :, :, z], positive), _side(r3d[head, :, :, z], positive)
            desired = _side(plane, positive) >= sam_threshold
            desired &= (b >= 0.35) | (r >= 0.35)
            seeds[head][direction][:, :, z] |= (current[:, :, z] == head + int(not positive)) & desired
    if planes and history:
        _suppress(seeds, history, repeat_radius)

    result = []
    for head, pair in enumerate(seeds):
        volume = int(np.count_nonzero(current > head))
        for positive, mask in zip((True, False), pair):
            result.extend(_components(mask, head, positive, volume, baseline[head], r3d[head], planes,
                                      count, minimum, padding, max_extent, include_support))
    result.sort(key=lambda row: (-row["rank_score"], row["head"], not row["positive"], row["point"]))
    if context_evidence is not None:
        learned = _context_proposals(current, r3d, context, disagreements, seeds, planes,
                                     minimum, padding, max_extent, include_support)
        result = [{**candidate, "source": "primary"} for candidate in result] + learned
    if not expand_boundary:
        return result
    for candidate in result:
        candidate.setdefault("source", "primary")

    expanded = []
    for head, (primary_add, _) in enumerate(seeds):
        near = ndimage.binary_dilation(current > head, iterations=6)
        band = (current == head) & (baseline[head] >= 0.20) & (baseline[head] < 0.55)
        expanded.append([band & near & ~primary_add])
    _suppress(expanded, history, repeat_radius)
    for head, (mask,) in enumerate(expanded):
        extra = proposal[head] if proposal is not None else None
        result.extend(_boundary_tiles(mask, head, int(np.count_nonzero(current > head)),
                                      baseline[head], r3d[head], planes, minimum, padding,
                                      max_extent, include_support, extra))
    return result


def _shrink_negative_box(lo, hi, anchor_xy, protect_2d):
    """Keep the anchor and remove high-confidence foreground from the box."""
    r0, r1, c0, c1 = _negative_rectangle(
        (lo[0], hi[0], lo[1], hi[1]), tuple(anchor_xy), protect_2d,
    )
    return (r0, c0), (r1, c1)


def _v3_components(mask, head, positive, volume, baseline, r3d, error_field, count):
    extent, = ndimage.find_objects(mask, max_label=1)
    if extent is None:
        return []
    labels, component_count = ndimage.label(mask[extent])
    sizes = np.bincount(labels.ravel(), minlength=component_count + 1)
    eligible = np.flatnonzero(sizes[1:] >= V3_MIN_COMPONENT_VOXELS[head]) + 1
    if not len(eligible):
        return []

    base_side = _side(baseline[extent], positive)
    r3d_side = _side(r3d[extent], positive)
    quality = np.maximum(np.maximum(base_side, r3d_side), error_field[extent])
    integrals = ndimage.sum_labels(quality, labels, eligible)
    windows = ndimage.find_objects(labels)
    protect = not positive and head < 2
    candidates = []
    for ranked in np.argsort(-integrals, kind="stable"):
        label = eligible[ranked]
        window = windows[label - 1]
        component = labels[window] == label
        offset = np.array([outer.start + inner.start for outer, inner in zip(extent, window)])
        anchors = component
        if protect:
            anchors = component & (baseline[extent][window] < V3_PROTECTED_PROBABILITY)
            anchors &= r3d[extent][window] < V3_PROTECTED_PROBABILITY
        if not anchors.any():
            continue
        depth = ndimage.distance_transform_edt(np.pad(component, 1))[1:-1, 1:-1, 1:-1]
        deepest = np.flatnonzero(anchors & (depth == depth[anchors].max()))
        anchor_index = deepest[np.argmax(quality[window].ravel()[deepest])]
        local_anchor = np.unravel_index(anchor_index, component.shape)
        anchor = np.asarray(local_anchor) + offset

        box = _prompt_box(component, anchor, offset, mask.shape, 2, 64)
        if protect:
            z = anchor[2]
            protection = ((baseline[:, :, z] >= V3_PROTECTED_PROBABILITY)
                          | (r3d[:, :, z] >= V3_PROTECTED_PROBABILITY))
            lo, hi = _shrink_negative_box(*zip(*box[:2]), anchor[:2], protection)
            box[:2] = [[start, stop] for start, stop in zip(lo, hi)]
        support_box = [[int(start), int(start + length)] for start, length in zip(offset, component.shape)]
        size, span = int(sizes[label]), component.shape[2]
        base_values, r3d_values = base_side[window][component], r3d_side[window][component]
        area = (box[0][1] - box[0][0]) * (box[1][1] - box[1][0])
        features = [head, positive, np.log1p(volume), np.log1p(size), size / max(1, volume),
                    span, base_values.mean(), r3d_values.mean(), np.abs(base_values - r3d_values).mean(),
                    0.0, 0.5, base_side[window][local_anchor], r3d_side[window][local_anchor],
                    area / (mask.shape[0] * mask.shape[1])]
        candidates.append({
            "head": head, "positive": positive, "point": anchor.tolist(), "box": box,
            "kind": "point" if head == 2 else "point_box", "support_box": support_box,
            "component_voxels": size, "component_slices": span, "features": [float(v) for v in features],
            "rank_score": float(integrals[ranked]), "source": "primary",
        })
        if len(candidates) == count:
            break
    return candidates


def propose_v3(current, baseline_probability, r3d_probability, error_fields, *, history=(), per_head_direction=4):
    """Locate signed full-volume errors using Legacy/R3D evidence and optional ErrorNet scores.

    ErrorNet channels are ordered WT+/WT-, TC+/TC-, ET+/ET-. Negative WT
    and TC boxes exclude foreground strongly supported by either coarse model.
    """
    current = np.asarray(current)
    if (current.ndim != 3 or min(current.shape) < 1 or current.dtype.kind not in "ui"
            or current.min() < 0 or current.max() > len(HEADS)):
        raise ValueError("Expected native nested integer labels [X,Y,Z] in 0..3")
    shape = (len(HEADS), *current.shape)
    baseline = _probability(baseline_probability, shape, "Baseline").astype(np.float32, copy=False)
    r3d = _probability(r3d_probability, shape, "R3D").astype(np.float32, copy=False)
    errors = (_probability(error_fields, (2 * len(HEADS), *current.shape), "ErrorNet")
              if error_fields is not None else None)
    count = index(per_head_direction)
    if count < 1:
        raise ValueError("per_head_direction must be positive")

    seeds = []
    for head, (base, residual) in enumerate(zip(baseline, r3d)):
        add = ((residual >= .25) & (residual - base >= .08)) | (base >= .20)
        remove = (residual <= .45) | ((base <= .65) & (residual <= .55))
        if errors is not None:
            add |= errors[2 * head] >= V3_ADD_ERROR_THRESHOLDS[head]
            remove |= errors[2 * head + 1] >= .45
        seeds.append(((current <= head) & add, (current > head) & remove))
    _suppress(seeds, history, 5.0)

    proposals = []
    for head, pair in enumerate(seeds):
        volume = int(np.count_nonzero(current > head))
        for direction, mask in enumerate(pair):
            error = errors[2 * head + direction] if errors is not None else np.broadcast_to(0.0, current.shape)
            proposals.extend(_v3_components(mask, head, direction == 0, volume, baseline[head], r3d[head],
                                            error, count))
    return sorted(proposals, key=lambda row: (-row["rank_score"], row["head"], not row["positive"], row["point"]))
