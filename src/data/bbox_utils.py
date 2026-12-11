"""ILSVRC boxes and exact continuous pixel-area coverage on evaluation crops."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET
import numpy as np


@dataclass(frozen=True)
class BBox:
    xmin: float
    ymin: float
    xmax: float
    ymax: float


def parse_ilsvrc_xml(xml_path) -> tuple[tuple[int, int], list[BBox]]:
    """Read raw XML coordinates without silently changing the annotation origin."""
    root = ET.parse(xml_path).getroot()
    size = (int(root.findtext("size/width")), int(root.findtext("size/height")))
    if min(size) <= 0:
        raise ValueError("XML image dimensions must be positive")
    boxes = [BBox(*(float(box.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax")))
             for box in root.findall("object/bndbox")]
    return size, boxes


def _check_box(box):
    if not all(math.isfinite(v) for v in (box.xmin, box.ymin, box.xmax, box.ymax)):
        raise ValueError("BBox coordinates must be finite")


def project_bboxes_to_eval_crop(bboxes: Sequence[BBox], orig_size: tuple[int, int],
                                image_size: int = 224, crop_pct: float = 0.875) -> list[BBox]:
    """Match torchvision Resize(shorter side) and CenterCrop integer rounding.

    Coordinates are continuous pixel edges, clipped to [0, image_size]. The
    long resized edge is truncated and crop offsets use Python's round(), as
    torchvision does. Projection is for the standard center-crop transform.
    """
    width, height = orig_size
    if min(width, height, image_size) <= 0 or not 0 < crop_pct <= 1:
        raise ValueError("Positive sizes and crop_pct in (0, 1] are required")
    short = math.floor(image_size / crop_pct)
    if width <= height:
        new_w, new_h = short, int(short * height / width)
    else:
        new_w, new_h = int(short * width / height), short
    left, top = int(round((new_w - image_size) / 2)), int(round((new_h - image_size) / 2))
    result = []
    for box in bboxes:
        _check_box(box)
        x1, x2 = np.clip(np.array([box.xmin, box.xmax]) * new_w / width - left, 0, image_size)
        y1, y2 = np.clip(np.array([box.ymin, box.ymax]) * new_h / height - top, 0, image_size)
        if x2 > x1 and y2 > y1:
            result.append(BBox(float(x1), float(y1), float(x2), float(y2)))
    return result


def _union_area(rectangles):
    """Integrate merged y-intervals across all rectangle x edges."""
    edges = sorted({x for r in rectangles for x in (r[0], r[2])})
    area = 0.0
    for left, right in zip(edges, edges[1:]):
        intervals = sorted((y1, y2) for x1, y1, x2, y2 in rectangles if x1 < right and x2 > left)
        covered, end = 0.0, -math.inf
        for start, stop in intervals:
            covered += max(0.0, stop - max(start, end))
            end = max(end, stop)
        area += (right - left) * covered
    return area


def bboxes_to_patch_masks(cropped_bboxes: Sequence[BBox], image_size: int = 224,
                          patch_size: int = 16, overlap_threshold: float = 0.25) -> dict:
    if image_size <= 0 or patch_size <= 0 or image_size % patch_size:
        raise ValueError("image_size must be positive and divisible by patch_size")
    if not 0 <= overlap_threshold <= 1:
        raise ValueError("overlap_threshold must lie in [0, 1]")
    for box in cropped_bboxes:
        _check_box(box)
    g = image_size // patch_size
    coverage = np.zeros(g * g, dtype=np.float64)
    for row in range(g):
        for col in range(g):
            left, top = col * patch_size, row * patch_size
            rects = []
            for box in cropped_bboxes:
                rect = (max(left, box.xmin), max(top, box.ymin),
                        min(left + patch_size, box.xmax), min(top + patch_size, box.ymax))
                if rect[2] > rect[0] and rect[3] > rect[1]:
                    rects.append(rect)
            coverage[row * g + col] = min(1.0, _union_area(rects) / patch_size ** 2)
    foreground = np.flatnonzero(coverage >= overlap_threshold).astype(np.int64)
    return {"foreground": foreground,
            "background": np.flatnonzero(coverage < overlap_threshold).astype(np.int64),
            "fg_ratio": float(len(foreground) / (g * g)),
            "overlap_map": coverage.astype(np.float32)}
