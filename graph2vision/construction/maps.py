"""Overlapping route-map crops used in benchmark construction."""
import math
from pathlib import Path
from PIL import Image


def crop_boxes(width, height, mode="diagonal", overlap=0.25):
    """Overlap is shared area / source area (common central area for four-corner mode)."""
    if not 0 < overlap < 1 or min(width, height) < 4:
        raise ValueError("Require 0 < overlap < 1 and image dimensions >= 4")
    if mode == "horizontal":
        h = round(height * (1+overlap)/2)
        boxes = [(0, 0, width, h), (0, height-h, width, height)]
    elif mode == "vertical":
        w = round(width * (1+overlap)/2)
        boxes = [(0, 0, w, height), (width-w, 0, width, height)]
    elif mode in {"diagonal", "four-corner"}:
        fraction = (1+math.sqrt(overlap))/2
        w, h = round(width*fraction), round(height*fraction)
        boxes = [(0, 0, w, h), (width-w, height-h, width, height)]
        if mode == "four-corner":
            boxes.extend([(width-w, 0, width, h), (0, height-h, w, height)])
    else:
        raise ValueError("Unknown crop mode")
    return boxes


def crop_map(source, destination, *, mode="diagonal", overlap=0.25):
    from graph2vision.utils.io import write_json
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Crop destination must be new")
    with Image.open(source) as img:
        boxes = crop_boxes(*img.size, mode=mode, overlap=overlap)
        destination.mkdir(parents=True)
        for i, box in enumerate(boxes):
            img.crop(box).convert("RGB").save(destination / f"crop{i}.png")
        metadata = {"mode": mode, "requested_overlap_area": overlap, "source_size": list(img.size),
                    "boxes": [list(b) for b in boxes]}
    write_json(destination / "crops.json", metadata)
    return metadata
