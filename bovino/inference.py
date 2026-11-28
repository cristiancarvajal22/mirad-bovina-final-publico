"""Contrato de decisión y geometría, sin dependencia de PyTorch."""
import math
import numpy as np

from bovino.common import LABELS, require


def letterbox_geometry(width, height, side=640):
    require(width > 0 and height > 0 and side > 0, "Tamaño inválido")
    scale = min(side / width, side / height)
    # Redondeo positivo idéntico a Kotlin roundToInt.
    new_width, new_height = max(1, math.floor(width*scale+.5)), max(1, math.floor(height*scale+.5))
    return {"width": new_width, "height": new_height,
            "left": (side-new_width)//2, "top": (side-new_height)//2,
            "scale_x": new_width/width, "scale_y": new_height/height}


def iou(a, b):
    overlap = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    union = max(0., a[2]-a[0])*max(0., a[3]-a[1]) + max(0., b[2]-b[0])*max(0., b[3]-b[1]) - overlap
    return overlap/union if union else 0.


def decode_detections(output, width, height, side=640, threshold=.25, nms_iou=.45, limit=100):
    output = np.asarray(output)
    require(output.ndim == 3 and output.shape[0:2] == (1, 5), "Se esperaba YOLO11 de una clase [1,5,N]")
    geo = letterbox_geometry(width, height, side)
    candidates = []
    for x, y, w, h, score in output[0].T:
        if not np.all(np.isfinite([x, y, w, h, score])) or score < threshold or w <= 0 or h <= 0:
            continue
        box = [float(np.clip((x-w/2-geo["left"])/geo["scale_x"], 0, width)),
               float(np.clip((y-h/2-geo["top"])/geo["scale_y"], 0, height)),
               float(np.clip((x+w/2-geo["left"])/geo["scale_x"], 0, width)),
               float(np.clip((y+h/2-geo["top"])/geo["scale_y"], 0, height))]
        if box[2] > box[0] and box[3] > box[1]:
            candidates.append({"box": box, "score": float(score)})
    kept = []
    for detection in sorted(candidates, key=lambda r: -r["score"]):
        if all(iou(detection["box"], other["box"]) <= nms_iou for other in kept):
            kept.append(detection)
            if len(kept) >= limit:
                break
    return kept


def classification_label(scores, mode):
    require(mode in {"eye", "skin"}, "Modo inválido")
    require(len(scores) == 5 and all(math.isfinite(v) and 0 <= v <= 1 for v in scores), "Puntuaciones inválidas")
    ranked = sorted(range(5), key=lambda i: (-scores[i], i))
    label = LABELS[ranked[0]]
    if label == "NoValido" or (mode == "eye" and label.startswith("Piel")) or (mode == "skin" and label.startswith("Ojo")):
        return "NoValido"
    return label


def decision(scores, mode):
    label = classification_label(scores, mode)
    return {"label": label, "run_detector": mode == "skin" and label != "NoValido"}

