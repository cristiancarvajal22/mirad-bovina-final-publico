"""Compara foto completa y recortes usando solo la partición de validación."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bovino.inference import decode_detections, iou, letterbox_geometry


def main():
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    model = YOLO(ROOT / "work/runs/experimento_001/detector-final/weights/best.pt").model.float().eval()
    manifest = json.loads((ROOT / "work/runs/experimento_001/detection-manifest.json").read_text())
    rows = [x for x in manifest["records"] if x["split"] == "val"]
    output = ROOT / "work/verification/localization-validation.json"
    results = []
    for n, row in enumerate(rows):
        image = Image.open(ROOT / "work/detection-final" / row["prepared_path"]).convert("RGB")
        width, height = image.size
        crop_w, crop_h = max(1, round(width * .65)), max(1, round(height * .65))
        regions = [(0, 0, width, height)]
        regions += [(x, y, x+crop_w, y+crop_h)
                    for y in [0, height-crop_h] for x in [0, width-crop_w]]
        predictions = []
        started = time.perf_counter()
        for region in regions:
            crop = image.crop(region)
            g = letterbox_geometry(*crop.size)
            prepared = Image.new("RGB", (640, 640), (114, 114, 114))
            prepared.paste(crop.resize((g["width"], g["height"]), Image.Resampling.BILINEAR), (g["left"], g["top"]))
            tensor = np.asarray(prepared, dtype=np.float32).transpose(2, 0, 1)[None] / 255
            with torch.no_grad():
                raw = model(torch.from_numpy(np.ascontiguousarray(tensor)))
                raw = (raw[0] if isinstance(raw, (tuple, list)) else raw).numpy()
            boxes = decode_detections(raw, *crop.size, threshold=.05)
            for b in boxes:
                b["box"] = [b["box"][0]+region[0], b["box"][1]+region[1], b["box"][2]+region[0], b["box"][3]+region[1]]
            predictions.append(boxes)
        ground_truth = [[(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height]
                        for _, x, y, w, h in row["boxes"]]
        results.append({"id": row["id"], "truth": ground_truth, "regions": predictions,
                        "seconds": time.perf_counter()-started})
        print(f"Validacion {n+1}/{len(rows)}: foto completa {len(predictions[0])} candidatos", flush=True)
    summary = []
    for tiled in [False, True]:
        for threshold in [.1, .15, .2, .25]:
            tp = fp = fn = negatives_with_boxes = 0
            for item in results:
                candidates = [b for group in item["regions"][:5 if tiled else 1] for b in group if b["score"] >= threshold]
                kept = []
                for b in sorted(candidates, key=lambda x: -x["score"]):
                    if all(iou(b["box"], old["box"]) <= .45 for old in kept):
                        kept.append(b)
                        if len(kept) == 100:
                            break
                unmatched = set(range(len(item["truth"])))
                for b in kept:
                    match = max(unmatched, key=lambda k: iou(b["box"], item["truth"][k]), default=None)
                    if match is not None and iou(b["box"], item["truth"][match]) >= .5:
                        tp += 1
                        unmatched.remove(match)
                    else:
                        fp += 1
                fn += len(unmatched)
                negatives_with_boxes += int(not item["truth"] and bool(kept))
            summary.append({"tiled": tiled, "threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
                            "f1": 2*tp/max(1, 2*tp+fp+fn), "negative_images_with_boxes": negatives_with_boxes})
    output.write_text(json.dumps({"runtime": "PyTorch CPU; pesos con paridad LiteRT previamente verificada", "split": "val", "samples": len(results), "iou_match": .5,
                                  "summary": summary, "predictions": results}, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
