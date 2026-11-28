"""Exportar pesos propios evaluados a LiteRT y comprobar paridad FP32."""
import argparse
import shutil
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

from bovino.common import LABELS, ROOT, new_directory, read_json, require, sha256, write_json, verify_prepared_data
from bovino.models import MEAN, STD, classifier
from bovino.data import decoded
from bovino.inference import letterbox_geometry


def validate_evaluation(report, checkpoint, expected_task):
    require(report.get("task") == expected_task and report.get("split") == "test" and report.get("samples", 0) > 0,
            "Falta evaluación final independiente del modelo")
    require(report["checkpoint_sha256"] == sha256(checkpoint), "La evaluación corresponde a otros pesos")


def probe(path, sample, reference):
    from ai_edge_litert.interpreter import Interpreter
    interpreter = Interpreter(model_path=str(path), num_threads=2)
    interpreter.allocate_tensors()
    ins, outs = interpreter.get_input_details(), interpreter.get_output_details()
    require(len(ins) == len(outs) == 1, "Se requiere una entrada y una salida")
    require(ins[0]["dtype"] == np.float32 and outs[0]["dtype"] == np.float32, "El contrato requiere FP32")
    require(list(ins[0]["shape"]) == list(sample.shape), "El exportador cambió el orden de los ejes")
    interpreter.set_tensor(ins[0]["index"], sample.astype(np.float32))
    interpreter.invoke()
    actual = interpreter.get_tensor(outs[0]["index"])
    require(actual.shape == reference.shape and np.allclose(actual, reference, atol=1e-3, rtol=1e-3),
            "La conversión no conserva las salidas; no instalar este modelo")
    return {"input_shape": list(map(int, ins[0]["shape"])), "output_shape": list(map(int, outs[0]["shape"])),
            "dtype": "float32", "max_absolute_error": float(np.max(np.abs(actual-reference)))}


def run(classifier_checkpoint, detector_checkpoint, classifier_evaluation,
        detector_evaluation, classification_data, detection_data, out):
    """Convertir dos modelos evaluados al formato que utiliza Android."""
    classifier_checkpoint = Path(classifier_checkpoint)
    detector_checkpoint = Path(detector_checkpoint)
    classification_data = Path(classification_data)
    detection_data = Path(detection_data)
    cls_report, det_report = read_json(classifier_evaluation), read_json(detector_evaluation)
    validate_evaluation(cls_report, classifier_checkpoint, "classification")
    validate_evaluation(det_report, detector_checkpoint, "detection")
    verify_prepared_data(classification_data)
    verify_prepared_data(detection_data, detection=True)
    require(cls_report["manifest_sha256"] == sha256(classification_data / "manifest.json"), "Datos de clasificación distintos")
    require(det_report["manifest_sha256"] == sha256(detection_data / "manifest.json"), "Datos de detección distintos")
    import litert_torch
    from ultralytics import YOLO
    out = new_directory(out)
    checkpoint = torch.load(classifier_checkpoint, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    model = classifier(dropout=cfg["classifier"]["dropout"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    cls_sample = torch.rand((1, 3, 224, 224), generator=torch.Generator().manual_seed(42))
    cls_file = out / "classifier.tflite"
    litert_torch.convert(model, (cls_sample,)).export(str(cls_file))
    with torch.no_grad():
        cls_reference = model(cls_sample).numpy()
    cls_contract = probe(cls_file, cls_sample.numpy(), cls_reference)
    require(cls_contract["output_shape"] == [1, 5], "Clasificador incompatible")
    # YOLO exporta junto al checkpoint: usar una copia para conservar el experimento original.
    det_copy = out / "lsd_detector.pt"
    shutil.copy2(detector_checkpoint, det_copy)
    detector = YOLO(det_copy).model.float().eval()
    det_sample = torch.rand((1, 3, 640, 640), generator=torch.Generator().manual_seed(42))
    det_file = out / "lsd_detector.tflite"
    # Convertir la salida raw en píxeles que espera Android. El exportador
    # genérico de Ultralytics normaliza coordenadas y cambia este contrato.
    head = detector.model[-1]
    head.export = True
    head.dynamic = False
    with torch.no_grad():
        detector(det_sample)  # Preparar las anclas de tamaño fijo antes de trazar.
    litert_torch.convert(detector, (det_sample,)).export(str(det_file))
    # Leer con Ultralytics garantiza el mismo head raw usado por el exportador.
    raw_model = YOLO(det_copy).model.float().eval()
    with torch.no_grad():
        raw = raw_model(det_sample)
        det_reference = (raw[0] if isinstance(raw, (tuple, list)) else raw).numpy()
    det_contract = probe(det_file, det_sample.numpy(), det_reference)
    require(len(det_contract["output_shape"]) == 3 and det_contract["output_shape"][:2] == [1, 5],
            "Se requiere YOLO11 de una clase con salida raw [1,5,N]")
    # Comprobar también imágenes reales de validación, sin volver a seleccionar con test.
    from bovino.models import image_transform
    from PIL import Image
    parity = []
    cls_rows = read_json(classification_data / "manifest.json")["records"]
    for label in LABELS:
        row = next(r for r in cls_rows if r["split"] == "val" and r["label"] == label)
        sample = image_transform()(decoded((classification_data / row["path"]).read_bytes())).unsqueeze(0)
        with torch.no_grad():
            reference = model(sample).numpy()
        result = probe(cls_file, sample.numpy(), reference)
        parity.append({"task": "classifier", "id": row["id"], "max_absolute_error": result["max_absolute_error"]})
    det_rows = [r for r in read_json(detection_data / "manifest.json")["records"] if r["split"] == "val"]
    det_rows = sorted(det_rows, key=lambda r: len(r["boxes"]))
    chosen = [det_rows[0]] + ([det_rows[-1]] if len(det_rows) > 1 else [])
    for row in chosen:
        image = decoded((detection_data / row["prepared_path"]).read_bytes())
        g = letterbox_geometry(image.width, image.height)
        padded = Image.new("RGB", (640, 640), (114, 114, 114))
        padded.paste(image.resize((g["width"], g["height"]), Image.Resampling.BILINEAR), (g["left"], g["top"]))
        sample = np.ascontiguousarray(np.asarray(padded).transpose(2,0,1)[None].astype(np.float32)/255.)
        with torch.no_grad():
            raw = raw_model(torch.from_numpy(sample))
            reference = (raw[0] if isinstance(raw, (tuple, list)) else raw).numpy()
        result = probe(det_file, sample, reference)
        parity.append({"task": "detector", "id": row["id"], "max_absolute_error": result["max_absolute_error"]})
    write_json(out / "parity.json", {"tolerance_atol": .001, "tolerance_rtol": .001, "samples": parity})
    metadata = {"schema_version": 1, "labels": LABELS, "thresholds": cfg["inference"],
        "classifier": cls_contract | {"file": cls_file.name, "sha256": sha256(cls_file),
            "resize": "stretch", "scale": 255., "mean": MEAN, "std": STD, "output": "logits"},
        "detector": det_contract | {"file": det_file.name, "sha256": sha256(det_file),
            "resize": "letterbox", "pad_value": 114, "output": "yolo11_xywh_scores", "classes": ["lesion_lsd"]},
        "evaluations": {"classifier": cls_report, "detector": det_report}, "parity": parity,
        "notice": "Puntuaciones del modelo; no son probabilidades clínicas calibradas. Datos de prueba internos."}
    write_json(out / "metadata.json", metadata)
    with ZipFile(out / "android-models.zip", "w", ZIP_DEFLATED) as archive:
        for name in ("metadata.json", "classifier.tflite", "lsd_detector.tflite"):
            archive.write(out / name, name)
    print(f"Modelos verificados: {out / 'android-models.zip'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--classifier-evaluation", type=Path, required=True)
    parser.add_argument("--detector-evaluation", type=Path, required=True)
    parser.add_argument("--classification-data", type=Path, required=True)
    parser.add_argument("--detection-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(
        classifier_checkpoint=args.classifier,
        detector_checkpoint=args.detector,
        classifier_evaluation=args.classifier_evaluation,
        detector_evaluation=args.detector_evaluation,
        classification_data=args.classification_data,
        detection_data=args.detection_data,
        out=args.out,
    )


if __name__ == "__main__":
    main()

