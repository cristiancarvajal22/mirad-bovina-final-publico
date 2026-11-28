"""Inspeccionar y preparar un dataset YOLO de lesiones individuales."""
import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageOps

from bovino.common import new_directory, read_json, require, sha256, write_json, verify_prepared_data
from bovino.data import decoded, group_images, image_identity, split_groups


def read_boxes(path):
    require(path.is_file(), f"Falta la anotación {path}; una etiqueta ausente no significa imagen sana")
    boxes = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        fields = line.split()
        require(len(fields) == 5, f"Se requieren cajas YOLO, no polígonos: {path}")
        values = list(map(float, fields))
        require(all(math.isfinite(v) for v in values), f"Coordenadas no finitas: {path}")
        cls, x, y, w, h = values
        require(cls == int(cls) and cls >= 0, f"Clase inválida: {path}")
        require(0 < w <= 1 and 0 < h <= 1 and 0 <= x <= 1 and 0 <= y <= 1,
                f"Caja fuera de rango: {path}")
        require(x - w/2 >= -1e-5 and y - h/2 >= -1e-5 and x + w/2 <= 1.00001 and y + h/2 <= 1.00001,
                f"Caja sale de la imagen: {path}")
        boxes.append([int(cls), x, y, w, h])
    return boxes


def audit(source, out, source_url, license_name):
    source, out = Path(source).resolve(), new_directory(out)
    require(source_url.startswith("https://"), "Registra la URL de procedencia")
    require(bool(license_name.strip()), "Registra la licencia declarada de los datos")
    spec = yaml.safe_load((source / "data.yaml").read_text(encoding="utf-8"))
    names = spec.get("names")
    require(isinstance(names, (dict, list)) and len(names) == 1,
            "Este importador requiere una sola clase de lesión. No fusionar vacas sanas, vacas enfermas y lesiones")
    class_id = 0 if isinstance(names, list) else int(next(iter(names)))
    rows, errors = [], []
    (out / "previews").mkdir()
    # No se ejecutan ni se siguen las rutas externas del YAML descargado.
    for image_path in sorted(source.rglob("*")):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"} or image_path.parent.name != "images":
            continue
        try:
            label_path = image_path.parent.parent / "labels" / (image_path.stem + ".txt")
            boxes = read_boxes(label_path)
            require(all(b[0] == class_id for b in boxes), f"Clase no declarada en {label_path}")
            with Image.open(image_path) as original:
                require(original.getexif().get(274, 1) in (0, 1),
                        "La foto tiene rotación EXIF: normaliza imagen y cajas en la fuente antes de importarla")
            image = decoded(image_path.read_bytes())
            pixels, dhash = image_identity(image)
            variants = set()
            for angle in (0, 90, 180, 270):
                rotated = image.rotate(angle, expand=True)
                for view in (rotated, ImageOps.mirror(rotated)):
                    variants.add(f"{image_identity(view)[1]:016x}")
            identifier = sha256(image_path)[:20] + f"_{len(rows)}"
            preview = image.copy()
            preview.thumbnail((640, 640))
            draw = ImageDraw.Draw(preview)
            for _, x, y, w, h in boxes:
                draw.rectangle(((x-w/2)*preview.width, (y-h/2)*preview.height,
                                (x+w/2)*preview.width, (y+h/2)*preview.height), outline="#ff3030", width=2)
            preview.save(out / "previews" / f"{identifier}.jpg")
            # Roboflow conserva el nombre original antes de .rf. en sus aumentos.
            source_image_id = ""
            if ".rf." in image_path.stem:
                source_image_id = image_path.stem.split(".rf.")[0]
            rows.append({"id": identifier, "path": str(image_path), "label_path": str(label_path),
                         "source_image_id": source_image_id,
                         "file_sha256": sha256(image_path), "annotation_sha256": sha256(label_path),
                         "label": "lesion_lsd", "pixel_sha256": pixels, "dhash": f"{dhash:016x}",
                         "dhash_variants": sorted(variants),
                         "width": image.width, "height": image.height, "boxes": [[0, *b[1:]] for b in boxes]})
        except (ValueError, OSError) as exc:
            errors.append({"path": str(image_path), "error": str(exc)})
    require(rows, "No hay imágenes YOLO legibles en carpetas images/ con sus labels/")
    group_images(rows)
    # Variantes con anotaciones distintas requieren revisión; conservar siempre una sola por grupo.
    with (out / "review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "group", "boxes", "large_box", "decision", "animal_id", "notes", "preview"])
        writer.writeheader()
        for r in rows:
            writer.writerow({"id": r["id"], "group": r["group"], "boxes": len(r["boxes"]),
                             "large_box": any(b[3]*b[4] > .5 for b in r["boxes"]), "decision": "",
                             "animal_id": "", "notes": "", "preview": f"previews/{r['id']}.jpg"})
    write_json(out / "audit.json", {"records": rows, "errors": errors, "source_url": source_url,
        "declared_license": license_name, "annotation_scope": "not_yet_verified"})
    print(f"{len(rows)} imágenes inspeccionables; {len(errors)} errores. Revisa TODAS las cajas en previews/.")


def prepare(audit_dir, review_path, out, confirm_individual_lesions, classification, seed=42):
    require(confirm_individual_lesions, "Confirma tras la revisión que las cajas delimitan lesiones individuales")
    audit_dir = Path(audit_dir)
    report = read_json(audit_dir / "audit.json")
    require(not report["errors"], "Corrige anotaciones ilegibles o inválidas y repite la auditoría")
    indexed = {r["id"]: r for r in report["records"]}
    with Path(review_path).open(encoding="utf-8-sig", newline="") as f:
        reviews = list(csv.DictReader(f))
    require(len({r["id"] for r in reviews}) == len(reviews) and {r["id"] for r in reviews} == set(indexed),
            "El CSV debe contener exactamente una revisión por imagen")
    selected = []
    for review in reviews:
        require(review["decision"].strip().lower() in {"keep", "reject"}, "Completa cada decision con keep o reject")
        row = indexed[review["id"]]
        require(review["group"] == row["group"], "No cambies grupos en la revisión")
        if review["decision"].strip().lower() == "keep":
            require(sha256(row["path"]) == row["file_sha256"] and sha256(row["label_path"]) == row["annotation_sha256"],
                    "Los datos cambiaron; repite la auditoría")
            selected.append(row | {"animal_id": review.get("animal_id", "").strip()})
    # Alinear ambos modelos: una foto de prueba del detector nunca puede usarse
    # como entrenamiento del clasificador. Solo incorporar negativos de piel sana
    # revisados visualmente: una etiqueta automática no confirma ausencia de lesiones.
    classification = Path(classification)
    cls_manifest = verify_prepared_data(classification)
    require(cls_manifest.get("review_sha256"), "La clasificación de referencia debe estar revisada")
    anchors = []
    for row in cls_manifest["records"]:
        anchors.append(row | {"id": "anchor_" + row["id"], "label": "lesion_lsd", "fixed_split": row["split"],
                               "original_label": row["label"]})
        if row["label"] == "PielSana" and row.get("review_method", "manual") == "manual":
            image_path = classification / row["path"]
            selected.append(row | {"id": "normal_" + row["id"], "path": str(image_path.resolve()),
                "label": "lesion_lsd", "file_sha256": sha256(image_path), "boxes": [],
                "fixed_split": row["split"], "animal_id": row.get("animal_id", ""), "negative_reviewed": True})
    group_images(selected + anchors)
    healthy_groups = {r["group"] for r in anchors
                      if r["original_label"] == "PielSana" and r.get("review_method", "manual") == "manual"}
    require(not any(r["boxes"] and r["group"] in healthy_groups for r in selected),
            "Hay lesiones anotadas en una foto similar a piel sana. Resuelve la discrepancia entre fuentes")
    animals = defaultdict(set)
    for row in selected + anchors:
        if row.get("animal_id"):
            animals[row["group"]].add(row["animal_id"])
    require(all(len(v) <= 1 for v in animals.values()), "IDs de animal contradictorios en un grupo visual")
    for row in selected + anchors:
        if animals[row["group"]]:
            row["animal_id"] = next(iter(animals[row["group"]]))
    unique = {}
    for row in sorted(selected, key=lambda r: (-r["width"]*r["height"], -len(r["boxes"]), r["id"])):
        unique.setdefault(row["group"], row)
    rows = list(unique.values())
    require(rows and any(r["boxes"] for r in rows), "No hay lesiones revisadas para entrenar")
    assignment = split_groups(rows + anchors, seed)
    for split in ("train", "val", "test"):
        require(any(assignment[r["id"]] == split and r["boxes"] for r in rows),
                f"Faltan imágenes con lesiones en {split}; reúne más grupos revisados")
    out = new_directory(out)
    for split in ("train", "val", "test"):
        (out / split / "images").mkdir(parents=True)
        (out / split / "labels").mkdir()
    for row in rows:
        split = assignment[row["id"]]
        image_target = out / split / "images" / (row["id"] + ".jpg")
        label_target = out / split / "labels" / (row["id"] + ".txt")
        decoded(Path(row["path"]).read_bytes()).save(image_target, quality=95)
        label_target.write_text("".join(" ".join(map(str, b)) + "\n" for b in row["boxes"]), encoding="utf-8")
        row["split"] = split
        row["prepared_path"] = image_target.relative_to(out).as_posix()
        row["prepared_sha256"] = sha256(image_target)
        row["prepared_label_sha256"] = sha256(label_target)
    (out / "data.yaml").write_text(yaml.safe_dump({"path": str(out.resolve()), "train": "train/images",
        "val": "val/images", "test": "test/images", "names": {0: "lesion_lsd"}}, sort_keys=False), encoding="utf-8")
    write_json(out / "manifest.json", {"records": rows, "seed": seed, "annotation_scope": "individual_lesions_reviewed",
        "audit_sha256": sha256(audit_dir / "audit.json"), "review_sha256": sha256(review_path),
        "classification_manifest_sha256": sha256(classification / "manifest.json"),
        "source_url": report["source_url"], "declared_license": report["declared_license"]})
    print(f"Preparadas {len(rows)} imágenes en {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--source", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--source-url", required=True)
    a.add_argument("--license", dest="license_name", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--confirm-individual-lesions", action="store_true")
    p.add_argument("--classification", type=Path, required=True, help="Datos revisados del clasificador: negativos y particiones comunes")
    p.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        if args.command == "audit":
            audit(args.source, args.out, args.source_url, args.license_name)
        else:
            prepare(args.audit, args.review, args.out, args.confirm_individual_lesions, args.classification, args.seed)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"No se pudo preparar detección: {exc}\n")


if __name__ == "__main__":
    main()

