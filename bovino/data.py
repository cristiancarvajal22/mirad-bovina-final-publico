"""Auditoría de ZIP sin ejecutar ni extraer rutas arbitrarias de sus contenidos.

python -m bovino.data audit --source CARPETA --out work/audit
python -m bovino.data prepare --audit work/audit --review REVISION.csv --out work/classification
"""
import argparse
import csv
import hashlib
import io
import random
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from bovino.common import ARCHIVES, LABELS, new_directory, read_json, require, sha256, write_json

Image.MAX_IMAGE_PIXELS = 24_000_000


def decoded(raw):
    with Image.open(io.BytesIO(raw)) as source:
        require(source.width * source.height <= Image.MAX_IMAGE_PIXELS, "Imagen demasiado grande")
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.load()
    return image


def image_identity(image):
    pixels = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
    tiny = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
    dhash = int("".join("1" if b else "0" for b in (tiny[:, 1:] > tiny[:, :-1]).flat), 2)
    return pixels, dhash


def group_images(rows, distance=3):
    """Agrupa copias y variantes próximas; los grupos siguen sujetos a revisión."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    exact, buckets = {}, defaultdict(list)
    for i, row in enumerate(rows):
        key = row["pixel_sha256"]
        if key in exact:
            union(i, exact[key])
        exact[key] = i
        # El detector puede aportar huellas de giros/reflejos de la misma foto.
        for value_hex in row.get("dhash_variants", [row["dhash"]]):
            value = int(value_hex, 16)
            candidates = set()
            for part in range(4):
                candidates.update(buckets[(part, (value >> (part * 16)) & 65535)])
            for j, previous in candidates:
                if (value ^ previous).bit_count() <= distance:
                    union(i, j)
            for part in range(4):
                buckets[(part, (value >> (part * 16)) & 65535)].append((i, value))
    for i, row in enumerate(rows):
        row["group"] = f"g{find(i):06d}"
    return rows


def audit(source, out):
    source, out = Path(source).resolve(), new_directory(out)
    rows, errors, archives = [], [], {}
    previews = out / "previews"
    previews.mkdir()
    for archive, label in ARCHIVES.items():
        path = source / archive
        require(path.is_file(), f"Falta {path}")
        archives[archive] = sha256(path)
        with ZipFile(path) as z:
            for entry in z.infolist():
                if entry.is_dir() or Path(entry.filename).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                    continue
                try:
                    require(entry.file_size <= 25_000_000, "Archivo demasiado grande")
                    raw = z.read(entry)
                    image = decoded(raw)
                    pixels, dhash = image_identity(image)
                    identifier = hashlib.sha256((archive + ":" + entry.filename).encode()).hexdigest()[:20]
                    thumbnail = image.copy()
                    thumbnail.thumbnail((256, 256))
                    thumbnail.save(previews / f"{identifier}.jpg")
                    rows.append({"id": identifier, "archive": archive, "member": entry.filename,
                                 "label": label, "width": image.width, "height": image.height,
                                 "file_sha256": hashlib.sha256(raw).hexdigest(),
                                 "pixel_sha256": pixels, "dhash": f"{dhash:016x}"})
                except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
                    errors.append({"archive": archive, "member": entry.filename, "error": str(exc)})
    group_images(rows)
    labels_by_group = defaultdict(set)
    for row in rows:
        labels_by_group[row["group"]].add(row["label"])
    for row in rows:
        row["label_conflict"] = len(labels_by_group[row["group"]]) > 1
    write_json(out / "audit.json", {"source": str(source), "archives": archives,
        "records": rows, "errors": errors, "grouping": "decoded pixels + dHash distance <= 3",
        "warning": "Sin identidad de animal, estos grupos no certifican independencia por animal o granja."})
    with (out / "review.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "label", "group", "label_conflict", "decision", "animal_id", "notes", "preview"])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in ("id", "label", "group", "label_conflict")} |
                            {"decision": "", "animal_id": "", "notes": "", "preview": f"previews/{row['id']}.jpg"})
    summary = {"total": len(rows), "classes": dict(Counter(r["label"] for r in rows)),
               "unique_files": len({r["file_sha256"] for r in rows}),
               "unique_pixels": len({r["pixel_sha256"] for r in rows}),
               "groups": len(labels_by_group),
               "conflicting_groups": sum(len(v) > 1 for v in labels_by_group.values()), "unreadable": len(errors)}
    write_json(out / "summary.json", summary)
    print(summary)
    print(f"Auditoría lista. Revisa {out / 'review.csv'} o ejecuta bovino.auto_review para usar etiquetas originales.")


def split_groups(rows, seed=42):
    """Une también grupos de un mismo animal ANTES de repartirlos."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(row)
    # Un mismo animal o una foto original con aumentos puede aparecer en
    # distintos grupos visuales (por ejemplo, tras girar 90 grados).
    animal_groups = defaultdict(set)
    for row in rows:
        for field in ("animal_id", "source_image_id"):
            if row.get(field):
                animal_groups[(field, row[field])].add(row["group"])
    parent = {g: g for g in grouped}

    def find(g):
        if parent[g] != g:
            parent[g] = find(parent[g])
        return parent[g]

    for groups in animal_groups.values():
        groups = sorted(groups)
        for g in groups[1:]:
            parent[find(g)] = find(groups[0])
    merged = defaultdict(list)
    for group, items in grouped.items():
        merged[find(group)].extend(items)
    # Estratificación aproximada sin separar animales con varias etiquetas.
    strata = defaultdict(list)
    assignment = {}
    for group, items in merged.items():
        fixed = {r["fixed_split"] for r in items if r.get("fixed_split")}
        require(len(fixed) <= 1, "Un grupo/animal cruza particiones ya fijadas; revisa las fuentes antes de entrenar")
        if fixed:
            for row in items:
                assignment[row["id"]] = next(iter(fixed))
            continue
        # Agrupar por la clase predominante permite animales fotografiados en
        # distintas condiciones sin exigir tres grupos por cada combinación de etiquetas.
        frequencies = Counter(r["label"] for r in items)
        stratum = sorted(frequencies, key=lambda label: (-frequencies[label], label))[0]
        strata[stratum].append(group)
    rng = random.Random(seed)
    for stratum, groups in sorted(strata.items()):
        rng.shuffle(groups)
        require(len(groups) >= 3, f"Menos de 3 grupos independientes para {stratum}; reúne más datos revisados.")
        test_n = max(1, round(len(groups) * .15))
        val_n = max(1, round(len(groups) * .15))
        for i, group in enumerate(groups):
            split = "test" if i < test_n else "val" if i < test_n + val_n else "train"
            for row in merged[group]:
                assignment[row["id"]] = split
    return assignment


def prepare(audit_dir, review_path, out, seed=42):
    audit_dir = Path(audit_dir)
    report = read_json(audit_dir / "audit.json")
    source = Path(report["source"])
    for name, checksum in report["archives"].items():
        require(sha256(source / name) == checksum, f"El ZIP cambió desde la auditoría: {name}")
    with Path(review_path).open(encoding="utf-8-sig", newline="") as f:
        reviews = list(csv.DictReader(f))
    indexed = {r["id"]: r for r in report["records"]}
    require(len({r["id"] for r in reviews}) == len(reviews), "Hay IDs repetidos en la revisión")
    require({r["id"] for r in reviews} == set(indexed), "La revisión debe contener exactamente los IDs de la auditoría")
    require(all(r["decision"].strip().lower() in {"keep", "reject"} for r in reviews),
            "Completa cada decision manualmente o genera el CSV con bovino.auto_review")
    selected = []
    for review in reviews:
        row = indexed[review["id"]]
        require(review["label"] == row["label"] and review["group"] == row["group"],
                "No cambies etiquetas o grupos en el CSV; corrige las fuentes y repite la auditoría")
        if review["decision"].strip().lower() == "keep":
            require(not row["label_conflict"], "Rechaza todos los elementos de grupos con etiquetas contradictorias")
            method = review.get("review_method", "manual")
            require(method in {"manual", "automatic"}, "Método de revisión desconocido")
            selected.append(row | {"animal_id": review.get("animal_id", "").strip(),
                                   "review_method": method,
                                   "review_reason": review.get("review_reason", "visual_review")})
    # No perder IDs de animal al conservar una sola variante del grupo.
    animals = defaultdict(set)
    for row in selected:
        if row["animal_id"]:
            animals[row["group"]].add(row["animal_id"])
    require(all(len(v) <= 1 for v in animals.values()), "Un grupo visual tiene varios IDs de animal; revisa el CSV")
    for row in selected:
        if animals[row["group"]]:
            row["animal_id"] = next(iter(animals[row["group"]]))
    # Conservar una sola imagen por grupo de variantes; preferir mayor resolución.
    unique = {}
    for row in sorted(selected, key=lambda r: (-r["width"] * r["height"], r["id"])):
        unique.setdefault(row["group"], row)
    rows = list(unique.values())
    require({r["label"] for r in rows} == set(LABELS), "Se requieren ejemplos revisados de las cinco clases")
    assignment = split_groups(rows, seed)
    for label in LABELS:
        require({assignment[r["id"]] for r in rows if r["label"] == label} == {"train", "val", "test"},
                f"La partición no cubre las tres divisiones para {label}; hacen falta más grupos")
    out = new_directory(out)
    for split in ("train", "val", "test"):
        for label in LABELS:
            (out / split / label).mkdir(parents=True)
    by_archive = defaultdict(list)
    for row in rows:
        by_archive[row["archive"]].append(row)
    for archive, items in by_archive.items():
        with ZipFile(source / archive) as z:
            for row in items:
                relative = f"{assignment[row['id']]}/{row['label']}/{row['id']}.jpg"
                decoded(z.read(row["member"])).save(out / relative, quality=95)
                row["path"], row["split"] = relative, assignment[row["id"]]
                row["prepared_sha256"] = sha256(out / relative)
    automatic_count = sum(row["review_method"] == "automatic" for row in rows)
    label_review = {
        "automatic_images": automatic_count,
        "manual_images": len(rows) - automatic_count,
        "limitation": "Revisión visual manual; no confirma diagnóstico clínico.",
    }
    if automatic_count:
        label_review["limitation"] = (
            "Incluye etiquetas originales aceptadas automáticamente, sin verificar especie ni diagnóstico.")
    write_json(out / "manifest.json", {"seed": seed, "labels": LABELS, "records": rows,
        "audit_sha256": sha256(audit_dir / "audit.json"), "review_sha256": sha256(review_path),
        "label_review": label_review,
        "independence": "Animal si se informó; grupo visual en el resto. Evaluación interna, no clínica."})
    print(f"Preparadas {len(rows)} imágenes en {out}; {automatic_count} con etiquetas sin verificar visualmente.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--source", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        if args.command == "audit":
            audit(args.source, args.out)
        else:
            prepare(args.audit, args.review, args.out, args.seed)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"No se pudo preparar: {exc}\n")


if __name__ == "__main__":
    main()
