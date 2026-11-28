"""Preparar decisiones automáticas sin inventar ni verificar diagnósticos."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from bovino.common import LABELS, read_json, require, sha256, write_json
from bovino.review import save_reviews

LIMITATION = (
    "Las decisiones automáticas usan las etiquetas originales. No comprueban especie, "
    "dibujos, lesiones ni diagnóstico; las métricas dependen de la calidad de esas etiquetas."
)


def run(audit_dir, out=None, min_side=64):
    """Rellenar pendientes con reglas técnicas, respetando decisiones manuales válidas."""
    audit_dir = Path(audit_dir)
    source_review = audit_dir / "review.csv"
    if out is None:
        out = audit_dir / "automatic-review.csv"
    out = Path(out)
    require(out.suffix.lower() == ".csv", "La salida debe ser un archivo CSV")
    require(isinstance(min_side, int) and min_side >= 1, "El tamaño mínimo debe ser un entero positivo")
    require(out.resolve() != source_review.resolve(), "No sobrescribas la revisión manual")
    require(not out.exists() and not out.with_suffix(".json").exists(), "La salida ya existe; usa otra ruta")

    report = read_json(audit_dir / "audit.json")
    require(report["records"] and "archives" in report
            and all(row.get("label") in LABELS for row in report["records"]),
            "Este modo solo admite la auditoría de clasificación, no anotaciones de lesiones")
    source = Path(report["source"])
    for name, checksum in report["archives"].items():
        require(sha256(source / name) == checksum, "Los ZIP cambiaron; repite la auditoría")
    with source_review.open(encoding="utf-8-sig", newline="") as file:
        reviews = list(csv.DictReader(file))
    indexed = {}
    for row in report["records"]:
        indexed[row["id"]] = row
    require(len(reviews) == len(indexed) and {row["id"] for row in reviews} == set(indexed),
            "El CSV debe contener exactamente los IDs de la auditoría")

    for review in reviews:
        row = indexed[review["id"]]
        require(review["label"] == row["label"] and review["group"] == row["group"],
                "No cambies las etiquetas ni los grupos del CSV")
        decision = review["decision"].strip().lower()
        require(decision in {"", "keep", "reject"}, "Decisión desconocida en el CSV")
        # Primero descartar conflictos: una variante no puede tener dos clases.
        if row["label_conflict"] and decision != "reject":
            review["decision"] = "reject"
            review["review_method"] = "automatic"
            review["review_reason"] = "conflicting_labels"
        elif decision in {"keep", "reject"}:
            review["decision"] = decision
            review["review_method"] = "manual"
            review["review_reason"] = "existing_manual_decision"
        elif min(row["width"], row["height"]) < min_side:
            review["decision"] = "reject"
            review["review_method"] = "automatic"
            review["review_reason"] = "too_small"
        else:
            review["decision"] = "keep"
            review["review_method"] = "automatic"
            review["review_reason"] = "original_label_not_verified"

    summary = {
        "mode": "automatic_original_labels",
        "minimum_side": min_side,
        "audit_sha256": sha256(audit_dir / "audit.json"),
        "manual_review_sha256": sha256(source_review),
        "decisions": dict(Counter(row["decision"] for row in reviews)),
        "reasons": dict(Counter(row["review_reason"] for row in reviews)),
        "excluded_unreadable": len(report["errors"]),
        "limitation": LIMITATION,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    save_reviews(out, reviews)
    summary["generated_review_sha256"] = sha256(out)
    write_json(out.with_suffix(".json"), summary)
    print("Decisiones automáticas:", summary["decisions"])
    print(LIMITATION)
    print("Revisión manual original conservada en:", source_review)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--min-side", type=int, default=64)
    args = parser.parse_args()
    run(args.audit, args.out, args.min_side)


if __name__ == "__main__":
    main()
