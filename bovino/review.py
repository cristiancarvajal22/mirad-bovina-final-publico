"""Visor de revisión humana para Jupyter/Colab; nunca aprueba imágenes por sí solo."""
import csv
from pathlib import Path


def save_reviews(path, rows):
    """Guardar las decisiones completas sin dejar un CSV a medio escribir."""
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


class ReviewSession:
    def __init__(self, audit_dir):
        import ipywidgets as widgets
        from IPython.display import display
        self.root = Path(audit_dir)
        self.path = self.root / "review.csv"
        with self.path.open(encoding="utf-8-sig", newline="") as f:
            self.rows = list(csv.DictReader(f))
        self.index = next((i for i, r in enumerate(self.rows) if r["decision"] not in {"keep", "reject"}), 0)
        self.photo = widgets.Image(format="jpeg")
        self.info = widgets.HTML()
        self.choice = widgets.Dropdown(options=[("Sin revisar", ""), ("Conservar", "keep"), ("Rechazar", "reject")])
        self.animal = widgets.Text(description="Animal ID:", placeholder="Solo si conoces su identidad")
        self.notes = widgets.Text(description="Notas:")
        self.message = widgets.HTML()
        previous, save, following = widgets.Button(description="Anterior"), widgets.Button(description="Guardar y siguiente"), widgets.Button(description="Siguiente pendiente")
        previous.on_click(lambda _: self.show(max(0, self.index-1)))
        following.on_click(lambda _: self.next_pending())
        save.on_click(self.save_current)
        display(widgets.VBox([self.info, self.photo, self.choice, self.animal, self.notes,
                              widgets.HBox([previous, save, following]), self.message]))
        self.show(self.index)

    def show(self, index):
        import html
        self.index = index
        row = self.rows[index]
        completed = sum(r["decision"] in {"keep", "reject"} for r in self.rows)
        details = row.get("label", "lesion_lsd") + " | grupo " + row["group"]
        if "boxes" in row:
            details += " | cajas: " + row["boxes"] + " | caja grande: " + row["large_box"]
        else:
            details += " | conflicto de etiqueta: " + row["label_conflict"]
        self.info.value = f"<b>{index+1}/{len(self.rows)}</b> · {completed} revisadas<br>{html.escape(details)}"
        self.photo.value = (self.root / row["preview"]).read_bytes()
        self.choice.value = row["decision"]
        self.animal.value = row.get("animal_id", "")
        self.notes.value = row.get("notes", "")

    def save_current(self, _=None):
        if self.choice.value not in {"keep", "reject"}:
            self.message.value = "Selecciona conservar o rechazar antes de guardar."
            return
        self.rows[self.index].update(decision=self.choice.value, animal_id=self.animal.value.strip(), notes=self.notes.value)
        save_reviews(self.path, self.rows)
        self.message.value = "Revisión guardada."
        self.next_pending()

    def next_pending(self):
        order = list(range(self.index+1, len(self.rows))) + list(range(self.index+1))
        target = next((i for i in order if self.rows[i]["decision"] not in {"keep", "reject"}), self.index)
        self.show(target)
