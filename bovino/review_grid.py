"""Revisar varias fotografías de clasificación por página en Colab/Jupyter."""
import csv
import html
import io
from pathlib import Path
from zipfile import ZipFile

from bovino.review import save_reviews


class BatchReviewSession:
    def __init__(self, audit_dir, page_size=12, review_file="review.csv"):
        import ipywidgets as widgets
        from IPython.display import display

        if not 1 <= page_size <= 48:
            raise ValueError("Usa entre 1 y 48 fotografías por página")
        self.root = Path(audit_dir)
        self.path = self.root / review_file
        with self.path.open(encoding="utf-8-sig", newline="") as source:
            self.rows = list(csv.DictReader(source))
        if not self.rows or "label" not in self.rows[0]:
            raise ValueError("Este visor requiere una auditoría de clasificación con imágenes")

        self.widgets = widgets
        self.page_size = page_size
        self.controls = []
        self.info = widgets.HTML()
        self.message = widgets.HTML()
        self.enlarged = widgets.VBox()
        self.grid = widgets.GridBox(layout=widgets.Layout(
            grid_template_columns="repeat(auto-fit, minmax(240px, 1fr))",
            grid_gap="12px", width="100%", max_width="1040px"))

        keep = widgets.Button(description="Conservar sin decidir", layout=widgets.Layout(width="190px"))
        reject = widgets.Button(description="Rechazar sin decidir", layout=widgets.Layout(width="190px"))
        keep.on_click(self.keep_undecided)
        reject.on_click(self.reject_undecided)
        previous = widgets.Button(description="Guardar y anterior", layout=widgets.Layout(width="180px"))
        save = widgets.Button(description="Guardar página")
        following = widgets.Button(description="Guardar y siguiente", layout=widgets.Layout(width="180px"))
        previous.on_click(self.previous_page)
        save.on_click(self.save_page)
        following.on_click(self.next_pending)
        navigation = [previous, save, following]
        if "review_method" in self.rows[0]:
            confirm = widgets.Button(description="Confirmar revisión visual", layout=widgets.Layout(width="210px"))
            confirm.on_click(self.confirm_page)
            navigation.append(confirm)
        instructions = widgets.HTML(
            "Revisa las fotos visibles. Los botones de grupo solo marcan las que siguen sin decidir "
            "en esta página; después puedes corregir cada decisión. Pulsa Guardar para registrarlas.")
        display(widgets.VBox([instructions, self.info, widgets.HBox([keep, reject]), self.grid,
                              self.enlarged, widgets.HBox(navigation), self.message]))

        # Continuar en la página de la primera imagen que falta revisar.
        first_pending = 0
        for index, row in enumerate(self.rows):
            if row["decision"] not in {"keep", "reject"}:
                first_pending = index
                break
        self.show_page(first_pending)

    def show_page(self, index):
        widgets = self.widgets
        self.start = index // self.page_size * self.page_size
        end = min(self.start + self.page_size, len(self.rows))
        self.controls = []
        cards = []
        for position in range(self.start, end):
            row = self.rows[position]
            conflict = row["label_conflict"].strip().lower() == "true"
            options = [("Sin decidir", ""), ("Conservar", "keep"), ("Rechazar", "reject")]
            if conflict:
                options = [("Conflicto: revisar y rechazar", ""), ("Rechazar", "reject")]
            choice = widgets.Dropdown(options=options, layout=widgets.Layout(width="100%"))
            if conflict and row["decision"] == "keep":
                choice.value = ""
            else:
                choice.value = row["decision"]
            animal = widgets.Text(value=row.get("animal_id", ""), placeholder="Animal ID si lo conoces",
                                  layout=widgets.Layout(width="100%"))
            notes = widgets.Text(value=row.get("notes", ""), placeholder="Notas opcionales",
                                 layout=widgets.Layout(width="100%"))
            photo = widgets.Image(value=(self.root / row["preview"]).read_bytes(), format="jpeg",
                                  layout=widgets.Layout(width="230px", height="190px", object_fit="contain"))
            title = str(position + 1) + " · " + row["label"] + " · " + row["group"]
            if conflict:
                title = title + " · ETIQUETAS CONTRADICTORIAS"
            enlarge = widgets.Button(description="Ver foto grande")
            enlarge.image_index = position
            enlarge.on_click(self.enlarge)
            card = widgets.VBox([widgets.HTML(html.escape(title)), photo, choice, enlarge, animal, notes],
                                layout=widgets.Layout(border="1px solid #b7c2cb", padding="8px"))
            cards.append(card)
            self.controls.append({"index": position, "choice": choice, "animal": animal, "notes": notes})
        self.grid.children = tuple(cards)
        self.enlarged.children = ()
        self.update_progress()

    def update_progress(self):
        completed = 0
        for row in self.rows:
            if row["decision"] in {"keep", "reject"}:
                completed = completed + 1
        end = self.start + len(self.controls)
        self.info.value = f"<b>Fotos {self.start + 1}–{end} de {len(self.rows)}</b> · {completed} decisiones guardadas"

    def mark_undecided(self, decision):
        # No cambiar rechazos previos ni marcar imágenes fuera de la página.
        for control in self.controls:
            row = self.rows[control["index"]]
            conflict = row["label_conflict"].strip().lower() == "true"
            if control["choice"].value == "":
                if decision == "keep" and conflict:
                    continue
                control["choice"].value = decision
        self.message.value = "Selección lista. Corrige las excepciones y pulsa Guardar."

    def keep_undecided(self, _=None):
        self.mark_undecided("keep")

    def reject_undecided(self, _=None):
        self.mark_undecided("reject")

    def save_page(self, _=None):
        for control in self.controls:
            row = self.rows[control["index"]]
            if "review_method" in row and row["decision"] != control["choice"].value:
                row["review_method"] = "manual"
                row["review_reason"] = "visual_edit"
            row["decision"] = control["choice"].value
            row["animal_id"] = control["animal"].value.strip()
            row["notes"] = control["notes"].value
        save_reviews(self.path, self.rows)
        self.update_progress()
        self.message.value = "Página guardada en " + html.escape(self.path.name) + "."

    def confirm_page(self, _=None):
        # Confirmación explícita para distinguir mirar una página de abrirla.
        for control in self.controls:
            if control["choice"].value in {"keep", "reject"}:
                row = self.rows[control["index"]]
                row["review_method"] = "manual"
                row["review_reason"] = "visual_review"
        self.save_page()

    def previous_page(self, _=None):
        self.save_page()
        self.show_page(max(0, self.start - self.page_size))

    def next_pending(self, _=None):
        self.save_page()
        end = self.start + len(self.controls)
        order = list(range(end, len(self.rows))) + list(range(end))
        for index in order:
            if self.rows[index]["decision"] not in {"keep", "reject"}:
                self.show_page(index)
                return
        self.message.value = "Revisión completa y guardada. Puedes preparar la división del dataset."

    def enlarge(self, button):
        """Leer la fotografía original solo cuando el usuario la solicita."""
        from bovino.common import read_json
        from bovino.data import decoded

        row = self.rows[button.image_index]
        report = read_json(self.root / "audit.json")
        for record in report["records"]:
            if record["id"] == row["id"]:
                with ZipFile(Path(report["source"]) / record["archive"]) as archive:
                    image = decoded(archive.read(record["member"]))
                image.thumbnail((1000, 1000))
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG")
                photo = self.widgets.Image(value=buffer.getvalue(), format="jpeg",
                                           layout=self.widgets.Layout(max_width="100%"))
                self.enlarged.children = (self.widgets.HTML(html.escape(row["label"])), photo)
                return
        raise ValueError("No se encontró la fotografía original en la auditoría")
