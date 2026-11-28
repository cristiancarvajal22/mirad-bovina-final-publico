"""Genera el informe académico a partir de las evidencias del experimento real."""
from pathlib import Path
import json
import csv
import collections
import html
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PILImage
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, PageBreak,
    Image, Table, TableStyle, KeepTogether, Flowable, Preformatted,
)

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "work/runs/experimento_001"
if not RUN.exists():
    RUN = ROOT / "resultados/experimento_001"
TMP = ROOT / "tmp/pdfs/informe"
OUT = ROOT / "output/pdf/Informe_Mirada_Bovina.pdf"
TMP.mkdir(parents=True, exist_ok=True)
OUT.parent.mkdir(parents=True, exist_ok=True)

def read(relative):
    return json.loads((RUN / relative).read_text(encoding="utf-8"))

history = read("classifier/history.json")
evaluation = read("classifier-test/evaluation.json")
det_eval = read("detector-final-test/evaluation.json")
with (RUN / "detector-final/results.csv").open() as f:
    detector_history = list(csv.DictReader(f))

TEAL = "#175c60"
GOLD = "#b27731"
INK = "#24343d"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": INK, "text.color": INK,
                     "axes.edgecolor": "#829396", "savefig.facecolor": "white"})

def charts():
    epochs = [x["epoch"] for x in history]
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.5), layout="constrained")
    for key, label, color in [("train_loss", "Entrenamiento", TEAL), ("val_loss", "Validación", GOLD)]:
        ax[0].plot(epochs, [x[key] for x in history], label=label, color=color, linewidth=2)
    for key, label, color in [("train_accuracy", "Entrenamiento", TEAL), ("val_accuracy", "Validación", GOLD)]:
        ax[1].plot(epochs, [100*x[key] for x in history], label=label, color=color, linewidth=2)
    ax[0].set_ylabel("Entropía cruzada")
    ax[1].set_ylabel("Exactitud (%)")
    ax[1].set_ylim(75, 101)
    for a in ax:
        a.axvline(10.5, color="#8b9799", linestyle=":", linewidth=1.2, label="Inicio del ajuste fino")
        a.axvline(13, color=TEAL, linestyle="--", alpha=.5, linewidth=1)
        a.set_xlabel("Época")
        a.set_xticks([1, 5, 10, 13, 17, 21])
        a.grid(alpha=.15)
    ax[0].legend(frameon=False, fontsize=8)
    fig.savefig(TMP / "clasificador-curvas.png", dpi=200)
    plt.close(fig)

    matrix = np.asarray(evaluation["confusion_matrix"])
    labels = ["Piel sana", "Piel con LSD", "No válido", "Ojo rosado", "Ojo sano"]
    fig, ax = plt.subplots(figsize=(7.6, 5.35), layout="constrained")
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=110)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=13,
                    color="white" if matrix[i, j] > 60 else INK)
    ax.set_xticks(range(5), labels, fontsize=10)
    ax.set_yticks(range(5), labels, fontsize=10)
    ax.set_xlabel("Clase predicha", labelpad=10)
    ax.set_ylabel("Etiqueta de referencia", labelpad=10)
    fig.colorbar(im, ax=ax, fraction=.035, pad=.04, label="Fotografías")
    fig.savefig(TMP / "matriz.png", dpi=200)
    plt.close(fig)

    epochs = [int(x["epoch"]) for x in detector_history]
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.6), layout="constrained")
    for key, label, color in [("train/box_loss", "Localización (box)", TEAL),
                              ("train/cls_loss", "Clasificación (cls)", GOLD),
                              ("train/dfl_loss", "Distribución (DFL)", "#6b7c92")]:
        ax[0].plot(epochs, [float(x[key]) for x in detector_history], label=label, color=color, linewidth=1.5)
    for key, label, color in [("metrics/mAP50(B)", "mAP@0,50", TEAL),
                              ("metrics/mAP50-95(B)", "mAP@0,50:0,95", GOLD)]:
        ax[1].plot(epochs, [float(x[key]) for x in detector_history], label=label, color=color, linewidth=1.7)
    ax[0].set_ylabel("Pérdida de entrenamiento")
    ax[1].set_ylabel("mAP de validación (0 a 1)")
    ax[1].set_ylim(0, .14)
    for a in ax:
        a.axvline(31, color="#758488", linestyle="--", linewidth=1)
        a.set_xlabel("Época")
        a.set_xticks([1, 10, 20, 31, 40, 51])
        a.grid(alpha=.15)
        a.legend(frameon=False, fontsize=8)
    fig.savefig(TMP / "detector-curvas.png", dpi=200)
    plt.close(fig)

    # Coordenadas de la misma demostración cuantitativa que usa la presentación.
    deck = (ROOT / "presentacion/datos.js").read_text(encoding="utf-8")
    block = deck.split("localizacion:", 1)[1].split("clasificador:", 1)[0]
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 4.1), layout="constrained")
    for ax, key, label in zip(axes, ("completa", "zonas"), ("Foto completa", "Foto completa y recortes")):
        region = block.split(key + ":", 1)[1].split("\n    ],", 1)[0]
        boxes = re.findall(r"\[\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+),?\s*\]", region)
        assert len(boxes) == (2 if key == "completa" else 5)
        for x1, y1, x2, y2 in [tuple(map(float, b)) for b in boxes]:
            ax.add_patch(plt.Rectangle((x1, y1), x2-x1, y2-y1, fill=False, linewidth=2, edgecolor=TEAL))
        ax.set(xlim=(0, 640), ylim=(640, 0), aspect="equal", title=f"{label} ({len(boxes)} cajas)")
        ax.set_xticks(range(0, 641, 160))
        ax.set_yticks(range(0, 641, 160))
        ax.set_xlabel("Coordenada horizontal (px)")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Coordenada vertical (px)")
    fig.savefig(TMP / "predicciones-validacion.png", dpi=200)
    plt.close(fig)


charts()

for name, file in [("TimesU", "times.ttf"), ("TimesU-Bold", "timesbd.ttf"),
                   ("TimesU-Italic", "timesi.ttf"), ("TimesU-BoldItalic", "timesbi.ttf")]:
    pdfmetrics.registerFont(TTFont(name, "C:/Windows/Fonts/" + file))
pdfmetrics.registerFontFamily("TimesU", normal="TimesU", bold="TimesU-Bold",
                              italic="TimesU-Italic", boldItalic="TimesU-BoldItalic")
W, H = A4
LEFT, RIGHT = 58, 58
CW = W - LEFT - RIGHT
styles = {
    "body": ParagraphStyle("body", fontName="TimesU", fontSize=11, leading=15.3,
                           alignment=TA_JUSTIFY, spaceAfter=8.5, textColor=colors.HexColor(INK)),
    "h1": ParagraphStyle("h1", fontName="TimesU-Bold", fontSize=19, leading=23,
                         spaceAfter=15, textColor=colors.HexColor(TEAL)),
    "h2": ParagraphStyle("h2", fontName="TimesU-Bold", fontSize=12.2, leading=16,
                         spaceBefore=8, spaceAfter=7, textColor=colors.HexColor(TEAL), keepWithNext=True),
    "small": ParagraphStyle("small", fontName="TimesU", fontSize=9.2, leading=12,
                            spaceAfter=7, textColor=colors.HexColor(INK)),
    "caption": ParagraphStyle("caption", fontName="TimesU-Italic", fontSize=9.3, leading=12.5,
                              spaceBefore=7, spaceAfter=11, textColor=colors.HexColor(INK)),
    "table": ParagraphStyle("table", fontName="TimesU", fontSize=9.6, leading=12.5),
    "th": ParagraphStyle("th", fontName="TimesU-Bold", fontSize=9.5, leading=12,
                         textColor=colors.white),
    "reference": ParagraphStyle("reference", fontName="TimesU", fontSize=10.2, leading=14,
                                leftIndent=15, firstLineIndent=-15, spaceAfter=12,
                                wordWrap="LTR", textColor=colors.HexColor(INK)),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=8.8, leading=12,
                           leftIndent=10, rightIndent=10, backColor=colors.HexColor("#f0f4f3"),
                           borderPadding=10, spaceBefore=7, spaceAfter=14),
}

story = []
page_names = {}
page_number = 0

def p(text, style="body"):
    return Paragraph(text, styles[style])

def add(text, style="body"):
    story.append(p(text, style))

def head(text):
    add(text, "h2")

def page(title):
    global page_number
    if story:
        story.append(PageBreak())
    page_number += 1
    title = title.replace(" (continuación)", "")
    page_names[page_number] = title
    if title != "Portada":
        add(title, "h1")

def table(headers, rows, widths=None):
    contents = [[p(x, "th") for x in headers]]
    contents += [[p(str(x), "table") for x in row] for row in rows]
    t = Table(contents, colWidths=widths or [CW/len(headers)]*len(headers), repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor(TEAL)),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f0f5f4")]),
        ("LINEBELOW", (0,-1), (-1,-1), .6, colors.HexColor("#aabdbd")),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("TOPPADDING", (0,0), (-1,-1), 7),
        ("BOTTOMPADDING", (0,0), (-1,-1), 7),
        ("LEFTPADDING", (0,0), (-1,-1), 8),
        ("RIGHTPADDING", (0,0), (-1,-1), 8),
    ]))
    story.append(t)
    story.append(Spacer(1, 5))

def fig(file, width=CW):
    im = PILImage.open(TMP / file)
    story.append(Image(str(TMP / file), width=width, height=width*im.height/im.width, hAlign="CENTER"))

def caption(text):
    add(text, "caption")

class Pipeline(Flowable):
    def __init__(self):
        super().__init__()
        self.width = CW
        self.height = 147
    def draw(self):
        c = self.canv
        c.setStrokeColor(colors.HexColor("#c2d2d0"))
        def box(x,y,w,h,title,sub):
            c.setFillColor(colors.HexColor("#edf4f2"))
            c.roundRect(x,y,w,h,6,stroke=1,fill=1)
            c.setFillColor(colors.HexColor(TEAL));c.setFont("TimesU-Bold",11)
            c.drawCentredString(x+w/2,y+h-18,title)
            c.setFillColor(colors.HexColor(INK));c.setFont("TimesU",9.5)
            c.drawCentredString(x+w/2,y+11,sub)
        box(0,90,125,47,"Fotografía", "Cámara o galería")
        box(164,90,145,47,"Clasificador", "Cinco clases / 224 x 224")
        box(348,90,131,47,"Resultado ocular", "Clase o incertidumbre")
        box(164,6,145,47,"Detector de piel", "Cajas / 640 x 640")
        box(348,6,131,47,"Resultado cutáneo", "Clase y cajas locales")
        def arrow(x1,y1,x2,y2):
            c.setStrokeColor(colors.HexColor(TEAL));c.setLineWidth(1)
            c.line(x1,y1,x2,y2)
            if y1==y2:
                c.line(x2,y2,x2-5,y2+3);c.line(x2,y2,x2-5,y2-3)
            else:
                c.line(x2,y2,x2-3,y2+5);c.line(x2,y2,x2+3,y2+5)
        arrow(125,113,164,113);arrow(309,113,348,113)
        arrow(236,90,236,53);arrow(309,29,348,29)
        c.setFont("TimesU-Italic",9);c.setFillColor(colors.HexColor(INK))
        c.drawString(246,68,"Modo piel")

# 1. Portada: informe universitario, sin elementos editoriales de la revista.
page("Portada")
story.append(Spacer(1, 32))
cover = ParagraphStyle("cover", fontName="TimesU-Bold", fontSize=18, leading=24,
                       alignment=TA_CENTER, textColor=colors.HexColor(TEAL))
story.append(Paragraph("UNIVERSIDAD CATÓLICA BOLIVIANA", cover))
story.append(Spacer(1, 8))
story.append(Paragraph("Materia: Inteligencia Artificial", ParagraphStyle("course", parent=styles["body"], alignment=TA_CENTER, fontSize=13)))
story.append(Spacer(1, 87))
story.append(Paragraph("MIRADA BOVINA", ParagraphStyle("title", parent=cover, fontSize=28, leading=34)))
story.append(Spacer(1, 18))
story.append(Paragraph("Clasificación de imágenes de ojo rosado y piel con LSD, y localización de lesiones mediante redes neuronales para Android sin conexión", ParagraphStyle("subtitle", parent=cover, fontSize=18, leading=25, textColor=colors.HexColor(INK))))
story.append(Spacer(1, 29))
story.append(Paragraph("Informe de desarrollo y evaluación experimental", ParagraphStyle("type", parent=styles["body"], alignment=TA_CENTER, fontSize=13)))
story.append(Spacer(1, 73))
story.append(Paragraph("<b>Autor</b><br/>Cristian Alejandro Carvajal Luna Orozco", ParagraphStyle("author", parent=styles["body"], alignment=TA_CENTER, fontSize=13, leading=20)))
story.append(Spacer(1, 32))
story.append(Paragraph("28 de noviembre de 2026", ParagraphStyle("date", parent=styles["body"], alignment=TA_CENTER, fontSize=12)))

# 2. Resúmenes.
page("Resumen")
add("Se desarrolló Mirada Bovina, un prototipo académico de visión artificial que analiza fotografías de ojos y piel de bovinos y presenta resultados en una aplicación Android diseñada para funcionar sin internet. Se empleó transferencia de aprendizaje con MobileNetV3 Small para cinco clases y YOLO11n para localizar lesiones cutáneas mediante cajas delimitadoras. El conjunto de clasificación reunió 2.750 imágenes, distribuidas en 1.924 de entrenamiento, 413 de validación y 413 de prueba. El detector utilizó 125 imágenes y 1.659 cajas, con particiones de 86, 16 y 23 imágenes, respectivamente. La separación se realizó por grupos de imágenes relacionadas para reducir la presencia de duplicados entre particiones.")
add("El entrenamiento incluyó propagación hacia adelante, retropropagación, optimización AdamW, normalización, aumentos de datos y parada temprana. El clasificador alcanzó una exactitud interna de 91,28 % y un F1 macro de 0,8958. El detector obtuvo mAP@0,50 de 0,0653 y mAP@0,50:0,95 de 0,0177 en prueba. Ambos modelos se exportaron a LiteRT y se incorporaron a un APK sin permiso de internet. La evaluación acredita el entrenamiento y la integración técnica del prototipo; la calidad de las etiquetas, el tamaño del conjunto de detección y la ausencia de validación clínica y de prueba en un teléfono físico limitan su uso como herramienta diagnóstica.")
add("<b>Palabras clave:</b> visión artificial; bovinos; transferencia de aprendizaje; ojo rosado; dermatosis nodular contagiosa; detección de objetos; Android.", "small")
head("Abstract")
add("Mirada Bovina is an academic computer vision prototype that processes cattle eye and skin photographs in an Android application designed for offline use. Transfer learning was applied to MobileNetV3 Small for five-class image classification and YOLO11n for skin lesion localization with bounding boxes. The classification dataset contained 2,750 images, split into 1,924 training, 413 validation and 413 test images. The detection dataset contained 125 images and 1,659 boxes, with 86, 16 and 23 images in the corresponding partitions. Related images were grouped before splitting to reduce duplicate leakage.")
add("Training included forward propagation, backpropagation, AdamW, normalization, data augmentation and early stopping. Internal test accuracy was 91.28% for the classifier, with a macro F1 score of 0.8958. Detection test mAP@0.50 was 0.0653 and mAP@0.50:0.95 was 0.0177. The models were exported to LiteRT and embedded in an APK without internet permission. These results document model training and technical integration. Label uncertainty, limited detection data, and the absence of clinical validation or physical-device testing constrain diagnostic use.")
add("<b>Keywords:</b> computer vision; cattle; transfer learning; pinkeye; lumpy skin disease; object detection; Android.", "small")

# 3. Introducción.
page("1. Introducción")
add("La evaluación visual de un animal puede aportar información inicial sobre alteraciones oculares y cutáneas. El ojo rosado, asociado a la queratoconjuntivitis infecciosa bovina, afecta estructuras del ojo; la dermatosis nodular contagiosa, conocida por las siglas inglesas LSD, puede producir nódulos en la piel. Son problemas diferentes y una fotografía aislada no establece por sí sola su causa. La información veterinaria de referencia describe sus manifestaciones y la necesidad de una evaluación diagnóstica adecuada (Sheppard, 2024; WOAH, s. f.).")
add("En este contexto, el proyecto aborda un problema de inteligencia artificial: aprender patrones visuales a partir de ejemplos etiquetados y ejecutar la inferencia directamente en un celular. El requisito de operar sin conexión evita depender de un servidor durante el análisis. El entrenamiento se realiza previamente en un entorno con GPU; el teléfono utiliza los parámetros ya aprendidos para procesar fotografías nuevas.")
head("1.1. Planteamiento del problema")
add("Una red que clasifica una imagen completa puede indicar una categoría, pero no muestra necesariamente en qué región aparece una lesión. Por ello se plantearon dos tareas complementarias: clasificar fotografías de ojo y piel, y localizar lesiones compatibles con las anotaciones de LSD. La segunda tarea requiere cajas delimitadoras de lesiones individuales; una caja alrededor del animal completo no satisface ese objetivo.")
head("1.2. Objetivo general y objetivos específicos")
add("<b>Objetivo general.</b> Desarrollar y evaluar un prototipo Android de análisis fotográfico de alteraciones oculares y cutáneas de bovinos, mediante redes neuronales entrenadas con transferencia de aprendizaje y ejecutadas localmente.")
add("Los objetivos específicos fueron organizar y auditar los datos; separar entrenamiento, validación y prueba; entrenar un clasificador y un detector con evidencias de actualización de pesos; aplicar normalización y mecanismos de regularización; evaluar cada tarea con métricas apropiadas; y exportar los modelos para integrarlos en una aplicación móvil.")
head("1.3. Alcance")
add("El alcance es un prototipo académico con evaluación interna. Las categorías de los datos se conservan como etiquetas de aprendizaje; no constituyen confirmaciones clínicas de enfermedad. El informe diferencia los resultados medidos, las comprobaciones del software y las verificaciones que todavía requieren trabajo de campo.")

# 4. Datos.
page("2. Metodología")
head("2.1. Diseño del trabajo y procedencia de las imágenes")
add("Se realizó un desarrollo experimental supervisado con dos conjuntos de datos relacionados con tareas distintas. Las fotografías de clasificación fueron proporcionadas en cinco archivos ZIP: PielSana, PielConLSD, NoValida, OjoRosado y OjoSano. Se normalizó el nombre de la categoría de descarte a <i>NoValido</i>. No se contó con un protocolo documentado de captura propio, parámetros de cámara estandarizados ni identificación completa de los animales y establecimientos de origen.")
add("La auditoría inicial encontró 3.251 imágenes legibles, 2.874 contenidos de píxeles únicos y 2.755 grupos visuales. Se identificaron cinco grupos con etiquetas en conflicto. Se aplicaron filtros para descartar conflictos y archivos con lado mínimo inferior a 64 píxeles. El conjunto utilizado finalmente por el clasificador contiene 2.750 imágenes. Estas cantidades describen etapas distintas de la auditoría y no deben interpretarse como fotografías nuevas capturadas durante el proyecto.")
head("2.2. Etiquetas y revisión del conjunto de clasificación")
add("El manifiesto del experimento registra 2.749 imágenes con aceptación automática de su etiqueta original y una con revisión manual. La aceptación automática comprueba reglas del archivo y su coherencia con el conjunto; no verifica especie ni diagnóstico. Además, se inspeccionó visualmente una muestra de 120 grupos, 24 por clase, para detectar problemas de contenido. Se encontraron ejemplos ambiguos y posibles animales de otras especies entre imágenes etiquetadas como ojo sano. No todos esos hallazgos se incorporaron a una nueva versión del entrenamiento.")
add("Por esta razón, la evaluación mide concordancia con las etiquetas disponibles. Se evitó afirmar que todo el conjunto fue validado por un especialista o que representa únicamente casos clínicos confirmados. La categoría NoValido ayuda a rechazar contenido ajeno a las clases de interés, pero no garantiza la detección de cualquier imagen desconocida.")
head("2.3. Datos para localizar lesiones")
add("Se utilizó la versión 1 de <i>LSD Nodule Detection</i>, publicada en Roboflow Universe. La fuente declara licencia CC BY 4.0. La descarga incluyó 618 imágenes derivadas de 254 familias originales, con transformaciones y aumentos ya aplicados por el proveedor. Se revisaron la sintaxis de los archivos YOLO, las coordenadas normalizadas y la correspondencia entre fotos y anotaciones. No se detectaron errores de formato en esa auditoría.")
add("La selección visual excluyó ejemplos ambiguos, montajes y cajas regionales o incompletas que no representaban adecuadamente lesiones individuales. La revisión y agrupación redujeron el conjunto final a 125 imágenes y 1.659 cajas. Incluye 75 imágenes con lesiones anotadas y 50 negativas sin cajas; una negativa procede de una fotografía de piel sana seleccionada manualmente del conjunto de clasificación. Las fotografías externas mantienen su procedencia; no se presentan como capturas del autor.")

# 5. División y sistema.
page("2. Metodología (continuación)")
head("2.4. División de entrenamiento, validación y prueba")
add("La división se efectuó con semilla 42 y una proporción objetivo aproximada de 70/15/15. Antes de asignar particiones se agruparon duplicados exactos y similitudes visuales mediante hashes de píxeles y hash de diferencias, con distancia de Hamming hasta 3. En detección también se consideraron variantes de orientación y familias visuales revisadas. Cuando existían identificadores de imagen de origen o animal se combinaron en el agrupamiento; su disponibilidad no fue completa.")
add("Se conservaron los grupos juntos para reducir filtraciones por fotografías repetidas o aumentadas. En imágenes compartidas entre tareas se conservaron asignaciones compatibles. La independencia por animal o finca no puede certificarse solo con similitud visual. El tamaño de los grupos produce proporciones finales que no son exactamente 70/15/15.")
table(["Clase del clasificador", "Entrena", "Valida", "Prueba", "Total"], [
    ["Piel sana",506,109,109,724], ["Piel con LSD",187,40,40,267],
    ["No válido",450,97,97,644], ["Ojo rosado",401,86,86,573],
    ["Ojo sano",380,81,81,542], ["Total",1924,413,413,2750]], [191,72,72,72,72])
caption("Tabla 1. Partición real del clasificador. Fuente: classification-manifest.json del experimento 001.")
table(["Detector", "Entrena", "Valida", "Prueba", "Total"], [
    ["Imágenes",86,16,23,125], ["Con lesiones",52,10,13,75],
    ["Sin cajas",34,6,10,50], ["Cajas",1192,168,299,1659]], [191,72,72,72,72])
caption("Tabla 2. Partición real del detector. Las imágenes sin cajas aportan ejemplos negativos, no lesiones adicionales.")
add("Entrenamiento actualiza los pesos; validación permite elegirlos y detener el aprendizaje; prueba estima el desempeño del modelo seleccionado. Se utilizó una separación fija por grupos (<i>hold-out</i>). No se implementó ni ejecutó validación cruzada de k particiones (<i>k-fold cross-validation</i>).", "small")

# 6. Redes y preparación.
page("2. Metodología (continuación)")
head("2.5. Arquitectura general de la solución")
story.append(Pipeline())
caption("Figura 1. Flujo conceptual de inferencia local. La aplicación utiliza el modo seleccionado y las reglas de coherencia para presentar el resultado. Fuente: elaboración a partir del código del proyecto.")
add("La solución separa el aprendizaje del uso de los modelos. En Python se preparan las imágenes, se calculan gradientes y se guardan pesos; en Android se ejecuta únicamente la inferencia. Los dos modelos tienen entradas y salidas diferentes y se conectan mediante reglas explícitas, de modo que una etiqueta global y una caja de lesión no se confundan con la misma medida.")
head("2.6. Arquitecturas y transferencia de aprendizaje")
add("Para clasificar se utilizó MobileNetV3 Small con pesos iniciales de ImageNet. Se reemplazó la última capa por una salida de cinco categorías. La elección se relaciona con la orientación de esta familia de redes hacia dispositivos móviles (Howard et al., 2019). Primero se entrenó la salida con la base congelada y luego se habilitó el ajuste fino de la red. De esta manera se reutilizaron características visuales generales, pero también se actualizaron parámetros con los datos del proyecto.")
add("Para localizar lesiones se utilizó YOLO11n, inicializado con pesos generales de COCO, y se entrenó para una clase: <i>lesion_lsd</i>. El detector predice cajas y puntuaciones; no segmenta cada píxel ni estima el porcentaje de superficie afectada. La implementación utiliza el entrenador de Ultralytics y registra evidencias del proceso de aprendizaje (Ultralytics, s. f.-a).")
add("Las cinco salidas del clasificador son mutuamente excluyentes en su entrenamiento: PielSana, PielConLSD, NoValido, OjoRosado y OjoSano. El detector se especializa en regiones cutáneas y no se usa para localizar alteraciones del ojo. Una fotografía con varias zonas de interés no equivale a un conjunto de observaciones clínicas independientes: el sistema analiza la entrada según el modo elegido.")
page("2. Metodología (continuación)")
head("2.7. Preprocesamiento, normalización y aumentos")
add("Las imágenes de clasificación se convierten a RGB y se redimensionan a 224 x 224 píxeles. Los valores se llevan de 0-255 a 0-1 y luego se normalizan por canal con la media [0,485; 0,456; 0,406] y desviación [0,229; 0,224; 0,225]. La operación es <i>x normalizado = (x/255 - media) / desviación</i>. Son constantes del preentrenamiento de ImageNet y también se aplican durante la inferencia móvil.")
add("En el clasificador se emplearon inversión horizontal aleatoria, rotación de hasta 8 grados y variaciones moderadas de brillo, contraste y saturación, únicamente durante el entrenamiento. En el detector se conservaron las proporciones mediante <i>letterbox</i> a 640 x 640, con relleno de valor 114 y escala 0-1. Sus aumentos incluyeron inversión horizontal, rotación, escala y cambios HSV; mosaic y mixup se desactivaron. Las capas BatchNorm de la arquitectura son diferentes de la normalización de píxeles; con la base congelada se mantuvieron sus estadísticas sin actualizar.")
table(["Parámetro", "Clasificador", "Detector"], [
    ["Entrada RGB", "224 x 224", "640 x 640"],
    ["Batch size", "32 imágenes", "16 imágenes"],
    ["Optimizador", "AdamW", "AdamW"],
    ["Tasa de aprendizaje", "0,001 salida; 0,0001 ajuste fino", "0,001 inicial"],
    ["Weight decay", "0,0001", "0,0005"],
    ["Máximo de épocas", "10 + 30", "100"],
    ["Paciencia", "8 épocas", "20 épocas"]], [139,170,170])
caption("Tabla 3. Configuración registrada en configs/training.json. Batch size indica cuántas imágenes se procesan juntas antes de una actualización; el último lote puede ser menor.")

# 7. Entrenamiento.
page("2. Metodología (continuación)")
head("2.8. Forward, backpropagation y actualización de pesos")
add("En cada lote del clasificador se ejecuta el <i>forward</i> para obtener las puntuaciones de clase. La entropía cruzada compara esas puntuaciones con las etiquetas. Luego <i>backpropagation</i> calcula las derivadas del error respecto a los parámetros entrenables y AdamW aplica la actualización. PyTorch construye el grafo de diferenciación automáticamente; llamar a <i>backward()</i> no equivale a omitir la retropropagación (PyTorch Contributors, s. f.). El núcleo del procedimiento es:")
story.append(Preformatted("optimizer.zero_grad(set_to_none=True)\npredictions = model(images)           # forward\nloss = loss_fn(predictions, targets)  # error\nloss.backward()                      # backpropagation\noptimizer.step()                     # actualizar pesos", styles["code"]))
add("El código se encuentra en <b>bovino/train_classifier.py</b>, función <i>learning_step</i>. Se guardan norma del gradiente y magnitud del cambio de un parámetro en el primer lote de cada época. En el detector estas operaciones se realizan dentro del entrenador de Ultralytics; <b>bovino/detector_evidence.py</b> incorpora el registro de evidencias. Se conservaron 51 registros y una copia del código del entrenador utilizado. El primer cambio muestreado fue cero durante el calentamiento; los otros 50 fueron positivos. Un registro muestreado no resume todos los lotes de una época.")
head("2.9. Regularización y control del aprendizaje")
add("Se aplicó decaimiento de pesos desacoplado mediante AdamW, mecanismo distinto de agregar simplemente una penalización L2 a Adam (Loshchilov y Hutter, 2019). El clasificador incorporó dropout de 0,2 en su cabeza, que desactiva aleatoriamente unidades durante el entrenamiento (Srivastava et al., 2014). Los aumentos, la congelación inicial de la base y la selección por validación completaron las medidas para controlar el aprendizaje. No se realizó un estudio de ablación que permita atribuir una mejora concreta a cada medida.")
add("Para compensar el desequilibrio de clases se ponderó la entropía cruzada de entrenamiento por frecuencia inversa. La validación utilizó entropía cruzada sin ponderar y sin aumentos aleatorios. Por tanto, las dos pérdidas no se calculan bajo condiciones idénticas.")
head("2.10. Parada temprana utilizada")
add("Se utilizó <b>early stopping por paciencia sobre validación</b>. En el clasificador se guarda el modelo cuando disminuye estrictamente la pérdida de validación; después de ocho épocas sin mejora se detiene la etapa. La mejor época fue la 13 y el entrenamiento terminó en la 21. El contador se reinicia al cambiar de etapa y al mejorar; se restaura el mejor checkpoint. En YOLO se monitorea el criterio de desempeño de validación (<i>fitness</i>) del framework, con paciencia 20: mejor época 31 y detención en 51 (Ultralytics, s. f.-b). El conjunto de prueba no se emplea como criterio de parada.")
add("El entorno de ejecución utilizó una GPU Tesla T4 de Colab, PyTorch 2.14.0+cu130 y Ultralytics 8.4.220 para el detector. Se conservaron configuraciones, pesos e historiales del experimento ejecutado.", "small")

# 8. Evaluación e integración.
page("2. Metodología (continuación)")
head("2.11. Métricas y protocolo de evaluación")
add("Se evaluaron los checkpoints seleccionados por validación en las particiones de prueba. Para clasificación se obtuvieron exactitud, precisión, recall, F1 por clase, F1 macro y matriz de confusión. La exactitud es la fracción de etiquetas acertadas. El F1 combina precisión y recall; su promedio macro asigna la misma importancia a cada clase. Se utilizó la clase de mayor puntuación del clasificador, por lo que esta evaluación no mide toda la lógica de selección de modo de la aplicación.")
add("En detección se midieron precisión, recall, mAP@0,50 y mAP@0,50:0,95. La intersección sobre unión (IoU) compara el solapamiento de una caja predicha y una anotada. La AP resume la curva precisión-recall; la mAP a IoU 0,50 evalúa un umbral de solapamiento y la segunda métrica promedia umbrales de 0,50 a 0,95. Con una sola clase, el promedio entre clases coincide con la AP de lesiones. Estas métricas no son equivalentes a la exactitud de clasificación ni a la proporción de animales diagnosticados.")
head("2.12. Exportación y comprobación de equivalencia")
add("Los modelos se exportaron en precisión FP32 al formato LiteRT mediante litert_torch. El clasificador utiliza tensores [1, 3, 224, 224] y produce cinco logits. El detector recibe [1, 3, 640, 640] y genera [1, 5, 8400]: coordenadas de cajas y puntuaciones de lesión. En el teléfono se aplican filtrado por confianza, supresión de cajas solapadas (NMS) y transformación de coordenadas a la fotografía original.")
add("Se compararon salidas de PyTorch y LiteRT con entradas de control y fotografías reales de validación. La condición fue <i>allclose</i> con tolerancia absoluta 0,001 y relativa 0,001. Esta verificación detecta discrepancias de conversión; no reemplaza la evaluación con etiquetas ni garantiza que la predicción sea correcta. LiteRT proporciona ejecución local de modelos en Android (Google, s. f.).")
head("2.13. Aplicación Android y reglas de uso")
add("La interfaz se desarrolló en Kotlin y Jetpack Compose. Permite tomar o seleccionar una fotografía y elegir el modo ocular o cutáneo. Se corrige la orientación EXIF, se aplica el preprocesamiento correspondiente y se ejecutan los modelos mediante CPU con dos hilos. Los archivos del modelo están incorporados en los recursos de la aplicación y el manifiesto no solicita permiso INTERNET.")
add("En la versión 0.1.2 se presenta la clase de mayor puntuación: Piel con LSD, Piel sana, Imagen no válida, Ojo sano u Ojo rosado. Una predicción de otra zona se presenta como imagen no válida. Se retiraron porcentajes, conteos y mensajes de incertidumbre de la pantalla. La categoría del clasificador se conserva aunque el detector no produzca cajas; las dos tareas se evalúan por separado. El detector utiliza confianza 0,25, NMS con IoU 0,45 y un límite de 100 cajas.")
add("La localización móvil analiza la fotografía completa y cuatro recortes solapados del 65 % de su ancho y alto. Cada recorte se procesa a 640 x 640; las cajas se trasladan a las coordenadas originales y se fusionan para retirar duplicados. En fotos con lado menor de 320 píxeles se usa solo la imagen completa. Esta estrategia amplía el detalle que recibe el detector sin modificar sus pesos.")

# 9. Clasificador.
page("3. Resultados y discusión")
head("3.1. Aprendizaje del clasificador")
add("El clasificador completó diez épocas de entrenamiento de la salida y once de ajuste fino. La mejor pérdida de validación fue 0,2668 en la época 13. La exactitud de validación en ese punto fue 91,53 %. Después de ocho épocas sin reducir esa pérdida, se detuvo el proceso y se recuperaron los pesos seleccionados. Las curvas muestran aprendizaje efectivo y una mejora que se estabiliza durante el ajuste fino.")
fig("clasificador-curvas.png")
caption("Figura 2. Evolución real de pérdida y exactitud. La línea punteada marca el comienzo del ajuste fino y la discontinua la época 13. Las pérdidas de entrenamiento y validación difieren en ponderación y aumentos. Fuente: classifier/history.json.")
head("3.2. Evaluación interna de clasificación")
add("En 413 fotografías de prueba se obtuvieron 377 aciertos y 36 errores: exactitud de <b>91,28 %</b>, F1 macro de <b>0,8958</b> y F1 ponderado de <b>0,9143</b>. Los valores por clase se muestran en la tabla 4. El menor F1 corresponde a piel con LSD, que también es la categoría menos representada en este conjunto.")
rows=[]
for label, display in [("PielSana","Piel sana"),("PielConLSD","Piel con LSD"),("NoValido","No válido"),("OjoRosado","Ojo rosado"),("OjoSano","Ojo sano")]:
    m=evaluation["metrics"][label]
    rows.append([display, f'{m["precision"]:.4f}'.replace('.',','), f'{m["recall"]:.4f}'.replace('.',','), f'{m["f1-score"]:.4f}'.replace('.',','), int(m['support'])])
table(["Clase", "Precisión", "Recall", "F1", "n"], rows, [163,83,83,83,67])
caption("Tabla 4. Resultados de clasificación por clase en prueba. n es el número de imágenes con esa etiqueta de referencia. Fuente: classifier-test/evaluation.json.")
add("El 91,28 % expresa concordancia con las cinco etiquetas internas disponibles. No mide sensibilidad clínica a nivel de animal ni el comportamiento conjunto de ambos modelos dentro de la aplicación. La revisión mayoritariamente automática de etiquetas debe tenerse presente al interpretar este resultado.")

# 10. Errores.
page("3. Resultados y discusión (continuación)")
head("3.3. Matriz de confusión y tipos de error")
fig("matriz.png", width=CW-10)
caption("Figura 3. Matriz de confusión de las 413 imágenes de prueba. Las filas son las etiquetas de referencia y las columnas las predicciones. Los valores son conteos, no porcentajes. Fuente: classifier-test/evaluation.json.")
add("La principal confusión se produjo entre las categorías cutáneas. Quince imágenes etiquetadas como piel sana se clasificaron como piel con LSD y siete imágenes etiquetadas como piel con LSD se clasificaron como piel sana. En esta última categoría se acertaron 32 de 40 casos y ocho se asignaron a otras clases. La precisión de 0,6667 indica que una parte relevante de las predicciones de LSD no coincide con las etiquetas del conjunto.")
add("Para ojo rosado se clasificaron correctamente 80 de 86 imágenes; las seis restantes se asignaron a ojo sano. Ojo sano presentó un error de 81 imágenes. NoValido alcanzó 93 aciertos de 97, aunque ese desempeño no permite asumir rechazo universal de fotografías ajenas al problema. Se requiere un conjunto externo con contenido diverso para evaluar ese comportamiento.")
add("El desequilibrio entre 267 imágenes de piel con LSD y 724 de piel sana ayuda a contextualizar la dificultad de esa tarea, pero no demuestra por sí solo la causa de los errores. Fondo, encuadre, especie, iluminación y calidad de las etiquetas pueden introducir patrones ajenos a la lesión. Para distinguir estas explicaciones sería necesario revisar sistemáticamente las predicciones y recopilar casos de procedencia conocida.")

# 11. Detector.
page("3. Resultados y discusión (continuación)")
head("3.4. Entrenamiento y evaluación del detector")
add("YOLO11n completó 51 épocas de las 100 máximas configuradas. El mejor checkpoint correspondió a la época 31; se detuvo tras 20 épocas sin superar el criterio de selección. En esa época, la mAP@0,50 de validación fue 0,1044 y la mAP@0,50:0,95 fue 0,0261. La disminución de las pérdidas de entrenamiento no se tradujo en una localización precisa y estable en datos reservados.")
fig("detector-curvas.png")
caption("Figura 4. Pérdidas de entrenamiento y mAP de validación durante 51 épocas. La línea vertical señala la época 31. Estas curvas corresponden a validación, no a prueba. Fuente: detector-final/results.csv.")
table(["Métrica en prueba", "Valor (0 a 1)", "Expresión porcentual"], [
    ["mAP@0,50", "0,0653", "6,53 %"],
    ["mAP@0,50:0,95", "0,0177", "1,77 %"],
    ["Precisión", "0,1103", "11,03 %"],
    ["Recall", "0,2007", "20,07 %"]], [204,125,150])
caption("Tabla 5. Evaluación del detector en 23 imágenes de prueba con 299 cajas anotadas. La mAP no debe denominarse exactitud. Fuente: detector-final-test/evaluation.json.")
add("El recall de 0,2007 muestra que una proporción importante de las lesiones anotadas no fue recuperada en el punto de evaluación informado. La precisión de 0,1103 también evidencia predicciones que no coinciden con las cajas de referencia. La diferencia entre mAP@0,50 y la medida más exigente es compatible con dificultades de localización y ajuste de las cajas.")
add("Los resultados de prueba sostienen que el detector fue entrenado e integrado, pero su capacidad de localización todavía es limitada. Las 23 fotografías de prueba, de las cuales 13 tienen lesiones, constituyen una base pequeña para estimar generalización. No se calculó un intervalo de incertidumbre por animal ni se realizó una comparación controlada entre arquitecturas.")

# 12. Salidas reales.
page("3. Resultados y discusión (continuación)")
head("3.5. Distribución de cajas en un ejemplo de validación")
fig("predicciones-validacion.png")
caption("Figura 5. Coordenadas de predicciones reales sobre un plano de 640 x 640. Izquierda: foto completa. Derecha: foto completa y cuatro recortes. Fuente: presentacion/datos.js y registros de validación.")
add("En este ejemplo, el análisis de la foto completa produjo dos cajas. Al añadir cuatro recortes solapados, produjo cinco. La figura conserva la posición y el tamaño de las propuestas en coordenadas de la imagen. Para determinar los aciertos se necesita compararlas con la anotación de referencia.")
add("El ejemplo visual corresponde a validación. Las cifras de la tabla 5 se calcularon por separado en prueba. La salida del modelo es una caja rectangular con puntuación. Su posición sirve para orientar la revisión visual de la región.")

# 13. Despliegue.
page("3. Resultados y discusión (continuación)")
head("3.6. Conversión a LiteRT e integración móvil")
add("La comparación sobre fotografías reales de validación produjo errores absolutos máximos entre 0,00000864 y 0,00001669 para las cinco entradas del clasificador. En dos entradas del detector los errores máximos fueron 0,0005493 y 0,0019226. La comprobación utilizó conjuntamente tolerancias absoluta y relativa de 0,001; por tanto, no se afirma que todos los errores absolutos fueran inferiores a 0,001. Las coordenadas del detector están expresadas en píxeles y se evalúan con esa regla numérica combinada.")
add("Los modelos exportados ocupan 6.195.700 bytes para clasificación y 10.700.716 bytes para detección, aproximadamente 6,20 MB y 10,70 MB en unidades decimales. Se incorporaron al APK junto con sus metadatos y contratos de entrada y salida. Esta equivalencia numérica indica que la conversión conserva las salidas dentro de la tolerancia comprobada, pero no mejora el desempeño del detector.")
table(["Comprobación", "Resultado documentado"], [
    ["Versión del APK", "0.1.2, versionCode 3"],
    ["Tamaño del APK", "48.068.635 bytes (48,07 MB)"],
    ["Android mínimo", "API 26: Android 8.0"],
    ["Arquitecturas incluidas", "armeabi-v7a, arm64-v8a y x86_64"],
    ["Pesos integrados", "classifier.tflite y lsd_detector.tflite"],
    ["Permiso INTERNET", "Ausente en el APK verificado"],
    ["Pruebas de Python", "29 aprobadas"],
    ["Pruebas unitarias Android/JVM", "8 aprobadas; sin errores ni fallos"],
    ["Firma del APK", "Válida en la comprobación del artefacto"],
    ["Prueba en teléfono físico", "Pendiente de verificación"]], [174,305])
caption("Tabla 6. Evidencias de entrega técnica. Fuente: work/verification/android-artifact.json, python-tests.json y dist/entrega.json.")
head("3.7. Localización por zonas")
add("La estrategia se comprobó con las 16 fotografías de validación y sus 168 cajas. A confianza 0,25 e IoU de coincidencia 0,50, la foto completa produjo tres coincidencias y tres falsas cajas; la foto completa más recortes produjo 13 coincidencias y 24 falsas cajas. En las seis imágenes negativas no se obtuvieron cajas con esas configuraciones. Se recuperaron más lesiones anotadas, con un aumento de falsas detecciones. Esta comparación de validación no reemplaza las métricas de prueba de la tabla 5 y corresponde a inferencia con los pesos existentes.")

# 14. Discusión y limitaciones.
page("4. Limitaciones del estudio")
head("4.1. Interpretación conjunta de los resultados")
add("El proyecto resuelve dos problemas con dificultad y evidencia diferentes. El clasificador alcanza una concordancia interna elevada con las etiquetas, mientras la localización de lesiones presenta valores reducidos de precisión y mAP. Una categoría global puede apoyarse en patrones amplios de color, textura y encuadre; localizar numerosos nódulos pequeños exige anotaciones exhaustivas y mayor precisión espacial. Por ello el resultado del clasificador no debe trasladarse al detector ni resumirse como un único porcentaje de éxito de la aplicación.")
head("4.2. Calidad de etiquetas y procedencia")
add("La principal limitación de clasificación es la aceptación automática de casi todas las etiquetas originales, sin confirmación veterinaria. Las imágenes no tienen documentación uniforme de especie, diagnóstico, localización, cámara o fecha. La muestra revisada reveló contenido problemático que no fue completamente depurado antes del entrenamiento. La red puede aprender asociaciones de fondo o procedencia en lugar de características clínicas generalizables.")
add("En detección, aunque se revisaron familias visuales y se retiraron anotaciones inadecuadas, no se contó con una anotación exhaustiva por especialistas ni con doble lectura independiente. La fuente incluye aumentos y preprocesamientos previos. La licencia CC BY 4.0 es la declarada por el proveedor y no certifica por sí sola los derechos de cada fotografía de origen.")
head("4.3. Tamaño muestral e independencia")
add("La separación por grupos disminuye repeticiones detectables, pero no demuestra independencia real por animal o establecimiento. No se ejecutó validación cruzada, prueba externa ni estudio prospectivo. El detector dispone de solo 16 imágenes de validación y 23 de prueba; variaciones en composición y dificultad pueden modificar considerablemente sus métricas. Tampoco se cuantificó incertidumbre estadística agrupada por animal.")

# 15. Conclusiones.
page("5. Conclusiones")
add("Se desarrolló Mirada Bovina como un prototipo que combina clasificación de fotografías y localización de lesiones cutáneas. Se organizaron datos, configuraciones, entrenamiento, evaluación, exportación y aplicación Android en módulos separados, manteniendo el procedimiento de aprendizaje visible y comprensible. La transferencia de aprendizaje se acompañó de entrenamiento efectivo sobre datos del proyecto, con forward, retropropagación y actualización de parámetros documentados.")
add("El clasificador MobileNetV3 Small alcanzó 91,28 % de exactitud interna y F1 macro de 0,8958 en 413 imágenes de prueba. La categoría piel con LSD presentó el menor F1, 0,7273, y concentró una parte relevante de las confusiones cutáneas. La calidad de las etiquetas y su aceptación mayoritariamente automática impiden interpretar estas cifras como rendimiento diagnóstico clínico.")
add("El detector YOLO11n produjo cajas de lesión, pero obtuvo mAP@0,50 de 0,0653 y recall de 0,2007 en 23 imágenes de prueba. Por ello la localización requiere mejoras antes de sustentar un uso práctico confiable. La existencia de cajas en algunos ejemplos demuestra la funcionalidad del mecanismo de detección; no demuestra que se identifiquen todas las lesiones presentes.")
add("Se aplicaron normalización, aumentos, AdamW, dropout en el clasificador y parada temprana por validación. El clasificador se detuvo en la época 21 y el detector en la 51, recuperando sus mejores checkpoints de las épocas 13 y 31. Se utilizó una división fija por grupos, sin k-fold cross-validation. Esta distinción permite describir con precisión las técnicas realmente ejecutadas.")
add("Los modelos se exportaron a LiteRT y se integraron en un APK con recursos locales y sin permiso de internet. La versión 0.1.2 incorpora ARM de 32 y 64 bits y x86_64, presenta únicamente las cinco categorías y utiliza análisis por zonas para la localización. Las verificaciones del artefacto y las pruebas unitarias respaldan la integración técnica; la instalación, el análisis offline y el rendimiento en un celular físico todavía deben comprobarse.")
head("5.1. Trabajo posterior prioritario")
add("El siguiente paso es recopilar y revisar imágenes con apoyo veterinario, registrar el animal y establecimiento de origen, y separar las particiones con esos identificadores. Para detección se requiere ampliar los ejemplos, anotar todas las lesiones visibles con criterios consistentes y revisar errores de omisión y falsas cajas. Los nuevos ajustes deben seleccionarse con validación, conservando una prueba externa reservada.")
add("Una evaluación futura puede incorporar validación cruzada por grupos cuando el volumen y la diversidad de datos lo permitan. En paralelo se debe instalar el APK en el teléfono objetivo, analizar fotos sin conectividad, medir tiempo y memoria, y comprobar visualmente la correspondencia de las cajas con la fotografía. Estos pasos permitirán pasar de la evidencia de desarrollo a una evaluación más representativa del uso previsto.")

# 16. Referencias.
page("Referencias")
references = [
    ('Google. (s. f.). <i>LiteRT for Android</i>. Documentación de Google AI Edge. Recuperado el 28 de noviembre de 2026, de ', 'https://developers.google.com/edge/litert/android'),
    ('Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V. y Adam, H. (2019). <i>Searching for MobileNetV3</i>. Proceedings of the IEEE/CVF International Conference on Computer Vision, 1314-1324. ', 'https://arxiv.org/abs/1905.02244'),
    ('Loshchilov, I. y Hutter, F. (2019). <i>Decoupled weight decay regularization</i>. International Conference on Learning Representations. ', 'https://arxiv.org/abs/1711.05101'),
    ('PyTorch Contributors. (s. f.). <i>Automatic differentiation with torch.autograd</i>. PyTorch Tutorials. Recuperado el 28 de noviembre de 2026, de ', 'https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html'),
    ('Roboflow Universe. (s. f.). <i>LSD Nodule Detection, versión 1</i> [Conjunto de datos]. Espacio it22368348-disanayake-r-g-o-s. Licencia declarada: CC BY 4.0. ', 'https://universe.roboflow.com/it22368348-disanayake-r-g-o-s/lsd-nodule-detection/dataset/1'),
    ('Sheppard, G. (2024, 2 de agosto). <i>Pinkeye in cattle</i>. Texas A&amp;M Veterinary Medical Diagnostic Laboratory. ', 'https://tvmdl.tamu.edu/case-studies/pinkeye-in-cattle/'),
    ('Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. y Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. <i>Journal of Machine Learning Research, 15</i>(56), 1929-1958. ', 'https://jmlr.org/papers/v15/srivastava14a.html'),
    ('Ultralytics. (s. f.-a). <i>Ultralytics YOLO11</i>. Recuperado el 28 de noviembre de 2026, de ', 'https://docs.ultralytics.com/models/yolo11/'),
    ('Ultralytics. (s. f.-b). <i>Model training with Ultralytics YOLO</i>. Recuperado el 28 de noviembre de 2026, de ', 'https://docs.ultralytics.com/modes/train/'),
    ('World Organisation for Animal Health [WOAH]. (s. f.). <i>Lumpy skin disease</i>. ', 'https://www.woah.org/en/disease/lumpy-skin-disease/'),
]
for text, url in references:
    # Permitir saltos de línea en URL largas sin cambiar el destino del enlace.
    # Separar con espacio de ancho cero para permitir saltos de línea.
    visible = html.escape(url).replace('/', '/\u200b').replace('_','_\u200b').replace('-','-\u200b')
    add(text + f'<link href="{html.escape(url, quote=True)}" color="{TEAL}">{visible}</link>', "reference")

# 17. Anexo de defensa/reproducibilidad.
page("Anexo. Evidencias y ubicación del código")
add("Las rutas de este anexo son relativas a la carpeta principal DetectorEnfermedadesBovinas. Permiten relacionar las afirmaciones del informe con los archivos del proyecto sin depender de descripciones generales del framework.")
table(["Concepto", "Archivo y función o registro"], [
    ["Forward y backpropagation", "bovino/train_classifier.py<br/>learning_step: model(images), loss.backward() y optimizer.step()"],
    ["Validación sin actualizar pesos", "bovino/train_classifier.py<br/>validate_epoch: model.eval() y torch.no_grad()"],
    ["Transferencia y dropout", "bovino/models.py<br/>classifier"],
    ["Normalización y aumentos", "bovino/models.py<br/>image_transform"],
    ["Regularización AdamW", "bovino/training_helpers.py<br/>create_optimizer; configs/training.json"],
    ["Early stopping del clasificador", "bovino/train_classifier.py<br/>run: best_loss y epochs_without_improvement"],
    ["Partición por grupos", "bovino/data.py<br/>split_groups y manifiestos del experimento"],
    ["Entrenamiento del detector", "bovino/train_detector.py y bovino/detector_evidence.py"],
    ["Exportación y equivalencia", "bovino/export_models.py<br/>export-final/parity.json"],
    ["Inferencia móvil", "android/app/src/main/java/bo/edu/miradabovina/<br/>ModelEngine.kt, Images.kt y Logic.kt"]], [167,312])
caption("Tabla A1. Mapa del código. Los componentes que se ejecutan dentro de Ultralytics se complementan con la copia guardada del entrenador y sus registros de gradientes.")
head("Registros del experimento 001")
add("En <b>work/runs/experimento_001/</b> se conservan classification-manifest.json y detection-manifest.json; classifier/history.json y gradients.json; classifier-test/evaluation.json; detector-final/results.csv, gradients.json y detector-final-test/evaluation.json; y export-final/parity.json. Las verificaciones del APK y de las pruebas están en <b>work/verification/</b>.", "small")
head("Identificación de la entrega")
add("APK evaluado: <b>dist/MiradaBovina.apk</b>, versión 0.1.2. SHA-256:", "small")
digest="b8a6a0876b87552620ce1a25d42561b237b340aec90a1c0e61fe94727a697c47"
add(digest[:32]+"<br/>"+digest[32:], "small")
add("El hash identifica el archivo verificado. Si se recompila o reemplaza el APK, deben actualizarse la comprobación y este dato. Las cifras del informe corresponden al experimento descrito y no a entrenamientos futuros.", "small")

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.saved = []
    def showPage(self):
        self.saved.append(dict(self.__dict__))
        self._startPage()
    def save(self):
        total = len(self.saved)
        for state in self.saved:
            self.__dict__.update(state)
            n = self._pageNumber
            if n > 1:
                self.setStrokeColor(colors.HexColor("#c2d2d0"))
                self.setLineWidth(.5)
                self.line(LEFT, H-45, W-RIGHT, H-45)
                self.setFillColor(colors.HexColor(TEAL));self.setFont("TimesU",8.5)
                self.drawString(LEFT,H-34,"MIRADA BOVINA  |  Inteligencia Artificial")
                self.setFillColor(colors.HexColor("#65767b"))
                self.drawRightString(W-RIGHT,H-34,"Universidad Católica Boliviana")
                self.line(LEFT,40,W-RIGHT,40)
                self.setFont("TimesU",8.5)
                self.drawString(LEFT,28,"Cristian Alejandro Carvajal Luna Orozco")
                self.drawRightString(W-RIGHT,28,f"{n} / {total}")
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

doc = BaseDocTemplate(str(OUT), pagesize=A4, leftMargin=LEFT, rightMargin=RIGHT,
                      topMargin=64, bottomMargin=56,
                      title="Mirada Bovina: informe de desarrollo y evaluación experimental",
                      author="Cristian Alejandro Carvajal Luna Orozco",
                      subject="Inteligencia Artificial - Universidad Católica Boliviana",
                      pageCompression=1)
frame = Frame(LEFT,56,CW,H-120,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
doc.addPageTemplates(PageTemplate(id="main",frames=frame))
doc.build(story, canvasmaker=NumberedCanvas)
print(OUT)
print("Páginas de contenido previstas:",page_number)
