"""Genera el notebook de Colab desde celdas legibles y versionables."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": text.strip().splitlines(keepends=True)})


md("""
# Mirada Bovina · entrenamiento realizado por ti

Selecciona **Entorno de ejecución → Cambiar tipo de entorno → GPU**. Internet se necesita aquí;
el APK final incluye los modelos y funciona sin conexión desde su primer inicio.

Entrenarás MobileNetV3 Small para cinco clases y YOLO11n para lesiones de LSD.
Las cajas requieren datos revisados de lesiones individuales. Este notebook no sustituye
esa revisión por un mapa de calor o una caja alrededor de la vaca.

Ejecuta las celdas en orden. Conserva tus ZIP originales y el notebook con sus salidas.
Las carpetas de ejecución no se sobrescriben: cambia RUN para un experimento nuevo.

Para estudiar el código, empieza por `bovino/train_classifier.py`.
Sus funciones principales son `learning_step`, `train_epoch` y `validate_epoch`.
Los comentarios explican cada paso y el notebook llama a las funciones directamente.
""")
md("""
## 1 · Código y almacenamiento

Sube `mirada-bovina-colab.zip`, creado por `python tools/colab/package_colab.py` en tu PC.
El montaje de Drive conserva datos, revisiones, pesos y resultados aunque termine Colab.
""")
code("""
from pathlib import Path
from google.colab import files, drive
import os
import sys
import subprocess
import zipfile
import shutil
import json

drive.mount('/content/drive')
PROJECT = Path('/content/mirada-bovina')
if not PROJECT.exists():
    uploaded = files.upload()
    assert 'mirada-bovina-colab.zip' in uploaded, 'Selecciona mirada-bovina-colab.zip'
    with zipfile.ZipFile('mirada-bovina-colab.zip') as z:
        for name in z.namelist():
            assert (PROJECT / name).resolve().is_relative_to(PROJECT.resolve())
        z.extractall(PROJECT)
os.chdir(PROJECT)
WORK = Path('/content/drive/MyDrive/MiradaBovina')
WORK.mkdir(parents=True, exist_ok=True)
RUN = 'experimento_001'  # Cambia el nombre al repetir el entrenamiento.
OUTPUT = WORK / 'runs' / RUN
DET_DATA = None  # Se completará cuando tengas las cajas de lesiones.
sys.path.insert(0, str(PROJECT))
assert (3, 11) <= sys.version_info[:2] <= (3, 13), 'Usa Python 3.11–3.13 para estas dependencias'
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements-colab.txt'])
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-deps', '-e', '.'])
""")
md("""
### Reiniciar después de instalar por primera vez

Si esta celda instaló o actualizó paquetes, selecciona **Entorno de ejecución → Reiniciar sesión**.
Después vuelve a ejecutar la celda anterior para recuperar las variables y continúa con la siguiente.
Los archivos y pesos de Drive se conservan. Esto evita mezclar módulos antiguos de Pillow o PyTorch
con los que acabas de instalar. Si los requisitos ya estaban instalados y no cambiaron, continúa.
""")
code("""
import torch
import torchvision
print('PyTorch:', torch.__version__, '| torchvision:', torchvision.__version__)
print('GPU disponible:', torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
else:
    print('Puedes continuar en CPU; para entrenar más rápido habilita una GPU en Colab.')
subprocess.check_call([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'])
""")
md("""
## 2 · Tus cinco clases y revisión

Sube los ZIP `PielSana-samples`, `PielConLSD-samples`, `NoValida-samples`, `OjoRosado-samples`
y `OjoSano-samples` originales. No se utiliza `converted_savedmodel (3).zip`.
La auditoría agrupa duplicados y excluye archivos ilegibles.

**Modo automático activado:** usa las clases originales de tus ZIP y descarta etiquetas
contradictorias o fotos cuyo lado menor tenga menos de 64 píxeles. Respeta decisiones
manuales válidas ya guardadas. No comprueba especie, dibujos ni diagnóstico; las métricas
se calcularán contra las etiquetas originales, que pueden contener errores.
Genera `automatic-review.csv` sin modificar tu `review.csv` manual.

Para revisar visualmente en lugar de usar este modo, cambia `REVIEW_MODE` a `'manual'`.

En modo manual, el visor muestra **12 fotos por página**. Revísalas y pulsa **Conservar sin decidir**
si las fotos pendientes de esa página son correctas. Cambia individualmente las excepciones
a **Rechazar** y pulsa **Guardar y siguiente**. El botón de grupo no cambia decisiones
anteriores ni acepta fotos con etiquetas contradictorias. Nada se aprueba al abrir el visor.
Puedes pulsar **Ver foto grande** para consultar la fotografía original antes de decidir.
Rechaza cabras, ilustraciones, etiquetas dudosas y todos los integrantes de grupos con conflicto.
Si conoces la identidad del animal, rellena Animal ID de forma consistente.
Las decisiones se guardan en Drive y puedes continuar otra sesión.
""")
code("""
from bovino.common import ARCHIVES
from bovino.data import audit as auditar_imagenes
INPUT = WORK / 'inputs'
INPUT.mkdir(exist_ok=True)
missing_files = []
for name in ARCHIVES:
    if (PROJECT / 'inputs' / name).exists() and not (INPUT / name).exists():
        shutil.copy2(PROJECT / 'inputs' / name, INPUT / name)
    if not (INPUT / name).exists():
        missing_files.append(name)
if len(missing_files) > 0:
    uploaded = files.upload()
    for name in uploaded:
        if name in ARCHIVES:
            shutil.copy2(PROJECT / name, INPUT / name)
for name in ARCHIVES:
    if not (INPUT / name).exists():
        raise FileNotFoundError('Falta el ZIP: ' + name)
AUDIT = WORK / 'classification-audit'
if not AUDIT.exists():
    auditar_imagenes(INPUT, AUDIT)
print((AUDIT / 'summary.json').read_text())
from bovino.review import ReviewSession
from bovino.review_grid import BatchReviewSession
from bovino.auto_review import run as preparar_revision_automatica
from bovino.common import read_json, sha256
REVIEW_MODE = 'automatic'  # 'automatic' o 'manual'
if REVIEW_MODE == 'automatic':
    REVIEW_FILE = AUDIT / 'automatic-review.csv'
    if not REVIEW_FILE.exists():
        preparar_revision_automatica(AUDIT)
    else:
        summary = read_json(REVIEW_FILE.with_suffix('.json'))
        assert summary['audit_sha256'] == sha256(AUDIT / 'audit.json'), 'La auditoría cambió: genera una revisión nueva.'
        assert summary['manual_review_sha256'] == sha256(AUDIT / 'review.csv'), 'Cambió la revisión manual: genera un CSV automático con otro nombre.'
        print('Se reutilizan las decisiones automáticas guardadas.')
    print('Etiquetas originales sin verificar visualmente. Puedes continuar a la siguiente celda.')
    # Opcional: abrir el visor sin cambiar decisiones por el mero hecho de mirarlas.
    # review = BatchReviewSession(AUDIT, review_file=REVIEW_FILE.name)
elif REVIEW_MODE == 'manual':
    REVIEW_FILE = AUDIT / 'review.csv'
    review = BatchReviewSession(AUDIT, page_size=12)
else:
    raise ValueError('REVIEW_MODE debe ser automatic o manual')
""")
code("""
CLASS_DATA = WORK / 'classification'
from bovino.data import prepare as preparar_imagenes
if not CLASS_DATA.exists():
    preparar_imagenes(AUDIT, REVIEW_FILE, CLASS_DATA)
else:
    print('Se reutiliza la partición existente. Para cambiar datos o revisión usa otra carpeta CLASS_DATA y otro RUN.')
print('Partición lista:', CLASS_DATA)
""")
md("""
## 3 · Conseguir cajas de lesiones de LSD

**Si todavía no tienes este dataset, puedes saltar por ahora este apartado y entrenar primero
el clasificador en el apartado 4.** La aplicación definitiva necesita ambos modelos.

Candidato por revisar: [LSD-Nodule-Detection](https://universe.roboflow.com/it22368348-disanayake-r-g-o-s/lsd-nodule-detection/dataset/1).
La página declara CC BY 4.0; su calidad y procedencia deben revisarse al descargarla.
La vista previa de Oms Workspace muestra el animal completo y no cumple por sí sola
el objetivo de localizar lesiones individuales. Por eso no es la opción predeterminada.

Puedes exportar un ZIP **YOLOv8** desde la página o usar tu API key mediante `getpass`.
No pegues claves en el código ni las guardes en Drive. Si el primer candidato no tiene cajas por lesión,
recházalo y prueba el segundo cambiando CANDIDATE. Si ninguno sirve, detén esta parte y reúne
anotaciones adecuadas; el notebook no puede inventarlas.
""")
code("""
from bovino.fetch_detection import run as importar_dataset
from bovino.detection import audit as auditar_lesiones
CANDIDATE = 2  # LSD-Nodule-Detection; revisar las cajas antes de entrenar.
DETECTION_SOURCE = WORK / f'detection-source-{CANDIDATE}'
IMPORT_ZIP = True  # False si prefieres descargar mediante API key.
if not DETECTION_SOURCE.exists():
    if IMPORT_ZIP:
        uploaded = files.upload()
        selected_zip = None
        for name in uploaded:
            if name.endswith('.zip'):
                selected_zip = PROJECT / name
                break
        assert selected_zip is not None, 'Selecciona el ZIP YOLOv8'
        importar_dataset(CANDIDATE, DETECTION_SOURCE, zip_path=selected_zip)
    else:
        # La función pedirá tu clave de forma privada, sin guardarla.
        importar_dataset(CANDIDATE, DETECTION_SOURCE)
source = json.loads((DETECTION_SOURCE / 'source.json').read_text())
# Algunos exportadores añaden una carpeta superior; localizar la raíz del YAML.
data_yamls = list((DETECTION_SOURCE / 'dataset').rglob('data.yaml'))
assert len(data_yamls) == 1, 'Debe existir un único data.yaml'
DET_AUDIT = WORK / f'detection-audit-{CANDIDATE}'
if not DET_AUDIT.exists():
    auditar_lesiones(data_yamls[0].parent, DET_AUDIT, source['url'], source['declared_license'])
det_review = ReviewSession(DET_AUDIT)
""")
md("""
Comprueba **todas** las imágenes: una caja debe rodear una lesión visible. Las anotaciones deben
ser suficientemente completas; rechaza fotos que dejan lesiones evidentes sin etiquetar.
Una caja alrededor del animal completo no cumple el objetivo. Una anotación vacía solo se conserva
tras comprobar que no hay lesiones visibles. El importador incorpora también las fotos de piel sana
que confirmaste visualmente y mantiene las particiones alineadas entre los dos modelos.
Las etiquetas de piel sana aceptadas automáticamente no se añaden como negativos confirmados.
""")
code("""
DET_DATA = WORK / f'detection-{CANDIDATE}'
from bovino.detection import prepare as preparar_lesiones
# Ejecutar únicamente después de revisar las cajas y confirmar su alcance.
if not DET_DATA.exists():
    preparar_lesiones(DET_AUDIT, DET_AUDIT / 'review.csv', DET_DATA,
                      confirm_individual_lesions=True, classification=CLASS_DATA)
""")
md("""
## 4 · Entrenar y demostrar el aprendizaje

En `bovino/train_classifier.py`, `learning_step` contiene explícitamente:

1. `predictions = model(images)` — **forward**.
2. `loss = loss_fn(predictions, targets)` — error mediante entropía cruzada.
3. `loss.backward()` — **backpropagation**, calcula derivadas con autograd.
4. `optimizer.step()` — actualiza pesos mediante AdamW.

La normalización usa los parámetros de ImageNet en el clasificador y escala 0–1 en YOLO.
Batch Normalization forma parte de ambas arquitecturas. Dropout y weight decay son regularización;
los aumentos se aplican solo al entrenamiento. Se congela primero la base del clasificador y luego
se ajusta con una tasa menor. Early stopping selecciona por validación, nunca por prueba.

YOLO ejecuta forward/backward dentro de su entrenador. `EvidenceTrainer` registra gradientes y cambios
de pesos en `bovino/detector_evidence.py`; se conserva el código real del entrenador y su versión.
Las curvas de pérdida train/val usan datos aumentados y pesos de clase diferentes: no interpretes
su diferencia aislada como una medición de sobreajuste.
""")
md("""
Las copias de entrenamiento se leen desde el disco temporal de Colab para evitar miles de lecturas
lentas en Drive. Las revisiones y los resultados permanecen en Drive. Las huellas verifican que las
copias contienen exactamente las imágenes y anotaciones preparadas.
""")
code("""
import yaml
from bovino.common import verify_prepared_data, sha256
LOCAL_ROOT = Path('/content/mirada-training-data')
LOCAL_ROOT.mkdir(exist_ok=True)
LOCAL_CLASS_DATA = LOCAL_ROOT / ('classification-' + sha256(CLASS_DATA / 'manifest.json')[:12])
if not LOCAL_CLASS_DATA.exists():
    shutil.copytree(CLASS_DATA, LOCAL_CLASS_DATA)
verify_prepared_data(LOCAL_CLASS_DATA)
LOCAL_DET_DATA = None
if DET_DATA is not None and (DET_DATA / 'manifest.json').exists():
    LOCAL_DET_DATA = LOCAL_ROOT / ('detection-' + sha256(DET_DATA / 'manifest.json')[:12])
    if not LOCAL_DET_DATA.exists():
        shutil.copytree(DET_DATA, LOCAL_DET_DATA)
    specification = yaml.safe_load((LOCAL_DET_DATA / 'data.yaml').read_text())
    specification['path'] = str(LOCAL_DET_DATA)
    (LOCAL_DET_DATA / 'data.yaml').write_text(yaml.safe_dump(specification))
    verify_prepared_data(LOCAL_DET_DATA, detection=True)
else:
    print('Detector pendiente: puedes entrenar y evaluar primero el clasificador.')
print('Datos revisados y verificados en el disco local de Colab.')
""")
code("""
if not (OUTPUT / 'classifier/training.json').exists():
    from bovino.train_classifier import run as entrenar_clasificador
    entrenar_clasificador(LOCAL_CLASS_DATA, OUTPUT / 'classifier')
else:
    print('El clasificador de este RUN ya terminó. Cambia RUN para entrenar otra versión.')
""")
code("""
if LOCAL_DET_DATA is None:
    print('Completa el apartado 3 cuando dispongas de las cajas. No se entrenó el detector.')
elif not (OUTPUT / 'detector/training.json').exists():
    from bovino.train_detector import run as entrenar_detector
    entrenar_detector(LOCAL_DET_DATA, OUTPUT / 'detector')
else:
    print('El detector de este RUN ya terminó. Cambia RUN para entrenar otra versión.')
""")
code("""
from IPython.display import display, Image
display(Image(filename=str(OUTPUT / 'classifier/learning_curves.png')))
print((OUTPUT / 'classifier/gradients.json').read_text()[:3000])
if (OUTPUT / 'detector/gradients.json').exists():
    print((OUTPUT / 'detector/gradients.json').read_text()[:3000])
""")
md("""
## 5 · Evaluación final

Se reportan precisión, recall, F1 y matriz de confusión del clasificador, y mAP/precision/recall del detector.
El informe conserva cuántas etiquetas se aceptaron automáticamente y cuántas se revisaron visualmente.
Estas son mediciones internas en imágenes reservadas; no certifican desempeño clínico ni en otra granja.
No cambies hiperparámetros basándote en prueba. Para comparar alternativas utiliza validación y
reserva una prueba nueva si ya has usado la anterior para tomar decisiones.
""")
code("""
from IPython.display import display, Image
from bovino.evaluate import run as evaluar
if not (OUTPUT / 'classifier-test/evaluation.json').exists():
    evaluar('classifier', OUTPUT / 'classifier/best.pt', LOCAL_CLASS_DATA, OUTPUT / 'classifier-test')
if LOCAL_DET_DATA is not None and not (OUTPUT / 'detector-test/evaluation.json').exists():
    evaluar('detector', OUTPUT / 'detector/weights/best.pt', LOCAL_DET_DATA, OUTPUT / 'detector-test')
display(Image(filename=str(OUTPUT / 'classifier-test/confusion_matrix.png')))
print((OUTPUT / 'classifier-test/evaluation.json').read_text())
if (OUTPUT / 'detector-test/evaluation.json').exists():
    print((OUTPUT / 'detector-test/evaluation.json').read_text())
""")
md("""
### Guardar el clasificador aunque falte el detector

Esta copia conserva los pesos, las curvas, los gradientes, la evaluación y la partición exacta.
No es el paquete definitivo de Android: para marcar lesiones todavía hace falta el detector.
""")
code("""
from zipfile import ZipFile, ZIP_DEFLATED
assert (OUTPUT / 'classifier/training.json').exists(), 'Primero completa el entrenamiento.'
assert (OUTPUT / 'classifier-test/evaluation.json').exists(), 'Primero evalúa el clasificador.'
backup = Path('/content') / ('clasificador-' + RUN + '.zip')
with ZipFile(backup, 'w', ZIP_DEFLATED) as archive:
    for folder in ['classifier', 'classifier-test']:
        for path in (OUTPUT / folder).rglob('*'):
            if path.is_file():
                archive.write(path, path.relative_to(OUTPUT))
    archive.write(CLASS_DATA / 'manifest.json', 'classification-manifest.json')
files.download(str(backup))
""")
md("""
## 6 · Exportar tus modelos y llevarlos al celular

La exportación conserva FP32 y verifica las salidas originales frente a LiteRT.
Solo se aceptan pesos con una evaluación de prueba correspondiente a su huella SHA-256.
Los dos modelos, sus clases, normalización y umbrales quedan dentro de `android-models.zip`.

En tu PC ejecuta `python tools/android/install_models.py android-models.zip`, y luego
`powershell -ExecutionPolicy Bypass -File tools/android/build-android.ps1`.
Instala `android/app/build/outputs/apk/debug/app-debug.apk` y comprueba el análisis en modo avión.
Los umbrales iniciales están en `configs/training.json`: son reglas de decisión del prototipo,
no probabilidades clínicas calibradas. La cámara en vivo queda fuera de esta versión.
""")
code("""
assert LOCAL_DET_DATA is not None and (OUTPUT / 'detector-test/evaluation.json').exists(), 'Completa la revisión, entrenamiento y evaluación del detector antes de exportar la aplicación definitiva.'
from bovino.export_models import run as exportar_modelos
exportar_modelos(
    classifier_checkpoint=OUTPUT / 'classifier/best.pt',
    detector_checkpoint=OUTPUT / 'detector/weights/best.pt',
    classifier_evaluation=OUTPUT / 'classifier-test/evaluation.json',
    detector_evaluation=OUTPUT / 'detector-test/evaluation.json',
    classification_data=LOCAL_CLASS_DATA,
    detection_data=LOCAL_DET_DATA,
    out=OUTPUT / 'export',
)
files.download(str(OUTPUT / 'export/android-models.zip'))
""")

notebook = {"cells": cells, "metadata": {"colab": {"name": "Entrenamiento_Bovino.ipynb", "provenance": []},
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}, "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
for index, cell in enumerate(cells):
    cell["id"] = f"bovino-{index:03d}"
destination = ROOT / "notebooks/Entrenamiento_Bovino.ipynb"
destination.parent.mkdir(exist_ok=True)
destination.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(destination)

