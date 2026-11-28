# Mirada Bovina Final · Entrega pública

Proyecto de **Inteligencia Artificial** de **Cristian Alejandro Carvajal Luna Orozco**, Universidad Católica Boliviana.

Clasifica fotografías en **Piel con LSD**, **Piel sana**, **Imagen no válida**, **Ojo sano** u **Ojo rosado**. En modo Piel, un detector propone cajas sobre las lesiones. La aplicación Android utiliza modelos incluidos en el APK y no solicita permiso de internet.

## Documentos y entrega

- [Informe PDF](informe/Informe_Mirada_Bovina.pdf).
- [Presentación HTML](presentacion/index.html): descarga el repositorio y abre este archivo en Chrome o Edge. Incluye 15 diapositivas, una introducción a la aplicación, explicaciones separadas de clasificación y localización, diagramas en CSS 3D y gráficos nativos interactivos. Funciona sin internet e incluye notas para exponer.
- [Descargas de la entrega](https://github.com/cristiancarvajal22/mirad-bovina-final-publico/releases/tag/entrega-academica): informe en PDF y presentación HTML en un solo archivo.

En la presentación puedes usar las flechas del teclado, Inicio y Fin. **F** amplía la pantalla y **N** muestra las notas. El índice permite saltar a cualquier diapositiva. Las animaciones respetan la preferencia del sistema de reducir movimiento.

## Organización

```text
bovino/         Datos, modelos, entrenamiento, evaluación y exportación
android/        Código Kotlin e integración con LiteRT
configs/        Hiperparámetros y fuentes de datos
contracts/      Reglas compartidas de clasificación entre Python y Android
notebooks/      Entrenamiento y continuación en Colab
tests/          Pruebas Python
tools/          Compilación, verificación y generación del informe
docs/           Explicación de cada parte
resultados/     Curvas, métricas y evidencias del experimento ejecutado
informe/        Informe universitario en PDF
presentacion/   HTML, CSS, JavaScript y recursos locales
```

La copia pública reúne código, metodología, métricas e ilustraciones. Los datasets, fotografías de evaluación, pesos entrenados y el APK se conservan en la entrega privada. Las ilustraciones del informe y la presentación conservan los resultados numéricos del experimento.

## Dónde están las técnicas de inteligencia artificial

- **Forward y backpropagation:** `learning_step` en `bovino/train_classifier.py`.
- **Normalización, aumentos y dropout:** `bovino/models.py`.
- **AdamW y weight decay:** `bovino/training_helpers.py` y `configs/training.json`.
- **Early stopping:** función `run` del clasificador; paciencia 8. El detector utiliza el entrenador de Ultralytics con paciencia 20.
- **División por grupos:** `bovino/data.py`. Entrenamiento, validación y prueba separados. No se ejecutó k-fold cross-validation.
- **Localización por zonas:** `ModelEngine.kt` y las funciones de geometría y NMS de `Logic.kt`.

## Entrenamiento ejecutado

MobileNetV3 Small se ajustó desde ImageNet con batch size 32: 21 épocas ejecutadas, mejores pesos en la 13. YOLO11n se ajustó desde COCO con batch size 16: 51 épocas ejecutadas, mejores pesos en la 31. Los registros están en `resultados/experimento_001/`.

La clasificación obtuvo 91,28 % de exactitud interna y F1 macro 0,8958 en 413 fotografías. El detector original obtuvo mAP@0,50 de 0,0653 y mAP@0,50:0,95 de 0,0177 en 23 fotografías. Son evaluaciones de tareas diferentes. Las etiquetas del clasificador no tienen confirmación veterinaria sistemática y el detector todavía omite lesiones y produce falsas cajas.

La versión 0.1.2 conserva los pesos y simplifica la pantalla a la categoría y la fotografía marcada. Analiza la imagen completa y cuatro zonas solapadas. En 16 fotos de validación, a confianza 0,25 e IoU 0,50, las coincidencias aumentaron de 3 a 13 y las falsas cajas de 3 a 24. Esta comprobación no constituye una nueva mAP de prueba ni una validación clínica. La prueba física en teléfono todavía no está documentada.

## Compilar Android

La aplicación requiere los dos modelos exportados. Genera `android-models.zip` con el notebook de entrenamiento y ejecuta `python tools/android/install_models.py ruta/android-models.zip` antes de compilar. La compilación requiere JDK 17 y Android SDK 35:

```powershell
powershell -ExecutionPolicy Bypass -File tools/android/bootstrap-android.ps1
powershell -ExecutionPolicy Bypass -File tools/android/build-android.ps1
python tools/verification/check_android_artifact.py
```

El APK se genera en `android/app/build/outputs/apk/debug/app-debug.apk`. Requiere Android 8 o superior e incluye ARM de 32 y 64 bits y x86_64. Se utiliza una firma de desarrollo; no se incluyen claves de firma en el repositorio.

## Volver a entrenar

Abre `notebooks/Entrenamiento_Bovino.ipynb` en Colab y proporciona los datasets según `docs/datos.md`. La preparación genera las particiones y los manifiestos. Entrenar y descargar dependencias requiere conexión; ejecutar los modelos ya integrados en el teléfono no utiliza un servidor.

```powershell
python -m unittest discover -s tests -v
```

En la entrega pasaron 29 pruebas de Python y 8 de Android/JVM. Las evidencias se incluyen en `resultados/verificacion/`.

## Regenerar los documentos

En Windows, con Times New Roman instalado, puedes reconstruir el informe a partir de los resultados incluidos:

```powershell
pip install -r requirements-informe.txt
python tools/report/create_report.py
python tools/build_presentation.py
```

El PDF se escribe en `output/pdf/` y el HTML autónomo en `output/presentacion/`. La presentación fuente de `presentacion/` se puede abrir directamente sin instalar paquetes. El generador HTML también puede integrar el PDF existente de `informe/`.

## Fuentes y recursos

Consulta `THIRD_PARTY.md` y los créditos de la presentación. La evaluación de localización utilizó LSD Nodule Detection v1 (Roboflow Universe; licencia declarada CC BY 4.0). Las cajas de la presentación se reproducen sobre un plano esquemático. La portada de la presentación es ilustrativa y fue generada para el proyecto; no se utilizó para entrenar. Manrope se incluye con su licencia SIL Open Font License. Los componentes externos mantienen sus propias licencias.
