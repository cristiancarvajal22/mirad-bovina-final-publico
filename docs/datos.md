# Datos y división del dataset

Los comandos de esta guía se ejecutan desde la raíz del proyecto.

## Entrenamiento, validación y prueba

La preparación utiliza aproximadamente 70 % para `train`, 15 % para `val` y 15 % para `test`, con semilla 42. Entrenamiento actualiza pesos; validación permite seleccionar el mejor modelo y aplicar parada temprana; prueba se reserva para evaluar al terminar.

Se distribuyen grupos independientes procurando representar las clases. Los duplicados y variantes visuales se agrupan; si informas `animal_id`, todas las fotos conocidas de ese animal quedan en una sola partición. Sin ese identificador no se puede garantizar independencia por animal. Los porcentajes pueden variar por el tamaño de los grupos y los redondeos. Los aumentos de imágenes se aplican solamente a entrenamiento.

La preparación crea `train/`, `val/`, `test/` y un `manifest.json` con la asignación de cada imagen. Antes se completan las decisiones en modo automático o manual.

## Datos de este equipo

La fuente original está en la carpeta vecina `Detector-enfermedades-bovinas/DataSetsDeEntrenamiento`; no se modifica. La auditoría generada está en `work/audit/` y contiene `summary.json`, `audit.json`, vistas previas y `review.csv`.

Se encontraron 3.251 imágenes legibles, 2.874 imágenes únicas por píxeles y cinco grupos visuales con etiquetas contradictorias usando dHash de distancia máxima 3. Agrupar similitudes no certifica identidad de animal. El experimento anterior registró cabras mezcladas en las clases oculares; revisa también la especie. Algunas fotos de piel contienen ilustraciones, flechas o marcas ajenas a la lesión.

En modo manual, completa **cada** `decision` de `review.csv` con `keep` o `reject`. `animal_id` solo se rellena cuando conoces la identidad. No edites IDs, clases ni grupos: una etiqueta incorrecta se rechaza y, si hace falta corregir la fuente, se repite la auditoría.

## Modo automático

El notebook tiene `REVIEW_MODE = 'automatic'`. Usa las clases originales de los ZIP para continuar sin inspeccionar todas las fotos. `bovino/auto_review.py` comprueba las huellas de los archivos y genera `automatic-review.csv`: rechaza grupos con etiquetas contradictorias y fotos cuyo lado menor sea inferior a 64 píxeles. La auditoría ya excluye archivos ilegibles, y la preparación conserva una sola variante por grupo visual. El umbral de tamaño es una regla técnica configurable, no una medida validada de utilidad diagnóstica.

La revisión manual original no se modifica y sus decisiones válidas se respetan. Cada decisión incluye su método y motivo. **Este modo no identifica cabras, dibujos, etiquetas de enfermedad incorrectas ni lesiones sin anotar.** Las métricas se comparan contra las etiquetas originales; no se presenta esa limpieza técnica como verificación clínica. El manifiesto, el informe de entrenamiento y la evaluación conservan la procedencia automática de las etiquetas.

Puedes abrir `BatchReviewSession(AUDIT, review_file='automatic-review.csv')` para inspeccionar o corregir decisiones. Abrir o guardar una página sin cambios no convierte sus etiquetas automáticas en verificadas. El botón **Confirmar revisión visual** permite registrar explícitamente que revisaste las decisiones de esa página. Para comparar otro modo con una partición ya preparada, usa otra carpeta de datos y otro `RUN`.

## Revisar más rápido en Colab

Con `REVIEW_MODE = 'manual'`, el notebook utiliza `BatchReviewSession(AUDIT, page_size=12)`: muestra hasta 12 fotografías por página, con su clase y grupo. Primero míralas; después pulsa **Conservar sin decidir** para marcar las pendientes visibles. Cambia las excepciones a **Rechazar** y pulsa **Guardar y siguiente**. Los botones de grupo no modifican decisiones previas y el de conservar no acepta grupos con etiquetas contradictorias. Esas imágenes deben revisarse y rechazarse.

**Ver foto grande** abre la fotografía original del ZIP debajo de la cuadrícula. Cada tarjeta permite añadir Animal ID y notas. Puedes guardar parcialmente con **Guardar página** y continuar otro día: las decisiones se conservan en el mismo `review.csv`, y el visor vuelve a la primera página con pendientes. Usa una sola sesión de revisión a la vez.

Si prefieres la vista individual, utiliza `ReviewSession(AUDIT)`. El detector conserva esa vista para examinar las cajas de lesiones con detalle. La revisión por páginas no cambia las clases, la división del dataset ni los parámetros de entrenamiento.

```powershell
python -m pip install -e .
python -m bovino.data audit --source "RUTA/DataSetsDeEntrenamiento" --out work/audit-nuevo
# Opción automática; no modifica review.csv:
python -m bovino.auto_review --audit work/audit-nuevo
python -m bovino.data prepare --audit work/audit-nuevo --review work/audit-nuevo/automatic-review.csv --out work/classification-auto
# Alternativa manual, después de completar el visor:
python -m bovino.data prepare --audit work/audit-nuevo --review work/audit-nuevo/review.csv --out work/classification

# Importar ZIP YOLOv8 descargado desde Roboflow:
python -m bovino.fetch_detection --candidate 1 --zip "RUTA/dataset.zip" --out work/detection-source-1
# Alternativamente, omite --zip y proporciona una API key con getpass o ROBOFLOW_API_KEY.

python -m bovino.detection audit --source work/detection-source-1/dataset --out work/detection-audit --source-url "URL_DE_LA_FUENTE" --license "CC BY 4.0"
# Revisa todas las cajas antes de ejecutar:
python -m bovino.detection prepare --audit work/detection-audit --review work/detection-audit/review.csv --classification work/classification --confirm-individual-lesions --out work/detection
```

Si el ZIP tiene una carpeta superior, usa la carpeta que contiene `data.yaml`. El importador exige una sola clase de lesión, etiquetas YOLO de cinco campos y anotaciones explícitas incluso en negativos. No convierte automáticamente etiquetas de foto, polígonos o vacas completas en cajas de lesiones. Solo las fotos de piel sana revisadas visualmente se incorporan como negativos confirmados al detector; las aceptadas automáticamente quedan fuera de esos negativos. Se alinean las particiones entre ambos modelos para evitar fugas por imágenes compartidas. La revisión de las cajas debe incluir que las anotaciones estén completas.
