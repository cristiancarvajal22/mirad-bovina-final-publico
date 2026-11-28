# Entrenamiento paso a paso

Empieza por [train_classifier.py](../bovino/train_classifier.py). La función `learning_step` muestra el forward, el error, el backward y la actualización de pesos. `train_epoch` repite ese paso con los lotes de fotos; `validate_epoch` mide los resultados sin entrenar. `run` organiza las dos etapas de transferencia de aprendizaje.

[models.py](../bovino/models.py) crea la red y prepara las imágenes. [training_helpers.py](../bovino/training_helpers.py) contiene los ciclos auxiliares para contar clases, preparar el optimizador y dibujar las gráficas. Se usan instrucciones separadas, ciclos `for`, condiciones `if` y comentarios en español.

Para el detector, lee [train_detector.py](../bovino/train_detector.py): tiene tres pasos, comprobar datos, entrenar y guardar resultados. El registro de gradientes está separado en [detector_evidence.py](../bovino/detector_evidence.py).

El notebook llama directamente a las funciones, por ejemplo `entrenar_clasificador(datos, salida)`. Los comandos de consola siguen disponibles para quien prefiera ejecutarlos desde una terminal. El formato de pesos y modelos que utiliza Android se conserva.

## Arquitectura y entrenamiento

- **Clasificador:** MobileNetV3 Small, pesos iniciales ImageNet, cinco salidas: PielSana, PielConLSD, NoValido, OjoRosado, OjoSano. Entrada RGB 224×224, resize a tamaño fijo, escala 0–1 y normalización ImageNet.
- **Detector:** YOLO11n, pesos generales COCO y una salida de clase `lesion_lsd`. Entrada RGB con letterbox 640×640, relleno 114, escala 0–1. Salida raw `[1,5,N]`; NMS y conversión de coordenadas se realizan en el dispositivo.
- **Aprendizaje:** el clasificador contiene forward, cálculo de pérdida, `loss.backward()` y `optimizer.step()` explícitos. Se entrena primero la cabeza (hasta 10 épocas) y después toda la base con LR menor (hasta 30). El detector usa su entrenador con evidencia de gradientes/cambios de pesos y guarda el código de la versión realmente utilizada.
- **Regularización:** AdamW/weight decay; dropout en el clasificador; aumentos solo en entrenamiento; parada temprana y selección por validación. Las arquitecturas incluyen Batch Normalization, que cumple una función distinta de normalizar los píxeles.
- **Evidencia:** configuración, semilla, partición, revisiones, huellas SHA-256, curvas, pérdidas, gradientes, cambios de pesos y métricas por clase. El test se utiliza para evaluación final y no para escoger hiperparámetros.

Las carpetas de resultados no se sobrescriben. Después de una desconexión de Colab, los pesos `best.pt` y `last.pt` quedan en Drive; el entrenamiento del clasificador todavía no implementa reanudación exacta del estado del generador y debe repetirse en una carpeta nueva si se interrumpe. YOLO conserva su propio checkpoint.

## Experimento guardado

El clasificador de `experimento_001` se entrenó realmente en una GPU T4: 10 épocas de cabeza y 11 de ajuste completo, con parada temprana. La mejor pérdida de validación fue la de la época 13. El lote fue de 32 fotos. La partición contiene 1.924 imágenes de entrenamiento, 413 de validación y 413 de prueba. El acierto de prueba fue 91,28 %; para PielConLSD el F1 fue 0,727. Las etiquetas se aceptaron de la fuente en 2.749 imágenes y se registró una revisión manual en una. No debe presentarse este resultado como validación clínica.

Se utiliza una partición fija de entrenamiento/validación/prueba, con agrupación de copias detectadas y de animales cuando se conoce su identidad. **No se ejecutó validación cruzada k-fold** en este experimento. Validación y prueba son conjuntos distintos: la primera selecciona los pesos, la segunda mide el resultado final.

El detector preparado después del cribado visual tiene 125 imágenes y 1.659 cajas: 86 imágenes de entrenamiento, 16 de validación y 23 de prueba. Incluye agrupación conservadora de fotos/recortes repetidos y negativos con anotación vacía. No se conoce la identidad real de todos los animales ni de las fincas. Su configuración usa lotes de 16, hasta 100 épocas y paciencia de 20; el número realmente ejecutado queda en los resultados del entrenador. Las carpetas de la continuación son `detector-final`, `detector-final-test` y `export-final` dentro de la misma ejecución.

El detector terminó realmente 51 épocas, con mejores pesos en la época 31. En prueba obtuvo mAP@50 = 0,0653, mAP@50:95 = 0,0177, precisión = 0,1103 y recall = 0,2007. **El desempeño es bajo:** la aplicación conserva las cajas como propuestas visuales. Estas métricas y sus limitaciones se documentan en los informes del proyecto; no se muestran como un aviso de desempeño en la interfaz.

La exportación FP32 pasó la comparación numérica con PyTorch en muestras aleatorias y fotos de validación. Conserva las entradas NCHW y la salida del detector `[1, 5, 8400]`, con coordenadas en píxeles. Los informes están en `export-final/parity.json` y en los metadatos del paquete. El registro del detector guarda un paso de optimización por época; la primera muestra puede tener cambio cero durante el calentamiento de la tasa de aprendizaje. Se observaron cambios positivos en las otras 50 muestras.

## Resultados de la aplicación 0.1.2

El usuario elige Ojos o Piel. Se muestra la clase de mayor puntuación entre las cinco salidas del clasificador. Una imagen clasificada como NoValido o como otra zona se presenta como Imagen no válida. Una foto válida de piel ejecuta el detector aunque la clasificación sugiera piel sana. No hay un estado incierto ni porcentajes en la pantalla. La clasificación y la localización son tareas separadas: que falten cajas no cambia la categoría ni demuestra ausencia de lesiones.

El detector analiza la foto completa y cuatro recortes de 65 % del ancho y alto, con solapamiento. Las cajas se devuelven a las coordenadas de la foto original y se fusionan con NMS. Se conserva el umbral de detección 0,25. En imágenes con lado menor de 320 píxeles se usa solo la foto completa. El aumento de detalle puede recuperar lesiones pequeñas y también producir falsas cajas; no se agregan cajas si el modelo no las predice. No se estima gravedad ni se prescriben tratamientos.

Se comprobó esta estrategia con las 16 imágenes de validación, sin ajustar contra prueba. A IoU 0,50 y confianza 0,25, la foto completa produjo 3 coincidencias y 3 falsas cajas; la estrategia por zonas produjo 13 coincidencias y 24 falsas cajas, sobre 168 anotaciones. En las seis negativas de esa validación no aparecieron cajas con estas dos configuraciones. Son resultados limitados de validación, no una nueva mAP de prueba ni una garantía para fotos externas. El registro reproducible está en `work/verification/localization-validation.json`, generado por `tools/verification/check_localization.py`. Los pesos del modelo no se reentrenaron en esta actualización.
