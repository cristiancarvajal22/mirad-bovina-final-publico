# Procedencia y componentes

- [PyTorch](https://github.com/pytorch/pytorch) y [TorchVision](https://github.com/pytorch/vision): licencias BSD y avisos de sus distribuciones. MobileNetV3 parte de pesos generales ImageNet y se ajusta a las clases del proyecto.
- [Ultralytics](https://github.com/ultralytics/ultralytics), versión fijada en requirements-colab.txt: AGPL-3.0; revisar también [sus condiciones de licencia de modelos](https://www.ultralytics.com/license). Se entrega el código de integración y entrenamiento. Conservar atribuciones y condiciones aplicables al compartir la aplicación o los pesos.
- [LiteRT](https://github.com/google-ai-edge/LiteRT) y [LiteRT Torch](https://github.com/google-ai-edge/litert-torch): Apache-2.0 y avisos de componentes incluidos en sus paquetes.
- AndroidX, Kotlin, Gradle y bibliotecas auxiliares conservan las licencias de sus respectivas distribuciones. El Gradle Wrapper proviene del repositorio oficial de Gradle, y su hash se comprueba contra el publicado por Gradle.

## Datos

Los candidatos de detección y sus URLs/licencias declaradas están en `configs/detection-sources.json`. El nombre de un dataset o una licencia declarada no confirma por sí solo que las anotaciones delimiten lesiones ni que exista confirmación clínica de cada caso.

Los ZIP originales de clasificación carecen de metadatos completos de procedencia. El proyecto anterior contiene trazabilidad parcial, incluyendo imágenes oculares de bovinos y cabras. Este proyecto exige revisión y conserva el origen y las decisiones; no inventa una licencia o un diagnóstico confirmado para los archivos sin metadatos.

Los datos no forman parte del paquete de código por defecto. `tools/colab/package_colab.py --datasets RUTA` crea una copia local opcional de los cinco ZIP para que el propietario los suba a su propio entorno de entrenamiento; el script no publica ni envía archivos a ningún servicio.
