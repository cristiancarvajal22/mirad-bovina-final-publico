# Comprobar el proyecto

Ejecuta los comandos desde la raíz del proyecto.

```powershell
python -m unittest discover -s tests -v
python -m compileall -q bovino tools tests
powershell -ExecutionPolicy Bypass -File tools/android/build-android.ps1 -TestsOnly
python tools/verification/check_android_artifact.py
```

`tools/verification/check_python.py --require-ml` ejecuta las pruebas con PyTorch y guarda sus resultados y huellas del código en `work/verification/`. Usa el Python de tu entorno de entrenamiento para esa comprobación.

Las pruebas cubren particiones por animal, revisión obligatoria, anotaciones, rutas ZIP, geometría horizontal/vertical, NMS y las mismas decisiones en Python/Kotlin. La prueba de forward/backward necesita PyTorch y usa datos sintéticos únicamente para verificar el cálculo; sus pesos nunca se incorporan a la app.

Antes de presentar el proyecto, ejecuta el notebook, importa tus modelos y prueba el APK en un Android real: modo avión desde el primer inicio, cámara/galería, fotos verticales y horizontales, varias lesiones y fotos inválidas. Comprueba que solo se muestre una de las cinco categorías, sin puntuaciones, y que las cajas queden sobre la foto, incluso después de analizarla por zonas. Registra dispositivo, RAM, latencia y memoria. No se ha fijado una precisión prometida ni una velocidad sin medirlas.
