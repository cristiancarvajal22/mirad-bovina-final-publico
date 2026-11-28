# Compilar y usar Android

Desde esta carpeta, con PowerShell:

```powershell
# Una vez: herramientas oficiales aisladas en %LOCALAPPDATA%/MiradaBovinaToolchain.
# Lee y acepta las licencias Android de manera interactiva:
powershell -ExecutionPolicy Bypass -File tools/android/bootstrap-android.ps1

# Si ya autorizas la aceptación de las licencias del SDK Android:
# powershell -ExecutionPolicy Bypass -File tools/android/bootstrap-android.ps1 -AcceptAndroidLicenses

powershell -ExecutionPolicy Bypass -File tools/android/build-android.ps1
```

APK de desarrollo: `android/app/build/outputs/apk/debug/app-debug.apk`. También puedes abrir `android/` en Android Studio con JDK 17 y SDK 35. Si utilizas otro SDK, crea `android/local.properties` con `sdk.dir=RUTA/DEL/SDK`. El wrapper y los scripts no cambian el PATH del sistema.

Cuando Colab termine, guarda `android-models.zip` en `dist/`. Con las herramientas Android ya instaladas, este único comando instala los dos modelos, ejecuta las pruebas, compila, verifica el APK y lo copia a `dist/MiradaBovina.apk`:

```powershell
powershell -ExecutionPolicy Bypass -File tools/android/finish-android.ps1
```

El script se detiene si falta un modelo, si no coincide su huella o si falla la compilación. Después de instalar el APK en un celular, activa el modo avión y prueba una fotografía desde Galería y otra desde Cámara. Esa comprobación física sigue siendo necesaria; las pruebas de JVM y los permisos del APK no la sustituyen.

La compilación fija Kotlin/Compose Compiler 2.4.20 para los metadatos de LiteRT 2.3.2. R8 se fija en 9.1.29 siguiendo la [compatibilidad documentada por Android](https://developer.android.com/build/kotlin-support) y el [procedimiento oficial de sustitución de R8](https://r8.googlesource.com/r8/). Se conserva Gradle 8.11.1 y AGP 8.9.2, dentro del [intervalo compatible de Kotlin](https://kotlinlang.org/docs/gradle-configure-project.html).

Objetivo: Android 8 o superior, ARM de 32 bits (`armeabi-v7a`) y de 64 bits (`arm64-v8a`); se incluye x86_64 para comprobarlo en emulador. La versión 0.1.1 añade ARM de 32 bits, que faltaba en el APK inicial. La cámara usa la aplicación de cámara instalada y la galería usa el selector de fotografías. No se solicita permiso de internet ni se descargan pesos al abrir la aplicación. No hay servicios externos, cuentas, analíticas o servidor de inferencia.

La versión 0.1.2 simplifica el resultado a una de las cinco categorías y presenta la foto con cajas, sin puntuaciones ni mensajes de incertidumbre o ausencia de lesiones. Analiza también cuatro zonas solapadas para recuperar parte del detalle de los bultos. Esto ejecuta más inferencias y puede tardar más, especialmente en equipos de entrada; el tiempo todavía no se ha medido en un teléfono físico. El modelo sigue pudiendo omitir lesiones y producir falsas cajas.

`tools/android/build-android.ps1 -Release` verifica modelos y genera un APK release **sin firmar**. Para distribuirlo se necesita tu propia clave de firma; nunca se incorpora una clave privada al proyecto.
