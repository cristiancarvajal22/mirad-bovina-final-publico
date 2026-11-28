"""Dependencias de compilación oficiales, aisladas del PATH y del proyecto."""
import hashlib
import os
import shutil
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


def download(url, target):
    print(f"Descargando {target.name}…", flush=True)
    temporary = target.with_suffix(target.suffix + ".part")
    with urlopen(url, timeout=60) as source, temporary.open("wb") as destination:
        shutil.copyfileobj(source, destination, length=1024 * 1024)
    temporary.replace(target)


def extract_stripped(archive, target):
    target = target.resolve()
    with ZipFile(archive) as z:
        for entry in z.infolist():
            parts = Path(entry.filename.replace("\\", "/")).parts[1:]
            if not parts:
                continue
            destination = target.joinpath(*parts).resolve()
            if not destination.is_relative_to(target):
                raise ValueError("Ruta de archivo fuera del destino de herramientas")
            if entry.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with z.open(entry) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)


def main():
    root = Path(os.environ["LOCALAPPDATA"]) / "MiradaBovinaToolchain"
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "jdk/bin/java.exe").exists():
        archive = root / "jdk17.zip"
        download("https://aka.ms/download-jdk/microsoft-jdk-17.0.17-windows-x64.zip", archive)
        extract_stripped(archive, root / "jdk")
        archive.unlink()
    if not (root / "android-sdk/cmdline-tools/latest/bin/sdkmanager.bat").exists():
        archive = root / "commandlinetools.zip"
        download("https://dl.google.com/android/repository/commandlinetools-win-13114758_latest.zip", archive)
        extract_stripped(archive, root / "android-sdk/cmdline-tools/latest")
        archive.unlink()
    wrapper = Path(__file__).resolve().parents[2] / "android/gradle/wrapper/gradle-wrapper.jar"
    if not wrapper.exists():
        download("https://raw.githubusercontent.com/gradle/gradle/v8.11.1/gradle/wrapper/gradle-wrapper.jar", wrapper)
    expected = urlopen("https://services.gradle.org/distributions/gradle-8.11.1-wrapper.jar.sha256", timeout=30).read().decode().strip()
    if hashlib.sha256(wrapper.read_bytes()).hexdigest() != expected:
        raise ValueError("La huella del Gradle Wrapper no coincide con la oficial")
    print(f"JDK, herramientas SDK y Gradle Wrapper preparados en {root}", flush=True)


if __name__ == "__main__":
    main()

