"""Comprobar el APK real: firma, permisos, ABIs, assets y resultados JUnit."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apk", type=Path, default=ROOT / "android/app/build/outputs/apk/debug/app-debug.apk")
    parser.add_argument("--sdk", type=Path)
    parser.add_argument("--check-release-gate", action="store_true", help="Comprobar que release se bloquea sin modelos")
    args = parser.parse_args()
    portable = Path(os.environ.get("LOCALAPPDATA", ".")) / "MiradaBovinaToolchain"
    sdk = args.sdk or Path(os.environ.get("ANDROID_HOME", os.environ.get("ANDROID_SDK_ROOT", str(portable / "android-sdk"))))
    build_tools = sdk / "build-tools/35.0.0"
    aapt = build_tools / ("aapt.exe" if os.name == "nt" else "aapt")
    portable_java = portable / "jdk/bin/java.exe"
    java = str(portable_java) if portable_java.is_file() else "java"
    if not args.apk.is_file():
        parser.exit(1, "Falta el APK. Compila primero la aplicación.\n")
    permissions = subprocess.check_output([str(aapt), "dump", "permissions", str(args.apk)], text=True, encoding="utf-8", errors="replace")
    if "android.permission.INTERNET" in permissions:
        parser.exit(1, "El APK solicita internet y no cumple el contrato offline.\n")
    badging = subprocess.check_output([str(aapt), "dump", "badging", str(args.apk)], text=True, encoding="utf-8", errors="replace")
    required_abis = {"armeabi-v7a": (1, 40), "arm64-v8a": (2, 183), "x86_64": (2, 62)}
    if "sdkVersion:'26'" not in badging or not all(abi in badging for abi in required_abis):
        parser.exit(1, "El APK requiere Android 8 y bibliotecas ARM32, ARM64 y x86_64.\n")
    subprocess.run([java, "-jar", str(build_tools / "lib/apksigner.jar"), "verify", str(args.apk)], check=True)
    tests = failures = errors = 0
    for path in (ROOT / "android/app/build/test-results/testDebugUnitTest").glob("TEST-*.xml"):
        node = ET.parse(path).getroot()
        tests += int(node.attrib["tests"])
        failures += int(node.attrib["failures"])
        errors += int(node.attrib["errors"])
    if tests < 7 or failures or errors:
        parser.exit(1, "Faltan las pruebas Android o hay fallos.\n")
    with ZipFile(args.apk) as archive:
        for abi, (elf_class, machine) in required_abis.items():
            for library in ("liblitert_jni.so", "libLiteRt.so"):
                name = f"lib/{abi}/{library}"
                if name not in archive.namelist():
                    parser.exit(1, f"Falta {library} para {abi}.\n")
                header = archive.read(name)[:20]
                if header[:4] != b"\x7fELF" or header[4] != elf_class or int.from_bytes(header[18:20], "little") != machine:
                    parser.exit(1, f"La biblioteca {name} no corresponde a su arquitectura.\n")
        assets = sorted(n for n in archive.namelist() if n.startswith("assets/models/"))
        models_present = "assets/models/metadata.json" in assets
        if models_present:
            sys.path.insert(0, str(ROOT))
            from tools.android.install_models import validate_bundle
            validate_bundle({n: archive.read("assets/models/" + n) for n in ("metadata.json", "classifier.tflite", "lsd_detector.tflite")})
    report = {"executed_utc": datetime.now(timezone.utc).isoformat(), "apk": str(args.apk),
        "apk_sha256": hashlib.sha256(args.apk.read_bytes()).hexdigest(), "apk_bytes": args.apk.stat().st_size,
        "signature_valid": True, "internet_permission": False, "min_sdk": 26, "abis": sorted(required_abis),
        "unit_tests": tests, "failures": failures, "errors": errors, "model_assets": assets,
        "models_present": models_present, "tested_on_physical_device": False,
        "source_sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted((ROOT / "android/app/src/main").rglob("*.kt"))}}
    output = ROOT / "work/verification/android-artifact.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.check_release_gate:
        env = dict(os.environ)
        env["JAVA_HOME"] = str(portable / "jdk") if portable_java.is_file() else env.get("JAVA_HOME", "")
        gate = subprocess.run([java, "-Xmx64m", "-classpath", str(ROOT / "android/gradle/wrapper/gradle-wrapper.jar"),
            "org.gradle.wrapper.GradleWrapperMain", "--no-daemon", "-q", "verifyModels"],
            cwd=ROOT / "android", env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        (output.parent / "release-gate.txt").write_text(gate.stdout + gate.stderr, encoding="utf-8")
        if not models_present:
            if gate.returncode == 0 or "Faltan los modelos" not in gate.stdout + gate.stderr:
                parser.exit(1, "El bloqueo de release sin modelos no funcionó como se esperaba.\n")
            report["release_gate_blocks_missing_models"] = True
        elif gate.returncode != 0:
            parser.exit(1, "El paquete no pasó la validación de release.\n")
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "source_sha256"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

