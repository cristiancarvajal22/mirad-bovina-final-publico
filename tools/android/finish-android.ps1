param([string]$ModelsZip)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $ModelsZip) { $ModelsZip = Join-Path $projectRoot 'dist\android-models.zip' }
if (-not (Test-Path -LiteralPath $ModelsZip -PathType Leaf)) {
    throw 'Falta android-models.zip. Descarga primero los modelos exportados por Colab.'
}
Push-Location $projectRoot
try {
    python tools/android/install_models.py $ModelsZip
    if ($LASTEXITCODE -ne 0) { throw 'Los modelos no pasaron las comprobaciones.' }
    & (Join-Path $PSScriptRoot 'build-android.ps1')
    python tools/verification/check_android_artifact.py
    if ($LASTEXITCODE -ne 0) { throw 'El APK no pasó las comprobaciones.' }
    New-Item -ItemType Directory -Path dist -Force | Out-Null
    Copy-Item -LiteralPath 'android\app\build\outputs\apk\debug\app-debug.apk' -Destination 'dist\MiradaBovina.apk' -Force
    Write-Output ('APK preparado: ' + (Join-Path $projectRoot 'dist\MiradaBovina.apk'))
} finally { Pop-Location }
