param([switch]$AcceptAndroidLicenses)
$ErrorActionPreference = 'Stop'
$toolsRoot = Split-Path -Parent $PSScriptRoot
$projectRoot = Split-Path -Parent $toolsRoot
$toolRoot = Join-Path $env:LOCALAPPDATA 'MiradaBovinaToolchain'
$sdkRoot = Join-Path $toolRoot 'android-sdk'
$jdkRoot = Join-Path $toolRoot 'jdk'
python (Join-Path $PSScriptRoot 'download_toolchain.py')
if ($LASTEXITCODE -ne 0) { throw 'No se descargaron las herramientas oficiales.' }
$env:JAVA_HOME = $jdkRoot
$env:ANDROID_HOME = $sdkRoot
$env:ANDROID_SDK_ROOT = $sdkRoot
$manager = Join-Path $sdkRoot 'cmdline-tools\latest\bin\sdkmanager.bat'
if ($AcceptAndroidLicenses) {
    1..50 | ForEach-Object { 'y' } | & $manager "--sdk_root=$sdkRoot" --licenses
    if ($LASTEXITCODE -ne 0) { throw 'No se completó la aceptación de licencias Android.' }
}
& $manager "--sdk_root=$sdkRoot" 'platform-tools' 'platforms;android-35' 'build-tools;35.0.0'
if ($LASTEXITCODE -ne 0) { throw 'No se instaló el SDK. Revisa las licencias con sdkmanager --licenses.' }
$androidRoot = Join-Path $projectRoot 'android'
$sdkProperty = $sdkRoot.Replace('\','/')
Set-Content -LiteralPath (Join-Path $androidRoot 'local.properties') -Value "sdk.dir=$sdkProperty" -Encoding ASCII
Write-Output "Herramientas preparadas en $toolRoot. No se modificó el PATH del sistema."

