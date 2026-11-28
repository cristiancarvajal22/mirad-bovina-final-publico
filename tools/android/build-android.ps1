param([switch]$Release, [switch]$TestsOnly)
$ErrorActionPreference = 'Stop'
$toolsRoot = Split-Path -Parent $PSScriptRoot
$projectRoot = Split-Path -Parent $toolsRoot
$toolRoot = Join-Path $env:LOCALAPPDATA 'MiradaBovinaToolchain'
$portableJava = Join-Path $toolRoot 'jdk'
if (Test-Path -LiteralPath (Join-Path $portableJava 'bin\java.exe')) { $env:JAVA_HOME = $portableJava }
$portableSdk = Join-Path $toolRoot 'android-sdk'
if (Test-Path -LiteralPath $portableSdk) { $env:ANDROID_HOME = $portableSdk }
Push-Location (Join-Path $projectRoot 'android')
try {
    if ($TestsOnly) { & .\gradlew.bat --no-daemon testDebugUnitTest }
    elseif ($Release) { & .\gradlew.bat --no-daemon testDebugUnitTest assembleRelease }
    else { & .\gradlew.bat --no-daemon testDebugUnitTest assembleDebug }
    if ($LASTEXITCODE -ne 0) { throw 'La compilación o las pruebas Android fallaron.' }
} finally { Pop-Location }

