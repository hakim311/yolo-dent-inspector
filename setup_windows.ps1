# Install vcpkg when needed, configure the Visual Studio build, and compile.
param(
    [string]$VcpkgRoot = "$env:USERPROFILE\vcpkg-YOLO",
    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Debug"
)

$ErrorActionPreference = "Stop"

# Check the required command-line tools.
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Git is required but was not found in PATH."
}
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    throw "CMake is required but was not found in PATH."
}

# Download and prepare vcpkg only when it is not already installed.
if (-not (Test-Path "$VcpkgRoot\vcpkg.exe")) {
    Write-Host "Installing vcpkg in $VcpkgRoot ..."
    git clone https://github.com/microsoft/vcpkg $VcpkgRoot
    & "$VcpkgRoot\bootstrap-vcpkg.bat"
}

$env:VCPKG_ROOT = $VcpkgRoot
$toolchain = "$VcpkgRoot\scripts\buildsystems\vcpkg.cmake"

# Configure a 64-bit Visual Studio 2022 project and build it.
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
    -DCMAKE_TOOLCHAIN_FILE="$toolchain"

cmake --build build --config $Configuration

$executable = ".\build\bin\$Configuration\dent_inspector.exe"
if (-not (Test-Path $executable)) {
    throw "Build completed, but the executable was not found: $executable"
}

Write-Host ""
Write-Host "Build completed. Run:"
Write-Host "$executable --input images\sample_car_panel.png --model models\dent_model.onnx --classes config\classes.txt --output-dir output --no-display"
