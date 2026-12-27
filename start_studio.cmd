@echo off
setlocal
pushd "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Die Python-Umgebung fehlt. Bitte zuerst im Projektordner uv sync --locked ausfuehren.
  pause
  popd
  exit /b 1
)
".venv\Scripts\python.exe" -m src.integrated_prototype %*
if errorlevel 1 pause
popd
