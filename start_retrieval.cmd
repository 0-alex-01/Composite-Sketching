@echo off
setlocal
pushd "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python-Umgebung fehlt. Bitte zuerst die vorhandene Projektumgebung einrichten.
  pause
  popd
  exit /b 1
)
".venv\Scripts\python.exe" -m src.face_retrieval %*
if errorlevel 1 pause
popd
