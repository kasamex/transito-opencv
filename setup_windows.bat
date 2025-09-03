@echo off
echo ====================================================
echo    🚦 TRAFFIC ANALYZER - SETUP PARA WINDOWS
echo ====================================================
echo.

REM Verificar se Python está instalado
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python não encontrado!
    echo 📥 Baixe e instale Python em: https://python.org
    echo    ⚠️ IMPORTANTE: Marque "Add to PATH" durante instalação
    pause
    exit /b 1
)

echo ✅ Python encontrado!
python --version

REM Atualizar pip
echo.
echo 🔧 Atualizando pip...
python -m pip install --upgrade pip

REM Instalar dependências uma por vez (método mais seguro para Windows)
echo.
echo 📦 Instalando dependências...
echo ⏳ Isso pode demorar alguns minutos...

echo.
echo [1/8] Instalando NumPy...
python -m pip install "numpy>=1.24.0"
if %errorlevel% neq 0 (
    echo ❌ Erro ao instalar NumPy
    goto :error_handler
)

echo [2/8] Instalando OpenCV...
python -m pip install "opencv-python>=4.8.0"
if %errorlevel% neq 0 (
    echo ❌ Erro ao instalar OpenCV
    goto :error_handler
)

echo [3/8] Instalando Pandas...
python -m pip install "pandas>=2.0.0"
if %errorlevel% neq 0 (
    echo ❌ Erro ao instalar Pandas
    goto :error_handler
)

echo [4/8] Instalando Matplotlib...
python -m pip install "matplotlib>=3.7.0"
if %errorlevel% neq 0 (
    echo ❌ Erro ao instalar Matplotlib
    goto :error_handler
)

echo [5/8] Instalando Pillow...
python -m pip install "Pillow>=10.0.0"
if %errorlevel% neq 0 (
    echo ❌ Erro ao instalar Pillow
    goto :error_handler
)

echo [6/8] Instalando PyTorch...
python -m pip install "torch>=2.0.0" "torchvision>=0.15.0" --index-url https://download.pytorch.org/whl/cpu
if %errorlevel% neq 0 (
    echo ❌ Erro ao instalar PyTorch
    goto :error_handler
)

echo [7/8] Instalando Ultralytics...
python -m pip install "ultralytics>=8.0.0"
if %errorlevel% neq 0 (
    echo ❌ Erro ao instalar Ultralytics
    goto :error_handler
)

echo [8/8] Instalando PyInstaller...
python -m pip install "PyInstaller>=6.0.0"
if %errorlevel% neq 0 (
    echo ❌ Erro ao instalar PyInstaller
    goto :error_handler
)

echo.
echo ✅ TODAS AS DEPENDÊNCIAS INSTALADAS COM SUCESSO!
echo.
echo 📝 Próximos passos:
echo    1. Execute: python demo_test.py
echo    2. Se teste OK, execute: python build_exe.py
echo    3. Encontre o executável em: dist\TrafficAnalyzer.exe
echo.
goto :end

:error_handler
echo.
echo ❌ ERRO DURANTE INSTALAÇÃO!
echo.
echo 💡 SOLUÇÕES POSSÍVEIS:
echo    1. Execute este script como Administrador
echo    2. Instale Visual Studio Build Tools:
echo       https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio-2022
echo    3. Ou tente método alternativo (sem ambiente virtual):
echo       pip install --only-binary=all ultralytics opencv-python pandas matplotlib numpy Pillow PyInstaller
echo.

:end
pause