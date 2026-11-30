@echo off
setlocal
echo ============================================
echo  BG Remover Pro - Build Windows .exe Lokal
echo ============================================

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt

echo.
echo [1/3] Menjalankan unit test...
pytest -v
if errorlevel 1 (
    echo Unit test gagal! Build dibatalkan.
    exit /b 1
)

echo.
echo [2/3] Membuat ikon aplikasi...
python assets\generate_icon.py

echo.
echo [3/3] Building BGRemoverPro.exe...
pyinstaller --clean --noconfirm bg_remover_pro.spec

echo.
if exist dist\BGRemoverPro.exe (
    echo BERHASIL! File .exe tersedia di: dist\BGRemoverPro.exe
) else (
    echo Build gagal.
    exit /b 1
)
endlocal
