@echo off
echo ============================================
echo   Medical Report Summarizer - Setup
echo ============================================
echo.

REM Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Please install Python 3.9+ from python.org
    pause
    exit /b 1
)

echo [1/3] Installing Python dependencies...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] pip install failed. Check your internet connection.
    pause
    exit /b 1
)

echo.
echo [2/3] Checking Tesseract OCR...
tesseract --version >nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo [WARNING] Tesseract OCR is not installed or not in PATH.
    echo           OCR for scanned PDFs and images will NOT work without it.
    echo.
    echo  To install Tesseract on Windows:
    echo  1. Download installer from: https://github.com/UB-Mannheim/tesseract/wiki
    echo  2. Install it (note the install path, e.g. C:\Program Files\Tesseract-OCR)
    echo  3. Add that path to your system PATH environment variable
    echo.
    echo  On Linux/Mac:
    echo    Ubuntu: sudo apt install tesseract-ocr
    echo    Mac:    brew install tesseract
    echo.
    echo  Press any key to continue anyway (OCR features will be disabled)...
    pause
) else (
    echo Tesseract found!
)

echo.
echo [3/3] Starting Streamlit app...
echo       Open your browser at: http://localhost:8501
echo.
streamlit run app.py

pause
