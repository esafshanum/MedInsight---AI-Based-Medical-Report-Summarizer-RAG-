#!/bin/bash
echo "============================================"
echo "  Medical Report Summarizer - Setup"
echo "============================================"
echo ""

# Detect OS
OS="$(uname -s)"

echo "[1/3] Installing Python dependencies..."
pip install -r requirements.txt

echo ""
echo "[2/3] Checking Tesseract OCR..."
if ! command -v tesseract &> /dev/null; then
    echo "[WARNING] Tesseract not found. Installing..."
    if [ "$OS" = "Linux" ]; then
        sudo apt-get update && sudo apt-get install -y tesseract-ocr poppler-utils
    elif [ "$OS" = "Darwin" ]; then
        brew install tesseract poppler
    fi
else
    echo "Tesseract found: $(tesseract --version | head -1)"
fi

echo ""
echo "[3/3] Starting the app..."
echo "      Open your browser at: http://localhost:8501"
echo ""
streamlit run app.py
