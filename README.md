# 🏥 Medical Report Summarizer — Enhanced Edition

AI-powered medical report analysis with **OCR support** for scanned documents and an **interactive chatbot** to answer questions about your report.

---

## ✨ New Features Added

| Feature | Description |
|---|---|
| 🔍 **OCR Support** | Reads scanned PDFs and image files (JPG, PNG, TIFF) using Tesseract |
| 🤖 **Smart Detection** | Auto-detects whether a PDF is digital or scanned |
| 💬 **Chatbot** | Ask questions about your report using RAG (Retrieval-Augmented Generation) |
| 📋 **Structured Summary** | AI formats summary into clear sections (findings, diagnosis, medications, etc.) |
| ⬇️ **Download Summary** | Export the AI summary as a .txt file |

---

## 📋 Prerequisites

### 1. Python 3.9+
Download from [python.org](https://www.python.org/downloads/)

### 2. Tesseract OCR (for scanned documents)

**Windows:**
1. Download installer: https://github.com/UB-Mannheim/tesseract/wiki
2. Install to `C:\Program Files\Tesseract-OCR\`
3. Add to PATH: System Properties → Environment Variables → PATH → add `C:\Program Files\Tesseract-OCR`

**Ubuntu/Debian:**
```bash
sudo apt update && sudo apt install tesseract-ocr poppler-utils
```

**macOS:**
```bash
brew install tesseract poppler
```

### 3. Poppler (for PDF-to-image conversion)
- **Windows:** Download from https://github.com/oschwartz10612/poppler-windows/releases → extract → add `bin/` folder to PATH
- **Ubuntu:** `sudo apt install poppler-utils`
- **macOS:** `brew install poppler`

### 4. Groq API Key (Free)
1. Go to [console.groq.com](https://console.groq.com)
2. Create an account → API Keys → Create Key
3. Copy the key (starts with `gsk_...`)

---

## 🚀 Quick Start

### Windows
```
Double-click start_dev.bat
```

### Linux / macOS
```bash
chmod +x start_dev.sh
./start_dev.sh
```

### Manual
```bash
pip install -r requirements.txt
streamlit run app.py
```

Open browser: **http://localhost:8501**

---

## 📦 Install Dependencies Manually

```bash
pip install streamlit PyPDF2 Pillow pytesseract pdf2image \
    langchain langchain-core langchain-community langchain-groq \
    langchain-huggingface langchain-text-splitters faiss-cpu \
    sentence-transformers transformers torch
```

---

## 🗂️ File Structure

```
medical-report-summarizer/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── start_dev.bat       # Windows launcher
├── start_dev.sh        # Linux/Mac launcher
└── README.md
```

---

## 🔄 How It Works

1. **Upload** — Drop in a PDF, scanned PDF, JPG, PNG, or TIFF
2. **Extract** — App auto-selects digital extraction or OCR
3. **Summarize** — Groq LLM (Llama 3) creates a structured medical summary
4. **Chat** — Ask questions; RAG retrieves relevant context from the report

---

## ⚕️ Disclaimer

This tool is for informational purposes only and does not replace professional medical advice. Always consult a qualified healthcare provider.
