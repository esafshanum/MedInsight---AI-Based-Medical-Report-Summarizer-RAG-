import io
import base64
import wave
import requests
import torch
from PIL import Image
import pytesseract
import PyPDF2

from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ==========================================
# TESSERACT PATH (Windows)
# ==========================================
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ==========================================
# API KEYS
# ==========================================
GROQ_API_KEY   = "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"
SARVAM_API_KEY = "sk_5api65e9_vWk51sdhLsfb5bejiiz4OP0B"

# ==========================================
# LANGUAGES — Only Sarvam Bulbul V3 Supported
# ==========================================
SUPPORTED_LANGUAGES = [
    "English",
    "Hindi (हिन्दी)",
    "Bengali (বাংলা)",
    "Telugu (తెలుగు)",
    "Marathi (मराठी)",
    "Tamil (தமிழ்)",
    "Gujarati (ગુજરાતી)",
    "Kannada (ಕನ್ನಡ)",
    "Odia (ଓଡ଼ିଆ)",
    "Malayalam (മലയാളം)",
    "Punjabi (ਪੰਜਾਬੀ)",
]

SARVAM_TTS_LANG_CODES = {
    "English":             "en-IN",
    "Hindi (हिन्दी)":       "hi-IN",
    "Bengali (বাংলা)":      "bn-IN",
    "Telugu (తెలుగు)":      "te-IN",
    "Marathi (मराठी)":      "mr-IN",
    "Tamil (தமிழ்)":        "ta-IN",
    "Gujarati (ગુજરાતી)":   "gu-IN",
    "Kannada (ಕನ್ನಡ)":      "kn-IN",
    "Odia (ଓଡ଼ିଆ)":         "od-IN",
    "Malayalam (മലയാളം)":   "ml-IN",
    "Punjabi (ਪੰਜਾਬੀ)":     "pa-IN",
}

SARVAM_TTS_SPEAKERS = {
    "en-IN": "shubh", "hi-IN": "shubh", "bn-IN": "shubh",
    "te-IN": "shubh", "mr-IN": "shubh", "ta-IN": "shubh",
    "gu-IN": "shubh", "kn-IN": "shubh", "od-IN": "shubh",
    "ml-IN": "shubh", "pa-IN": "shubh",
}

# ==========================================
# NER ENTITY COLORS
# ==========================================
ENTITY_COLORS = {
    "Disease_disorder":       "#FFD6D6",
    "Medication":             "#D6E8FF",
    "Sign_symptom":           "#FFE8CC",
    "Diagnostic_procedure":   "#D6FFE8",
    "Biological_structure":   "#EDD6FF",
    "Lab_value":              "#FFFACC",
    "Therapeutic_procedure":  "#CCF5E8",
    "Clinical_event":         "#FFE0D6",
    "DISEASE":                "#FFD6D6",
    "DRUG":                   "#D6E8FF",
    "SYMPTOM":                "#FFE8CC",
    "TEST":                   "#D6FFE8",
}

# ==========================================
# MODEL LOADING (cached)
# ==========================================
def load_ner_pipeline():
    """Load local BioBERT NER model. Returns pipeline or None."""
    import pathlib, os
    _raw = "C:/Users/Umer Khan/OneDrive/Desktop/files/local_ner_model/local_ner_model"
    NER_MODEL_PATH = str(pathlib.Path(_raw).resolve())
    if not os.path.exists(NER_MODEL_PATH):
        return None
    try:
        tokenizer = AutoTokenizer.from_pretrained(NER_MODEL_PATH, local_files_only=True)
        model = AutoModelForTokenClassification.from_pretrained(NER_MODEL_PATH, local_files_only=True)
        return pipeline(
            "ner", model=model, tokenizer=tokenizer,
            aggregation_strategy="simple",
            device=0 if torch.cuda.is_available() else -1
        )
    except Exception:
        return None


def load_biobert_qa_pipeline():
    """Load BioBERT fill-mask pipeline. Returns pipeline or None."""
    try:
        return pipeline(
            "fill-mask",
            model="dmis-lab/biobert-base-cased-v1.2",
            tokenizer="dmis-lab/biobert-base-cased-v1.2",
            device=0 if torch.cuda.is_available() else -1
        )
    except Exception:
        return None

# ==========================================
# TEXT EXTRACTION
# ==========================================
def extract_text_from_pdf(f) -> str:
    text = ""
    for page in PyPDF2.PdfReader(f).pages:
        t = page.extract_text()
        if t:
            text += t + "\n"
    return text


def extract_text_via_ocr_image(f, lang="eng") -> str:
    img = Image.open(f)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return pytesseract.image_to_string(img, lang=lang)


def extract_text_from_scanned_pdf(f, lang="eng") -> str:
    try:
        import fitz
    except ImportError:
        return ""
    text = ""
    doc = fitz.open(stream=f.read(), filetype="pdf")
    for page in doc:
        pix = page.get_pixmap(matrix=fitz.Matrix(300 / 72, 300 / 72))
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text += pytesseract.image_to_string(img, lang=lang) + "\n"
    doc.close()
    return text


def smart_extract_text(f, ocr_lang="eng") -> tuple[str, str]:
    """
    Returns (extracted_text, method_key).
    method_key: 'normal_pdf' | 'ocr_pdf' | 'ocr_image'
    """
    name = f.name.lower()
    if name.endswith((".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp")):
        return extract_text_via_ocr_image(f, lang=ocr_lang), "ocr_image"
    elif name.endswith(".pdf"):
        f.seek(0)
        text = extract_text_from_pdf(f)
        if len(text.strip()) < 50:
            f.seek(0)
            text = extract_text_from_scanned_pdf(f, lang=ocr_lang)
            return text, "ocr_pdf"
        return text, "normal_pdf"
    return "", "unknown"

# ==========================================
# NER HIGHLIGHTING
# ==========================================
def highlight_entities(text: str, entities: list) -> str:
    for ent in sorted(entities, key=lambda x: x['start'], reverse=True):
        word = text[ent['start']:ent['end']]
        g = ent['entity_group']
        if g in ENTITY_COLORS:
            c = ENTITY_COLORS[g]
            tag = (
                f'<span style="background:{c};padding:2px 6px;border-radius:5px;'
                f'border:1px solid rgba(0,0,0,0.1);font-weight:500;" title="{g}">'
                f'{word}<sup style="font-size:0.55em;color:#666;margin-left:2px;">{g}</sup></span>'
            )
            text = text[:ent['start']] + tag + text[ent['end']:]
    return text

# ==========================================
# RAG PIPELINE
# ==========================================
def process_rag_pipeline(text: str, target_lang: str, role: str = "Patient"):
    """
    Builds a RAG pipeline, runs it, and returns (summary_text, vectorstore).
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_text(text)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = ChatGroq(temperature=0.1, groq_api_key=GROQ_API_KEY, model_name="llama-3.1-8b-instant")

    prompts = {
        "Doctor": (
            "You are a clinical decision support AI for a medical professional. "
            "Provide a structured clinical summary: Chief Findings, Lab Abnormalities with reference ranges, "
            "Differential Considerations, and Follow-up Actions. Use medical terminology. Be precise. "
            f"Respond in {target_lang}.\n\nContext:\n{{context}}"
        ),
        "Patient": (
            "You are a helpful, empathetic assistant helping a patient understand their report. "
            "Use simple language. List abnormal values clearly and explain what they mean. "
            "Be warm and reassuring. Do NOT diagnose. "
            f"Respond in {target_lang}.\n\nContext:\n{{context}}"
        ),
        "Other": (
            "You are a friendly health assistant for a community health worker. "
            "Summarize in very simple everyday language. Avoid jargon. "
            "Focus on what the numbers mean for daily life. Be warm. Do NOT diagnose. "
            f"Respond in {target_lang}.\n\nContext:\n{{context}}"
        ),
    }

    prompt = ChatPromptTemplate.from_messages([
        ("system", prompts.get(role, prompts["Patient"])),
        ("human", "{input}")
    ])

    def fmt(docs):
        return "\n\n".join(d.page_content for d in docs)

    chain = (
        {"context": retriever | fmt, "input": RunnablePassthrough()}
        | prompt | llm | StrOutputParser()
    )
    response = chain.invoke(
        "Please summarize this medical report, list key findings, and highlight any abnormal values."
    )
    return response, vectorstore

# ==========================================
# CHATBOT — OPTIMISED FOR SPEED
# ==========================================
def answer_with_groq_rag(question: str, vectorstore, target_lang: str,
                          chat_history: list, role: str) -> str:
    """
    Speed improvements:
    - k reduced from 3 → 2 (fewer docs to embed/retrieve)
    - history trimmed to last 4 messages (was 6)
    - model set to llama-3.1-8b-instant (fastest Groq model)
    - temperature=0 (slightly faster sampling)
    - max_tokens capped at 512 to avoid long waits
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})          # ← was 3
    llm = ChatGroq(
        temperature=0,                                                     # ← was 0.2
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.1-8b-instant",
        max_tokens=512,                                                    # ← new cap
    )
    history = "\n".join([
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
        for m in chat_history[-4:]                                         # ← was 6
    ])
    system_prompt = (
        f"You are a concise medical assistant. Respond in {target_lang}. "
        f"Answer briefly and clearly. Do NOT diagnose.\n\nPrevious:\n{history}\n\nReport Context:\n{{context}}"
    )
    prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", "{input}")])

    def fmt(docs):
        return "\n\n".join(d.page_content for d in docs)

    chain = (
        {"context": retriever | fmt, "input": RunnablePassthrough()}
        | prompt | llm | StrOutputParser()
    )
    return chain.invoke(question)


def chatbot_respond(question: str, document_text: str, vectorstore,
                    target_lang: str, chat_history: list, role: str,
                    biobert_qa=None) -> tuple[str, str]:
    """Returns (answer_text, engine_key) where engine_key is 'groq'."""
    answer = answer_with_groq_rag(question, vectorstore, target_lang, chat_history, role)
    return answer, "groq"

# ==========================================
# TEXT-TO-SPEECH — Sarvam Bulbul V3
# ==========================================
def sarvam_tts(text: str, lang_code: str) -> bytes | None:
    """
    Calls Sarvam AI Bulbul V3 REST API.
    Returns raw WAV bytes, or None on failure.
    Falls back to en-IN for unsupported language codes.
    """
    supported = set(SARVAM_TTS_LANG_CODES.values())
    if lang_code not in supported:
        lang_code = "en-IN"

    speaker = SARVAM_TTS_SPEAKERS.get(lang_code, "shubh")

    def _chunks(t, size=500):
        words = t.split()
        chunk, cur = [], 0
        for w in words:
            if cur + len(w) + 1 > size and chunk:
                yield " ".join(chunk)
                chunk, cur = [w], len(w)
            else:
                chunk.append(w)
                cur += len(w) + 1
        if chunk:
            yield " ".join(chunk)

    url = "https://api.sarvam.ai/text-to-speech"
    headers = {
        "api-subscription-key": SARVAM_API_KEY,
        "Content-Type": "application/json",
    }

    audio_chunks = []
    for piece in _chunks(text.strip()[:2500]):
        payload = {
            "inputs":               [piece],
            "target_language_code": lang_code,
            "speaker":              speaker,
            "model":                "bulbul:v3",
            "speech_sample_rate":   24000,
            "pace":                 1.0,
        }
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=20)
            resp.raise_for_status()
            data = resp.json()
            b64_audio = data.get("audios", [""])[0]
            if b64_audio:
                audio_chunks.append(base64.b64decode(b64_audio))
        except Exception:
            return None

    if not audio_chunks:
        return None

    if len(audio_chunks) == 1:
        return audio_chunks[0]

    # Merge WAV chunks
    combined_pcm = b""
    params = None
    for raw in audio_chunks:
        with wave.open(io.BytesIO(raw)) as wf:
            if params is None:
                params = wf.getparams()
            combined_pcm += wf.readframes(wf.getnframes())

    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as wf:
        wf.setparams(params)
        wf.writeframes(combined_pcm)
    return out_buf.getvalue()


def get_tts_lang_code(language_display_name: str) -> str:
    """Maps a display name like 'Hindi (हिन्दी)' to its BCP-47 code, defaulting to en-IN."""
    return SARVAM_TTS_LANG_CODES.get(language_display_name, "en-IN")