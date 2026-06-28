import streamlit as st
from app_backend import (
    SUPPORTED_LANGUAGES,
    ENTITY_COLORS,
    smart_extract_text,
    highlight_entities,
    process_rag_pipeline,
    chatbot_respond,
    sarvam_tts,
    get_tts_lang_code,
    load_ner_pipeline,
    load_biobert_qa_pipeline,
)

# ==========================================
# PAGE CONFIG — must be first Streamlit call
# ==========================================
st.set_page_config(
    page_title="MedInsight — AI Medical Intelligence",
    layout="wide",
    page_icon="🔬",
    initial_sidebar_state="collapsed"
)

# ==========================================
# LOAD MODELS (cached)
# ==========================================
@st.cache_resource
def _load_ner():
    return load_ner_pipeline()

@st.cache_resource
def _load_biobert():
    return load_biobert_qa_pipeline()

ner_pipeline_model = _load_ner()
biobert_qa = _load_biobert()

# ==========================================
# SESSION STATE
# ==========================================
for key, val in {
    "role": None,
    "chat_history": [],
    "document_text": "",
    "vectorstore": None,
    "summary_generated": False,
    "summary_text": "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ==========================================
# GLOBAL CSS — New Design System
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Sora:wght@400;600;700;800&display=swap');

:root {
    /* Core palette */
    --ink:        #0D0F14;
    --surface-0:  #111318;
    --surface-1:  #181C24;
    --surface-2:  #1F2430;
    --surface-3:  #262D3D;
    --border:     rgba(255,255,255,0.07);
    --border-med: rgba(255,255,255,0.12);

    /* Accent — electric violet + cyan */
    --violet:     #7C5CFC;
    --violet-dim: rgba(124,92,252,0.15);
    --violet-glow:rgba(124,92,252,0.35);
    --cyan:       #22D3EE;
    --cyan-dim:   rgba(34,211,238,0.12);
    --green:      #10B981;
    --green-dim:  rgba(16,185,129,0.12);
    --amber:      #F59E0B;
    --amber-dim:  rgba(245,158,11,0.12);
    --rose:       #F43F5E;
    --rose-dim:   rgba(244,63,94,0.12);

    /* Role tints */
    --doc-a:   #7C5CFC;  --doc-b:   #5B8AF7;
    --pat-a:   #10B981;  --pat-b:   #06B6D4;
    --wrk-a:   #F59E0B;  --wrk-b:   #EC4899;

    --text-primary:   #F1F3F7;
    --text-secondary: #9AA3B5;
    --text-muted:     #5C6478;

    --radius-sm: 10px;
    --radius:    16px;
    --radius-lg: 22px;
    --radius-xl: 30px;

    --shadow-glow-v: 0 0 40px rgba(124,92,252,0.2);
    --shadow-glow-c: 0 0 40px rgba(34,211,238,0.15);
    --shadow-card:   0 4px 32px rgba(0,0,0,0.5);
    --shadow-md:     0 8px 48px rgba(0,0,0,0.6);
}

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background: var(--ink);
    color: var(--text-primary);
    -webkit-font-smoothing: antialiased;
}

#MainMenu, footer, header { visibility: hidden !important; }
.block-container { padding: 0 !important; max-width: 100% !important; }
div[data-testid="stSidebar"], section[data-testid="stSidebar"] { display: none !important; }

/* ─── TOPBAR ─────────────────────────────────────── */
.topbar {
    background: rgba(17,19,24,0.92);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border-bottom: 1px solid var(--border);
    padding: 0 48px;
    height: 62px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0;
    z-index: 1000;
}
.topbar-brand {
    display: flex;
    align-items: center;
    gap: 11px;
}
.topbar-logo {
    width: 36px; height: 36px;
    background: linear-gradient(135deg, var(--violet), var(--cyan));
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem;
    box-shadow: var(--shadow-glow-v);
}
.topbar-name {
    font-family: 'Sora', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.4px;
}
.topbar-name span { 
    background: linear-gradient(135deg, var(--violet), var(--cyan));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.topbar-chips { display: flex; gap: 7px; }
.topbar-chip {
    background: var(--surface-2);
    border: 1px solid var(--border-med);
    color: var(--text-secondary);
    padding: 4px 11px;
    border-radius: 20px;
    font-size: 0.68rem;
    font-weight: 500;
    letter-spacing: 0.2px;
}

/* ─── HERO ───────────────────────────────────────── */
.hero {
    min-height: 520px;
    background: var(--surface-0);
    position: relative;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 80px 40px 90px;
    text-align: center;
}
.hero-orb-1 {
    position: absolute;
    width: 520px; height: 520px;
    background: radial-gradient(circle, rgba(124,92,252,0.18) 0%, transparent 65%);
    top: -180px; right: -100px;
    border-radius: 50%;
    pointer-events: none;
}
.hero-orb-2 {
    position: absolute;
    width: 380px; height: 380px;
    background: radial-gradient(circle, rgba(34,211,238,0.12) 0%, transparent 65%);
    bottom: -140px; left: -60px;
    border-radius: 50%;
    pointer-events: none;
}
.hero-grid-lines {
    position: absolute; inset: 0;
    background-image: 
        linear-gradient(rgba(255,255,255,0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.025) 1px, transparent 1px);
    background-size: 60px 60px;
    pointer-events: none;
}
.hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: var(--violet-dim);
    border: 1px solid var(--violet-glow);
    color: #B8A4FF;
    padding: 6px 18px;
    border-radius: 30px;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 28px;
    animation: fadeUp 0.6s ease both;
    position: relative; z-index: 2;
}
.hero-h1 {
    font-family: 'Sora', sans-serif;
    font-size: 4rem;
    font-weight: 800;
    color: var(--text-primary);
    line-height: 1.08;
    letter-spacing: -1px;
    margin-bottom: 22px;
    animation: fadeUp 0.7s ease 0.1s both;
    position: relative; z-index: 2;
}
.hero-h1 .grad {
    background: linear-gradient(135deg, var(--violet) 0%, var(--cyan) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero-p {
    color: var(--text-secondary);
    font-size: 1.05rem;
    font-weight: 400;
    max-width: 520px;
    margin: 0 auto 52px;
    line-height: 1.85;
    animation: fadeUp 0.7s ease 0.2s both;
    position: relative; z-index: 2;
}
.hero-stats {
    display: flex;
    justify-content: center;
    gap: 56px;
    flex-wrap: wrap;
    animation: fadeUp 0.7s ease 0.3s both;
    position: relative; z-index: 2;
}
.hero-stat-num {
    font-family: 'Sora', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, var(--violet), var(--cyan));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1;
}
.hero-stat-lbl {
    color: var(--text-muted);
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-top: 5px;
}

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(18px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ─── ROLE SECTION ───────────────────────────────── */
.roles-wrap {
    background: var(--surface-1);
    padding: 70px 48px 90px;
    border-top: 1px solid var(--border);
}
.section-eyebrow {
    text-align: center;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--violet);
    margin-bottom: 10px;
}
.section-title {
    font-family: 'Sora', sans-serif;
    font-size: 2.3rem;
    font-weight: 700;
    color: var(--text-primary);
    text-align: center;
    margin-bottom: 8px;
    letter-spacing: -0.5px;
}
.section-sub {
    text-align: center;
    color: var(--text-secondary);
    font-size: 0.88rem;
    margin-bottom: 50px;
    font-weight: 400;
}

/* ─── ROLE CARDS ─────────────────────────────────── */
.rcard {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 32px 26px 26px;
    position: relative;
    overflow: hidden;
    transition: transform 0.3s ease, box-shadow 0.3s ease, border-color 0.3s ease;
    box-shadow: var(--shadow-card);
    height: 100%;
}
.rcard::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    border-radius: var(--radius-lg) var(--radius-lg) 0 0;
}
.rcard-doc::before  { background: linear-gradient(90deg, var(--doc-a), var(--doc-b)); }
.rcard-pat::before  { background: linear-gradient(90deg, var(--pat-a), var(--pat-b)); }
.rcard-wrk::before  { background: linear-gradient(90deg, var(--wrk-a), var(--wrk-b)); }

.rcard:hover { transform: translateY(-6px); box-shadow: var(--shadow-md); border-color: var(--border-med); }

.rcard-badge {
    position: absolute;
    top: 18px; right: 18px;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.6rem;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
}
.badge-doc { background: rgba(124,92,252,0.2); color: #B8A4FF; border: 1px solid rgba(124,92,252,0.3); }
.badge-pat { background: rgba(16,185,129,0.2); color: #6EE7B7; border: 1px solid rgba(16,185,129,0.3); }
.badge-wrk { background: rgba(245,158,11,0.2); color: #FCD34D; border: 1px solid rgba(245,158,11,0.3); }

.rcard-icon {
    width: 54px; height: 54px;
    border-radius: 14px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.6rem;
    margin-bottom: 18px;
}
.rcard-icon-doc { background: linear-gradient(135deg, rgba(124,92,252,0.25), rgba(91,138,247,0.15)); border: 1px solid rgba(124,92,252,0.3); }
.rcard-icon-pat { background: linear-gradient(135deg, rgba(16,185,129,0.25), rgba(6,182,212,0.15)); border: 1px solid rgba(16,185,129,0.3); }
.rcard-icon-wrk { background: linear-gradient(135deg, rgba(245,158,11,0.25), rgba(236,72,153,0.15)); border: 1px solid rgba(245,158,11,0.3); }

.rcard-title {
    font-family: 'Sora', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 8px;
    letter-spacing: -0.3px;
}
.rcard-desc {
    color: var(--text-secondary);
    font-size: 0.83rem;
    line-height: 1.75;
    margin-bottom: 22px;
    font-weight: 400;
}
.rcard-feats { list-style: none; margin-bottom: 28px; }
.rcard-feats li {
    font-size: 0.79rem;
    color: var(--text-secondary);
    padding: 7px 0;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 9px;
}
.rcard-feats li:last-child { border-bottom: none; }
.rcard-check {
    width: 18px; height: 18px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.6rem;
    font-weight: 800;
    flex-shrink: 0;
}
.check-doc { background: rgba(124,92,252,0.2); color: #B8A4FF; }
.check-pat { background: rgba(16,185,129,0.2); color: #6EE7B7; }
.check-wrk { background: rgba(245,158,11,0.2); color: #FCD34D; }

/* ─── APP HEADER ─────────────────────────────────── */
.app-header {
    padding: 22px 48px;
    display: flex;
    align-items: center;
    gap: 18px;
    border-bottom: 1px solid var(--border);
    position: relative;
    overflow: hidden;
}
.app-header::after {
    content: '';
    position: absolute; inset: 0;
    background: linear-gradient(135deg, rgba(124,92,252,0.08), transparent 60%);
    pointer-events: none;
}
.app-header-doc { background: linear-gradient(135deg, #0D0F20, #111827); }
.app-header-pat { background: linear-gradient(135deg, #0A1B14, #0D1F1A); }
.app-header-wrk { background: linear-gradient(135deg, #1A100A, #1A1208); }

.app-header-icon {
    width: 52px; height: 52px;
    border-radius: 14px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.6rem;
    position: relative; z-index: 1;
}
.icon-doc { background: linear-gradient(135deg, rgba(124,92,252,0.3), rgba(91,138,247,0.2)); border: 1px solid rgba(124,92,252,0.4); }
.icon-pat { background: linear-gradient(135deg, rgba(16,185,129,0.3), rgba(6,182,212,0.2)); border: 1px solid rgba(16,185,129,0.4); }
.icon-wrk { background: linear-gradient(135deg, rgba(245,158,11,0.3), rgba(236,72,153,0.2)); border: 1px solid rgba(245,158,11,0.4); }

.app-header-title {
    font-family: 'Sora', sans-serif;
    font-size: 1.5rem;
    color: var(--text-primary);
    font-weight: 700;
    letter-spacing: -0.4px;
    position: relative; z-index: 1;
}
.app-header-sub { color: var(--text-muted); font-size: 0.77rem; margin-top: 3px; position: relative; z-index: 1; }

/* ─── PAGE BODY ──────────────────────────────────── */
.page-body { padding: 30px 48px; max-width: 1440px; margin: 0 auto; }

/* ─── DISCLAIMER ─────────────────────────────────── */
.disclaimer {
    background: var(--amber-dim);
    border: 1px solid rgba(245,158,11,0.25);
    border-left: 3px solid var(--amber);
    border-radius: var(--radius-sm);
    padding: 12px 16px;
    font-size: 0.79rem;
    color: #FCD34D;
    margin-bottom: 20px;
    line-height: 1.6;
}
.disclaimer-worker {
    background: rgba(124,92,252,0.1);
    border-left-color: var(--violet);
    color: #B8A4FF;
}

/* ─── UPLOAD CARD ────────────────────────────────── */
.upload-card {
    background: var(--surface-2);
    border: 1.5px dashed var(--border-med);
    border-radius: var(--radius);
    padding: 36px 28px;
    text-align: center;
    margin-bottom: 20px;
    transition: all 0.25s ease;
    cursor: pointer;
}
.upload-card:hover { border-color: var(--violet); background: var(--violet-dim); }
.upload-icon { font-size: 2.4rem; margin-bottom: 10px; display: block; }
.upload-title {
    font-family: 'Sora', sans-serif;
    font-size: 1.1rem;
    color: var(--text-primary);
    font-weight: 600;
    margin-bottom: 5px;
    letter-spacing: -0.2px;
}
.upload-fmt { color: var(--text-muted); font-size: 0.73rem; }

.upload-card-pat:hover  { border-color: var(--green); background: var(--green-dim); }
.upload-card-wrk:hover  { border-color: var(--amber); background: var(--amber-dim); }

/* ─── SUCCESS BANNER ─────────────────────────────── */
.success-banner {
    background: var(--green-dim);
    border: 1px solid rgba(16,185,129,0.3);
    border-left: 3px solid var(--green);
    border-radius: var(--radius-sm);
    padding: 10px 16px;
    color: #6EE7B7;
    font-size: 0.81rem;
    margin-bottom: 20px;
    font-weight: 500;
}

/* ─── STATS ROW (Doctor) ─────────────────────────── */
.stats-row {
    display: grid;
    grid-template-columns: repeat(4,1fr);
    gap: 12px;
    margin-bottom: 22px;
}
.stat-box {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 16px;
    text-align: center;
}
.stat-num {
    font-family: 'Sora', sans-serif;
    font-size: 1.6rem;
    background: linear-gradient(135deg, var(--violet), var(--cyan));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-weight: 800;
    line-height: 1;
}
.stat-lbl { color: var(--text-muted); font-size: 0.65rem; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }

/* ─── PANEL ──────────────────────────────────────── */
.panel {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
    box-shadow: var(--shadow-card);
    margin-bottom: 20px;
}
.panel-head {
    padding: 14px 20px;
    display: flex;
    align-items: center;
    gap: 10px;
    border-bottom: 1px solid var(--border);
}
.panel-head-doc { background: linear-gradient(135deg, #0D0F20, #111827); }
.panel-head-pat { background: linear-gradient(135deg, #0A1B14, #0D1F1A); }
.panel-head-wrk { background: linear-gradient(135deg, #1A1005, #1A1208); }

.panel-head-title {
    font-family: 'Sora', sans-serif;
    color: var(--text-primary);
    font-size: 0.95rem;
    font-weight: 600;
}
.panel-head-badge {
    margin-left: auto;
    background: var(--violet-dim);
    border: 1px solid var(--violet-glow);
    color: #B8A4FF;
    padding: 2px 9px;
    border-radius: 20px;
    font-size: 0.62rem;
    font-weight: 600;
}
.panel-body {
    padding: 20px;
    min-height: 340px;
    max-height: 460px;
    overflow-y: auto;
    font-size: 0.87rem;
    line-height: 1.85;
    color: var(--text-secondary);
    background: var(--surface-2);
}
.panel-body::-webkit-scrollbar { width: 4px; }
.panel-body::-webkit-scrollbar-track { background: var(--surface-1); }
.panel-body::-webkit-scrollbar-thumb { background: var(--surface-3); border-radius: 4px; }

.panel-body-patient { font-size: 0.97rem; line-height: 2; }
.panel-body-worker  { font-size: 1rem; line-height: 2.1; }

/* ─── INFO CARDS (Patient/Worker) ────────────────── */
.info-card {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 20px;
    margin-bottom: 14px;
}
.info-card-pat { border-left: 3px solid var(--green); }
.info-card-wrk { border-left: 3px solid var(--amber); }
.info-card-title {
    font-family: 'Sora', sans-serif;
    font-size: 0.9rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 8px;
}
.info-card-body { color: var(--text-secondary); font-size: 0.82rem; line-height: 1.7; }

/* ─── TTS BAR ────────────────────────────────────── */
.tts-bar {
    background: var(--surface-1);
    border-top: 1px solid var(--border);
    padding: 10px 20px;
    display: flex;
    align-items: center;
    gap: 12px;
}
.tts-hint { color: var(--text-muted); font-size: 0.68rem; margin-left: auto; }

/* ─── LEGEND BAR ─────────────────────────────────── */
.legend-bar {
    background: var(--surface-1);
    border-top: 1px solid var(--border);
    padding: 8px 20px;
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
}
.legend-chip {
    padding: 2px 9px;
    border-radius: 20px;
    font-size: 0.65rem;
    font-weight: 500;
    border: 1px solid rgba(255,255,255,0.06);
    white-space: nowrap;
    color: #111;
}

/* ─── DOCTOR NOTE ────────────────────────────────── */
.doctor-note {
    background: var(--violet-dim);
    border: 1px solid rgba(124,92,252,0.2);
    border-left: 3px solid var(--violet);
    border-radius: var(--radius-sm);
    padding: 12px 16px;
    margin-top: 18px;
    font-size: 0.79rem;
    color: #B8A4FF;
    line-height: 1.65;
}

/* ─── CHAT ───────────────────────────────────────── */
.chat-wrap {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    overflow: hidden;
    box-shadow: var(--shadow-card);
    margin-top: 28px;
}
.chat-head {
    padding: 16px 22px;
    display: flex;
    align-items: center;
    gap: 14px;
    border-bottom: 1px solid var(--border);
}
.chat-head-doc { background: linear-gradient(135deg, #0D0F20, #111827); }
.chat-head-pat { background: linear-gradient(135deg, #0A1B14, #0D1F1A); }
.chat-head-wrk { background: linear-gradient(135deg, #1A1005, #1A1208); }

.chat-head-icon {
    width: 40px; height: 40px;
    border-radius: 11px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem;
    border: 1px solid var(--border-med);
    background: var(--surface-3);
}
.chat-head-title { font-family: 'Sora', sans-serif; color: var(--text-primary); font-size: 1.05rem; font-weight: 700; }
.chat-head-sub   { color: var(--text-muted); font-size: 0.68rem; margin-top: 2px; }

.chat-locked { padding: 44px 32px; text-align: center; }
.chat-locked-icon { font-size: 3rem; margin-bottom: 14px; display: block; opacity: 0.4; }
.chat-locked-title { font-family: 'Sora', sans-serif; font-size: 1.2rem; color: var(--text-primary); margin-bottom: 7px; font-weight: 600; }
.chat-locked-sub { color: var(--text-muted); font-size: 0.81rem; line-height: 1.65; }
.chat-locked-steps { display: flex; justify-content: center; gap: 22px; margin-top: 22px; flex-wrap: wrap; }
.chat-step { display: flex; align-items: center; gap: 7px; font-size: 0.77rem; color: var(--violet); font-weight: 500; }
.chat-step-num {
    width: 22px; height: 22px;
    background: var(--violet-dim);
    border: 1px solid var(--violet-glow);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.65rem;
    font-weight: 700;
    color: #B8A4FF;
}
.chat-body { padding: 16px 22px; }

/* ─── FOOTER ─────────────────────────────────────── */
.footer {
    background: var(--surface-0);
    border-top: 1px solid var(--border);
    color: var(--text-muted);
    text-align: center;
    padding: 26px 48px;
    font-size: 0.72rem;
    margin-top: 60px;
    letter-spacing: 0.2px;
}
.footer strong { color: var(--text-secondary); }
.footer-sep { color: var(--border-med); margin: 0 8px; }

/* ─── STREAMLIT OVERRIDES ────────────────────────── */
.stSelectbox > div > div {
    border-radius: var(--radius-sm) !important;
    border-color: var(--border-med) !important;
    background: var(--surface-2) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.85rem !important;
}
.stFileUploader > div {
    border-radius: var(--radius) !important;
    border-color: var(--border-med) !important;
    background: var(--surface-2) !important;
}
.stButton > button {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    border-radius: 40px !important;
    border: none !important;
    padding: 10px 24px !important;
    font-size: 0.83rem !important;
    transition: all 0.2s ease !important;
    background: linear-gradient(135deg, var(--violet), #5B8AF7) !important;
    color: white !important;
    box-shadow: 0 4px 20px rgba(124,92,252,0.35) !important;
}
.stButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 28px rgba(124,92,252,0.45) !important;
}
.stChatMessage { border-radius: 12px !important; margin-bottom: 8px !important; background: var(--surface-3) !important; }
.stSpinner > div { border-top-color: var(--violet) !important; }
div[data-testid="stChatInput"] > div {
    background: var(--surface-3) !important;
    border-radius: 14px !important;
    border-color: var(--border-med) !important;
}
.stInfo { background: var(--violet-dim) !important; color: #B8A4FF !important; border-color: rgba(124,92,252,0.25) !important; border-radius: 10px !important; }
.stWarning { background: var(--amber-dim) !important; color: #FCD34D !important; border-radius: 10px !important; }
.stError { background: var(--rose-dim) !important; color: #FDA4AF !important; border-radius: 10px !important; }

@media (max-width: 900px) {
    .hero { padding: 50px 20px 60px; }
    .hero-h1 { font-size: 2.5rem; }
    .roles-wrap { padding: 50px 16px; }
    .page-body { padding: 20px 16px; }
    .stats-row { grid-template-columns: repeat(2,1fr); }
    .topbar { padding: 0 20px; }
    .app-header { padding: 18px 20px; }
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# SHARED TOPBAR
# ==========================================
st.markdown("""
<div class="topbar">
    <div class="topbar-brand">
        <div class="topbar-logo">🔬</div>
        <div class="topbar-name">Med<span>Insight</span></div>
    </div>
    <div class="topbar-chips">
        <span class="topbar-chip">🔒 Privacy-First</span>
        <span class="topbar-chip">🇮🇳 11 Languages</span>
        <span class="topbar-chip">🧬 BioBERT</span>
        <span class="topbar-chip">⚡ Groq</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# HELPERS
# ==========================================
def role_class(role):
    return {"Doctor": "doc", "Patient": "pat", "Other": "wrk"}.get(role, "doc")

def render_tts(text: str, lang_code: str, key_suffix: str, role: str):
    st.markdown('<div class="tts-bar">', unsafe_allow_html=True)
    btn_col, hint_col = st.columns([3, 5])
    with btn_col:
        label = "🔊 Read Aloud" if role != "Patient" else "🔊 Listen to this"
        if st.button(label, key=f"tts_{key_suffix}"):
            with st.spinner("Generating voice…"):
                audio_bytes = sarvam_tts(text, lang_code)
            if audio_bytes:
                st.audio(audio_bytes, format="audio/wav", autoplay=True)
            else:
                st.error("Could not generate audio. Check your Sarvam API key.")
    with hint_col:
        st.markdown('<span class="tts-hint">🇮🇳 Sarvam Bulbul V3</span>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

def render_footer():
    st.markdown("""
    <div class="footer">
        <strong>MedInsight</strong>
        <span class="footer-sep">·</span>
        AI-Powered Medical Report Intelligence
        <span class="footer-sep">·</span>
        Built for India 🇮🇳
        <span class="footer-sep">·</span>
        No data stored · 100% In-Memory Privacy
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# LANDING PAGE
# ==========================================
def render_landing():
    st.markdown("""
    <div class="hero">
        <div class="hero-grid-lines"></div>
        <div class="hero-orb-1"></div>
        <div class="hero-orb-2"></div>
        <div class="hero-tag">✦ AI-POWERED &nbsp;·&nbsp; PRIVACY-FIRST &nbsp;·&nbsp; MADE FOR INDIA</div>
        <div class="hero-h1">Your Medical Report,<br><span class="grad">Decoded Instantly</span></div>
        <div class="hero-p">
            Upload any medical report — typed or scanned — and receive AI-powered
            summaries in your own language, complete with voice readout.
        </div>
        <div class="hero-stats">
            <div>
                <div class="hero-stat-num">11</div>
                <div class="hero-stat-lbl">Languages</div>
            </div>
            <div>
                <div class="hero-stat-num">100%</div>
                <div class="hero-stat-lbl">Private</div>
            </div>
            <div>
                <div class="hero-stat-num">3</div>
                <div class="hero-stat-lbl">Role Profiles</div>
            </div>
            <div>
                <div class="hero-stat-num">OCR</div>
                <div class="hero-stat-lbl">Scanned Docs</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="roles-wrap">
        <div class="section-eyebrow">✦ CHOOSE YOUR EXPERIENCE</div>
        <div class="section-title">Who Are You?</div>
        <div class="section-sub">Select your role to unlock a tailored AI experience built just for you</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="large")

    with c1:
        st.markdown("""
        <div class="rcard rcard-doc">
            <span class="rcard-badge badge-doc">Clinical</span>
            <div class="rcard-icon rcard-icon-doc">🩺</div>
            <div class="rcard-title">Doctor / Clinician</div>
            <div class="rcard-desc">
                Full clinical dashboard with medical terminology, differential support,
                BioBERT NER entity extraction, and reference range analysis.
            </div>
            <ul class="rcard-feats">
                <li><span class="rcard-check check-doc">✓</span>Medical terminology preserved</li>
                <li><span class="rcard-check check-doc">✓</span>Lab abnormalities + reference ranges</li>
                <li><span class="rcard-check check-doc">✓</span>Differential diagnosis support</li>
                <li><span class="rcard-check check-doc">✓</span>Follow-up action points</li>
                <li><span class="rcard-check check-doc">✓</span>BioBERT entity extraction</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Enter as Doctor →", key="btn_doctor", use_container_width=True):
            st.session_state.role = "Doctor"
            st.rerun()

    with c2:
        st.markdown("""
        <div class="rcard rcard-pat">
            <span class="rcard-badge badge-pat">Patient</span>
            <div class="rcard-icon rcard-icon-pat">🙋</div>
            <div class="rcard-title">Patient</div>
            <div class="rcard-desc">
                Simple, warm explanations of your test results in plain language —
                no confusing jargon, just clarity and reassurance you can understand.
            </div>
            <ul class="rcard-feats">
                <li><span class="rcard-check check-pat">✓</span>Plain everyday language</li>
                <li><span class="rcard-check check-pat">✓</span>Abnormal values explained simply</li>
                <li><span class="rcard-check check-pat">✓</span>Warm, reassuring tone</li>
                <li><span class="rcard-check check-pat">✓</span>Listen to your report aloud</li>
                <li><span class="rcard-check check-pat">✓</span>Ask questions in your language</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Enter as Patient →", key="btn_patient", use_container_width=True):
            st.session_state.role = "Patient"
            st.rerun()

    with c3:
        st.markdown("""
        <div class="rcard rcard-wrk">
            <span class="rcard-badge badge-wrk">Community</span>
            <div class="rcard-icon rcard-icon-wrk">🏥</div>
            <div class="rcard-title">ASHA / Health Worker</div>
            <div class="rcard-desc">
                Simple community-friendly summaries for ASHA workers and rural health
                staff — easy to explain to patients in regional languages.
            </div>
            <ul class="rcard-feats">
                <li><span class="rcard-check check-wrk">✓</span>Very simple everyday language</li>
                <li><span class="rcard-check check-wrk">✓</span>Regional language support</li>
                <li><span class="rcard-check check-wrk">✓</span>Easy-to-explain format</li>
                <li><span class="rcard-check check-wrk">✓</span>Read aloud for patients</li>
                <li><span class="rcard-check check-wrk">✓</span>Rural healthcare focused</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Enter as Health Worker →", key="btn_other", use_container_width=True):
            st.session_state.role = "Other"
            st.rerun()

    render_footer()


# ==========================================
# APP PAGE — Doctor UI
# ==========================================
def render_doctor_page(target_language, ocr_language, tts_lang):
    if not st.session_state.get("document_text"):
        st.markdown("""
        <div class="upload-card">
            <span class="upload-icon">📂</span>
            <div class="upload-title">Upload Patient's Medical Report</div>
            <div class="upload-fmt">PDF · PNG · JPG · TIFF · BMP · WEBP &nbsp;|&nbsp; Scanned images auto-processed via OCR</div>
        </div>
        """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload medical report",
        type=["pdf","png","jpg","jpeg","tiff","bmp","webp"],
        label_visibility="collapsed"
    )

    if uploaded_file:
        with st.spinner("🔍 Extracting & analyzing text…"):
            document_text, method = smart_extract_text(uploaded_file, ocr_lang=ocr_language)

        if not document_text.strip():
            st.error("❌ Could not extract text. Check file quality or try a different OCR language.")
        else:
            method_label = {
                "normal_pdf": "📄 Standard PDF",
                "ocr_pdf":    "🔍 OCR — Scanned PDF",
                "ocr_image":  "🔍 OCR — Image"
            }.get(method, "Processed")
            st.markdown(f'<div class="success-banner">✅ File processed · <strong>{method_label}</strong> · No data saved</div>', unsafe_allow_html=True)
            st.session_state.document_text = document_text

            wc = len(document_text.split())
            st.markdown(f"""
            <div class="stats-row">
                <div class="stat-box"><div class="stat-num">{wc}</div><div class="stat-lbl">Words</div></div>
                <div class="stat-box"><div class="stat-num">{len(document_text)}</div><div class="stat-lbl">Characters</div></div>
                <div class="stat-box"><div class="stat-num">~{max(1, len(document_text)//2000)}</div><div class="stat-lbl">Pages Est.</div></div>
                <div class="stat-box"><div class="stat-num">{method_label.split()[0]}</div><div class="stat-lbl">Method</div></div>
            </div>
            """, unsafe_allow_html=True)

            col1, col2 = st.columns(2, gap="large")

            with col1:
                st.markdown("""
                <div class="panel">
                    <div class="panel-head panel-head-doc">
                        <span>🧬</span>
                        <div class="panel-head-title">Clinical Entity Extraction</div>
                        <div class="panel-head-badge">BioBERT NER</div>
                    </div>
                """, unsafe_allow_html=True)
                with st.spinner("Running BioBERT NER…"):
                    sample = document_text[:1500]
                    if ner_pipeline_model:
                        entities = ner_pipeline_model(sample)
                        vtext = highlight_entities(sample, entities)
                    else:
                        vtext = sample
                        st.warning("NER model unavailable.")
                    st.markdown(f'<div class="panel-body" style="font-family:monospace;font-size:12px;">{vtext.replace(chr(10),"<br>")}</div>', unsafe_allow_html=True)
                legend = " ".join([
                    f'<span class="legend-chip" style="background:{c};">{g}</span>'
                    for g, c in list(ENTITY_COLORS.items())[:8]
                ])
                st.markdown(f'<div class="legend-bar">{legend}</div></div>', unsafe_allow_html=True)

            with col2:
                st.markdown("""
                <div class="panel">
                    <div class="panel-head panel-head-doc">
                        <span>📋</span>
                        <div class="panel-head-title">Clinical Summary</div>
                        <div class="panel-head-badge">RAG · Llama-3</div>
                    </div>
                """, unsafe_allow_html=True)
                with st.spinner(f"Generating clinical summary in {target_language}…"):
                    try:
                        summary, vectorstore = process_rag_pipeline(document_text, target_language, "Doctor")
                        st.session_state.vectorstore = vectorstore
                        st.session_state.summary_generated = True
                        st.session_state.summary_text = summary
                        st.markdown(f'<div class="panel-body">{summary.replace(chr(10),"<br>")}</div>', unsafe_allow_html=True)
                        st.markdown('</div>', unsafe_allow_html=True)
                        render_tts(summary, tts_lang, "doc_summary", "Doctor")
                    except Exception as e:
                        st.error(f"Pipeline error: {e}")
                        st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="doctor-note"><strong>⚕️ Clinical Note · </strong>AI-generated decision support only. Always verify against original lab values and apply clinical judgment. Does not replace professional diagnosis.</div>', unsafe_allow_html=True)


# ==========================================
# APP PAGE — Patient UI
# ==========================================
def render_patient_page(target_language, ocr_language, tts_lang):
    st.markdown("""
    <div class="disclaimer">
        ⚠️ <strong>Please note:</strong> This AI summary is for information only.
        Always talk to your doctor about your health.
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.get("document_text"):
        st.markdown("""
        <div class="upload-card upload-card-pat">
            <span class="upload-icon">📋</span>
            <div class="upload-title">Upload Your Medical Report</div>
            <div class="upload-fmt">PDF, image, or scanned copy — we handle it all</div>
        </div>
        """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload your report",
        type=["pdf","png","jpg","jpeg","tiff","bmp","webp"],
        label_visibility="collapsed"
    )

    if uploaded_file:
        with st.spinner("Reading your report…"):
            document_text, method = smart_extract_text(uploaded_file, ocr_lang=ocr_language)

        if not document_text.strip():
            st.error("❌ We couldn't read this file. Try uploading a clearer copy.")
        else:
            st.markdown('<div class="success-banner">✅ Your report is ready · Your data is safe and never stored</div>', unsafe_allow_html=True)
            st.session_state.document_text = document_text

            col1, col2 = st.columns([3, 2], gap="large")

            with col1:
                st.markdown("""
                <div class="panel">
                    <div class="panel-head panel-head-pat">
                        <span>💚</span>
                        <div class="panel-head-title">Your Health Summary</div>
                        <div class="panel-head-badge">AI · Simple Language</div>
                    </div>
                """, unsafe_allow_html=True)
                with st.spinner("Understanding your report…"):
                    try:
                        summary, vectorstore = process_rag_pipeline(document_text, target_language, "Patient")
                        st.session_state.vectorstore = vectorstore
                        st.session_state.summary_generated = True
                        st.session_state.summary_text = summary
                        st.markdown(f'<div class="panel-body panel-body-patient">{summary.replace(chr(10),"<br>")}</div>', unsafe_allow_html=True)
                        st.markdown('</div>', unsafe_allow_html=True)
                        render_tts(summary, tts_lang, "pat_summary", "Patient")
                    except Exception as e:
                        st.error(f"Something went wrong: {e}")
                        st.markdown('</div>', unsafe_allow_html=True)

            with col2:
                st.markdown("""
                <div class="info-card info-card-pat">
                    <div class="info-card-title">💡 What this means for you</div>
                    <div class="info-card-body">Your summary explains what the numbers in your report mean and if anything needs attention. It does <strong>not</strong> replace your doctor's advice.</div>
                </div>
                <div class="info-card info-card-pat">
                    <div class="info-card-title">🔒 Your Privacy</div>
                    <div class="info-card-body">Your report is only in your browser's memory. It is <strong>never saved</strong> to any server.</div>
                </div>
                <div class="info-card info-card-pat">
                    <div class="info-card-title">💬 Have Questions?</div>
                    <div class="info-card-body">Use the chat below to ask anything about your report in simple words!</div>
                </div>
                """, unsafe_allow_html=True)


# ==========================================
# APP PAGE — ASHA / Health Worker UI
# ==========================================
def render_worker_page(target_language, ocr_language, tts_lang):
    st.markdown("""
    <div class="disclaimer disclaimer-worker">
        ℹ️ <strong>For health workers:</strong> This tool gives you a simple summary to help explain reports to patients.
        Always refer patients to a qualified doctor for diagnosis and treatment.
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.get("document_text"):
        st.markdown("""
        <div class="upload-card upload-card-wrk">
            <span class="upload-icon">📤</span>
            <div class="upload-title">Upload Patient's Report</div>
            <div class="upload-fmt">PDF · Image · Scanned copy — all supported</div>
        </div>
        """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload patient report",
        type=["pdf","png","jpg","jpeg","tiff","bmp","webp"],
        label_visibility="collapsed"
    )

    if uploaded_file:
        with st.spinner("Reading the report…"):
            document_text, method = smart_extract_text(uploaded_file, ocr_lang=ocr_language)

        if not document_text.strip():
            st.error("❌ Could not read this file. Try a clearer image.")
        else:
            st.markdown('<div class="success-banner">✅ Report processed · Safe to use</div>', unsafe_allow_html=True)
            st.session_state.document_text = document_text

            col1, col2 = st.columns([3, 2], gap="large")

            with col1:
                st.markdown("""
                <div class="panel">
                    <div class="panel-head panel-head-wrk">
                        <span>🏥</span>
                        <div class="panel-head-title">Simple Community Summary</div>
                        <div class="panel-head-badge">Easy Language</div>
                    </div>
                """, unsafe_allow_html=True)
                with st.spinner("Creating easy summary…"):
                    try:
                        summary, vectorstore = process_rag_pipeline(document_text, target_language, "Other")
                        st.session_state.vectorstore = vectorstore
                        st.session_state.summary_generated = True
                        st.session_state.summary_text = summary
                        st.markdown(f'<div class="panel-body panel-body-worker">{summary.replace(chr(10),"<br>")}</div>', unsafe_allow_html=True)
                        st.markdown('</div>', unsafe_allow_html=True)
                        render_tts(summary, tts_lang, "wkr_summary", "Other")
                    except Exception as e:
                        st.error(f"Error: {e}")
                        st.markdown('</div>', unsafe_allow_html=True)

            with col2:
                st.markdown("""
                <div class="info-card info-card-wrk">
                    <div class="info-card-title">📢 How to use this</div>
                    <div class="info-card-body">Read the summary out loud to the patient using the Listen button. Use their language so they understand better.</div>
                </div>
                <div class="info-card info-card-wrk">
                    <div class="info-card-title">❓ If patient has questions</div>
                    <div class="info-card-body">Use the Chat section below to get simple answers you can share with the patient.</div>
                </div>
                <div class="info-card info-card-wrk">
                    <div class="info-card-title">🔒 Data Safety</div>
                    <div class="info-card-body">No report data is saved. It stays only in your device's memory.</div>
                </div>
                """, unsafe_allow_html=True)


# ==========================================
# CHATBOT (shared, role-aware)
# ==========================================
def render_chatbot(role, tts_lang):
    rc = role_class(role)
    chat_titles = {
        "Doctor":  ("💬 Clinical Q&A Assistant", "BioBERT + Groq RAG · Ask clinical questions"),
        "Patient": ("💬 Ask Me Anything",         "Ask anything about your report in simple words"),
        "Other":   ("💬 Health Worker Chat",       "Ask questions to explain better to your patients"),
    }
    title, sub = chat_titles.get(role, chat_titles["Patient"])

    st.markdown(f"""
    <div class="chat-wrap">
        <div class="chat-head chat-head-{rc}">
            <div class="chat-head-icon">💬</div>
            <div>
                <div class="chat-head-title">{title}</div>
                <div class="chat-head-sub">{sub}</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    if not st.session_state.summary_generated or not st.session_state.vectorstore:
        st.markdown("""
        <div class="chat-locked">
            <span class="chat-locked-icon">🔒</span>
            <div class="chat-locked-title">Chat unlocks after report upload</div>
            <div class="chat-locked-sub">Upload your report above to start chatting with the AI.</div>
            <div class="chat-locked-steps">
                <div class="chat-step"><div class="chat-step-num">1</div> Upload report</div>
                <div class="chat-step"><div class="chat-step-num">2</div> AI summarizes</div>
                <div class="chat-step"><div class="chat-step-num">3</div> Chat unlocks ✓</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="chat-body">', unsafe_allow_html=True)
        placeholders = {
            "Doctor":  "Ask a clinical question (e.g., 'What are the critical values?')",
            "Patient": "Ask anything (e.g., 'What does high sugar mean for me?')",
            "Other":   "Ask a question (e.g., 'What should I tell the patient about this?')",
        }

        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                with st.chat_message("user"):
                    st.markdown(msg["content"])
            else:
                avatar = "🩺" if role == "Doctor" else ("💚" if role == "Patient" else "🏥")
                with st.chat_message("assistant", avatar=avatar):
                    st.markdown(msg["content"])
                    if msg == st.session_state.chat_history[-1]:
                        render_tts(msg["content"], tts_lang, f"chat_{len(st.session_state.chat_history)}", role)

        target_lang = st.session_state.get("_target_lang", "English")
        user_q = st.chat_input(placeholders.get(role, "Ask about your report…"))
        if user_q:
            st.session_state.chat_history.append({"role": "user", "content": user_q})
            with st.spinner("Finding answer…"):
                try:
                    ans, eng = chatbot_respond(
                        user_q, st.session_state.document_text,
                        st.session_state.vectorstore, target_lang,
                        st.session_state.chat_history, role
                    )
                    st.session_state.chat_history.append({"role": "assistant", "content": ans, "engine": eng})
                    st.rerun()
                except Exception as e:
                    st.error(f"Chat error: {e}")

        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat"):
                st.session_state.chat_history = []
                st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ==========================================
# APP PAGE ROUTER
# ==========================================
def render_app_page():
    role = st.session_state.role
    rc = role_class(role)

    cfg = {
        "Doctor":  {"icon": "🩺", "icon_cls": "icon-doc", "hdr": "app-header-doc", "title": "Clinical Dashboard",        "sub": "Structured summaries with medical precision"},
        "Patient": {"icon": "🙋", "icon_cls": "icon-pat", "hdr": "app-header-pat", "title": "Your Health Report",         "sub": "Understanding your results, clearly and warmly"},
        "Other":   {"icon": "🏥", "icon_cls": "icon-wrk", "hdr": "app-header-wrk", "title": "Community Health Assistant", "sub": "Simple summaries for patients in any language"},
    }[role]

    st.markdown(f"""
    <div class="app-header {cfg['hdr']}">
        <div class="app-header-icon {cfg['icon_cls']}">{cfg['icon']}</div>
        <div>
            <div class="app-header-title">{cfg['title']}</div>
            <div class="app-header-sub">{cfg['sub']}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="page-body">', unsafe_allow_html=True)

    # Settings row
    back_col, lang_col, ocr_col, extra_col = st.columns([1, 3, 2, 2])
    with back_col:
        if st.button("← Back"):
            for k in ["role","summary_generated","chat_history","vectorstore","document_text","summary_text"]:
                st.session_state[k] = (
                    [] if k == "chat_history" else
                    (None if k in ["role","vectorstore"] else
                     (False if k == "summary_generated" else ""))
                )
            st.rerun()

    with lang_col:
        lang_label = (
            "🌐 Summary Language" if role == "Doctor"
            else ("🌐 Your Language" if role == "Patient" else "🌐 Patient's Language")
        )
        target_language = st.selectbox(lang_label, SUPPORTED_LANGUAGES, index=0)
        st.session_state["_target_lang"] = target_language

    with ocr_col:
        ocr_language = st.selectbox(
            "🔍 OCR Language",
            ["eng","hin","mar+eng","tel","tam","ben","guj","kan","mal","pan"]
        )

    with extra_col:
        if role == "Doctor":
            st.selectbox("📋 Report Type", ["Auto-Detect","Blood Test","Radiology","Pathology","Discharge Summary","Prescription"])
        elif role == "Patient":
            st.markdown("<br>", unsafe_allow_html=True)
            st.info("📖 Your report will be explained in simple words")
        else:
            st.markdown("<br>", unsafe_allow_html=True)
            st.info("🗣️ Summary will be easy to explain to patients")

    tts_lang = get_tts_lang_code(target_language)

    # Role-specific content
    if role == "Doctor":
        render_doctor_page(target_language, ocr_language, tts_lang)
    elif role == "Patient":
        render_patient_page(target_language, ocr_language, tts_lang)
    else:
        render_worker_page(target_language, ocr_language, tts_lang)

    render_chatbot(role, tts_lang)

    st.markdown('</div>', unsafe_allow_html=True)
    render_footer()


# ==========================================
# ROUTER
# ==========================================
if st.session_state.role is None:
    render_landing()
else:
    render_app_page()