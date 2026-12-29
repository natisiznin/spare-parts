"""Presentation-only styling for the PlantDesk archive workbench."""
from pathlib import Path
import base64
import streamlit as st

_ASSET_DIR = Path(__file__).resolve().parents[1] / "assets"


@st.cache_data(show_spinner=False)
def _art_url() -> str:
    art = _ASSET_DIR / "plantdesk-engraving.webp"
    if not art.is_file():
        return ""
    return "data:image/webp;base64," + base64.b64encode(art.read_bytes()).decode("ascii")


def apply_theme() -> None:
    art = _art_url()
    art_bg = f'url("{art}")' if art else 'radial-gradient(ellipse at 70% 50%, #684628 0%, #202523 45%, transparent 72%)'
    css = """
    <style>
    :root { --ink:#141917; --panel:#1b211e; --line:#3a413a; --paper:#eee8d9;
      --muted:#a5aaa0; --amber:#e6b173; --sage:#a7b49a; }
    .stApp { background: var(--ink); color:var(--paper); }
    [data-testid="stHeader"] {background:rgba(20,25,23,.97);}
    [data-testid="stToolbar"] {color:var(--muted);}
    [data-testid="stAppViewContainer"] .block-container {
      padding-top: 3.3rem; padding-bottom: 2.5rem; max-width: 1550px;
    }
    [data-testid="stSidebar"] {background:#101512;border-right:1px solid var(--line);}
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top:1.25rem;}
    [data-testid="stSidebar"] h3 {font-size:.95rem;letter-spacing:.03em;}
    .pd-brand {display:flex;align-items:center;gap:12px;padding:12px 0 18px;}
    .pd-mark {width:39px;height:39px;border:1px solid #c39766;display:grid;place-items:center;
      color:var(--amber);font-family:Georgia,serif;font-size:1.5rem;transform:rotate(-3deg);
      box-shadow:inset 0 0 0 4px #101512,inset 0 0 0 5px #59462f;}
    .pd-brand strong {display:block;font-family:Georgia,serif;font-size:1.5rem;letter-spacing:-.04em;font-weight:normal;}
    .pd-brand small {color:var(--muted);display:block;font:10px/1.5 ui-monospace,monospace;letter-spacing:.12em;text-transform:uppercase;}
    .pd-sidebar-label {color:var(--amber);letter-spacing:.12em;font:10px/1.7 ui-monospace,monospace;text-transform:uppercase;margin:15px 0 8px;}
    .pd-profile {border-left:2px solid #a7b49a;padding-left:10px;color:var(--muted);font-size:.8rem;line-height:1.6;}
    .pd-profile strong {color:var(--paper);font-size:.82rem;}
    .pd-hero {position:relative;isolation:isolate;overflow:hidden;min-height:236px;
      display:flex;align-items:flex-end;border:1px solid #525849;padding:30px 32px;
      background:#1c231f;box-shadow:0 12px 35px rgba(0,0,0,.23);}
    .pd-hero::before {content:"";position:absolute;z-index:-2;inset:0;background-image:ART_IMAGE;
      background-size:auto 125%;background-position:right 46%;background-repeat:no-repeat;opacity:.95;}
    .pd-hero::after {content:"";position:absolute;z-index:-1;inset:0;
      background:linear-gradient(90deg, #1a211e 0%, rgba(26,33,30,.99) 22%, rgba(26,33,30,.90) 37%, rgba(26,33,30,.12) 74%, rgba(26,33,30,.0) 100%);}
    .pd-hero-copy {position:relative;max-width:68%;}
    .pd-hero-copy h1 {font-family:Georgia,"Times New Roman",serif;font-weight:400;color:var(--paper);
      font-size:clamp(2.2rem,4.4vw,4.2rem);line-height:.98;letter-spacing:-.065em;margin:12px 0 14px;padding:0;}
    .pd-hero-copy p {font-size:.98rem;max-width:39ch;line-height:1.5;color:#c0c8b9;margin:0;}
    .pd-eyebrow {font:10px/1.3 ui-monospace,SFMono-Regular,monospace;text-transform:uppercase;
      letter-spacing:.16em;color:var(--amber);display:flex;align-items:center;gap:9px;}
    .pd-eyebrow:before {content:"";width:20px;height:1px;background:var(--amber);}
    .pd-trim {position:absolute;right:12px;top:12px;width:20px;height:20px;border-right:1px solid #b89b6f;border-top:1px solid #b89b6f;}
    .pd-trim-end {position:absolute;right:12px;bottom:12px;width:20px;height:20px;border-right:1px solid #b89b6f;border-bottom:1px solid #b89b6f;}
    .pd-band {display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;
      color:var(--muted);font:11px/1.5 ui-monospace,monospace;border-bottom:1px solid var(--line);
      padding:10px 0 15px;margin-bottom:8px;}
    .pd-band strong {color:var(--sage);font-weight:500;}
    .pd-band .pd-dot {display:inline-block;width:6px;height:6px;background:#a7b49a;border-radius:50%;margin-right:7px;}
    .pd-section {display:flex;justify-content:space-between;align-items:center;gap:10px;border-bottom:1px solid var(--line);padding:2px 0 12px;}
    .pd-section h2 {font-size:1.45rem;line-height:1.15;font-family:Georgia,serif;font-weight:400;letter-spacing:-.025em;margin:0;padding:0;}
    .pd-section span {color:var(--muted);font:10px/1.5 ui-monospace,monospace;text-transform:uppercase;letter-spacing:.08em;}
    [data-testid="stVerticalBlockBorderWrapper"] {border-color:var(--line);background:var(--panel);}
    .st-key-conversation_panel {min-width:0;}
    .st-key-evidence_panel {min-width:0;}
    .st-key-conversation_panel [data-testid="stButton"] button {
      width:100%;min-height:66px;text-align:left;justify-content:flex-start;background:#242c26;
      border:1px solid #4c5649;border-radius:3px;color:var(--paper);padding:12px 14px;
      transition:background .15s,border .15s;}
    .st-key-conversation_panel [data-testid="stButton"] button:hover {border-color:var(--amber);background:#343c31;color:var(--paper);}
    [data-testid="stButton"] button {border-radius:4px;}
    [data-testid="stButton"] button p {line-height:1.4;font-size:.87rem;white-space:normal !important;overflow-wrap:anywhere;overflow:visible;text-overflow:clip;}
    [data-testid="stSidebar"] [data-testid="stButton"] button {background:#d7a665;color:#141917;border:0;}
    [data-testid="stSidebar"] [data-testid="stButton"] button:hover {background:#eecc9d;}
    [data-testid="stChatMessage"] {background:#222a24;border:1px solid #354138;border-radius:3px;
      padding:.95rem .85rem;margin:.25rem 0;}
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {font-size:.94rem;line-height:1.65;}
    [data-testid="stChatMessageAvatarUser"] {background:#444c42;color:var(--paper);}
    [data-testid="stChatMessageAvatarAssistant"] {background:#ac8155;color:#151a15;}
    [data-testid="stChatInput"] {border-radius:4px;}
    [data-testid="stChatInput"] textarea {line-height:1.55;}
    [data-testid="stChatInput"] button {background:#d8ad79;color:#141917;border-radius:3px;}
    [data-testid="stChatInput"] button:disabled {background:#353c34;color:#a5aaa0;}
    [data-testid="stExpander"] details {border-radius:3px;border-color:var(--line);}
    [data-testid="stTabs"] button {font-size:.83rem;}
    .pd-source {display:flex;justify-content:space-between;gap:8px;align-items:flex-end;font-size:.9rem;
      padding:8px 0 4px;color:var(--paper);}
    .pd-source strong {font-family:ui-monospace,monospace;color:var(--amber);font-size:.92rem;}
    .pd-rule {color:#a5aaa0;font-size:.76rem;line-height:1.6;}
    .pd-doc {font-family:ui-monospace,monospace;color:#d0d2c7;font-size:.74rem;overflow-wrap:anywhere;}
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color:#aeb5aa !important;opacity:1 !important;}
    [data-testid="stProgressBar"] {border-radius:0;}
    @media(max-width:860px) {
      .pd-hero {min-height:205px;padding:22px 20px;}
      .pd-hero-copy {max-width:87%;}
      .pd-hero::before {opacity:.6;background-size:auto 110%;}
      .pd-hero::after {background:linear-gradient(90deg,#1a211e 0%,rgba(26,33,30,.95) 40%,rgba(26,33,30,.3) 100%);}
      .pd-hero-copy h1 {font-size:2.55rem;}
    }
    @media(max-width:480px) {
      [data-testid="stAppViewContainer"] .block-container {padding-left:1rem;padding-right:1rem;}
      .pd-hero-copy {max-width:100%;}
      .pd-hero {min-height:220px;}
    }
    </style>
    """
    st.html(css.replace("ART_IMAGE", art_bg))


def brand():
    st.html('<div class="pd-brand"><div class="pd-mark" aria-hidden="true">P</div>'
            '<div><strong>PlantDesk</strong><small>Maintenance archive</small></div></div>')


def hero():
    st.html("""
    <section class="pd-hero" aria-label="PlantDesk maintenance archive">
      <div class="pd-trim" aria-hidden="true"></div><div class="pd-trim-end" aria-hidden="true"></div>
      <div class="pd-hero-copy">
        <div class="pd-eyebrow">Engineering knowledge workbench</div>
        <h1>Know your<br>plant.</h1>
        <p>Ask the maintenance handbook. Investigate spare parts, work orders and planning policies with cited evidence.</p>
      </div>
    </section>
    """)


def section(title: str, detail: str = ""):
    # Callers use only fixed, application-owned text.
    st.html(f'<div class="pd-section"><h2>{title}</h2><span>{detail}</span></div>')
