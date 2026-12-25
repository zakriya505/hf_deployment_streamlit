"""
Bilingual (Urdu-English) chat demo for the Qwen2.5-0.5B project.

Streamlit app that runs locally and on Hugging Face Spaces.

Model loading order:
  1. MODEL_ID env var       -> merged model repo/folder (recommended)
  2. ../cpt_sft/merged      -> local merged CPT+SFT model (auto-detected)
  3. ADAPTER_ID env var     -> BASE_MODEL + LoRA adapter (merge at load time)
  4. fallback               -> Qwen/Qwen2.5-0.5B-Instruct (interface test only)

Environment variables:
  MODEL_ID           Merged model repo id or local folder
  ADAPTER_ID         LoRA adapter repo id or local folder
  BASE_MODEL         Base model for ADAPTER_ID (default: Qwen/Qwen2.5-0.5B)
  FALLBACK_MODEL     Model used when MODEL_ID/ADAPTER_ID are not set or fail
  MAX_HISTORY_TURNS  Number of previous user/assistant pairs kept (default: 4)
"""

import html
import json
import os
import time

import streamlit as st

SYSTEM_PROMPT_DEFAULT = (
    "You are a helpful bilingual assistant. Reply in the same language the user writes in: "
    "Urdu if the user writes in Urdu, English if the user writes in English."
)

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_MERGED_DIR = os.path.normpath(os.path.join(HERE, "..", "cpt_sft", "merged"))

BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-0.5B").strip()
ADAPTER_ID = os.getenv("ADAPTER_ID", "").strip()
MODEL_ID = os.getenv("MODEL_ID", "").strip()
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "Qwen/Qwen2.5-0.5B-Instruct").strip()
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "4") or "4")

PRESETS = {
    "Deterministic": {"temperature": 0.0, "top_p": 1.0, "repetition_penalty": 1.05},
    "Balanced": {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15},
    "Creative": {"temperature": 1.0, "top_p": 0.95, "repetition_penalty": 1.10},
}

DEFAULT_EXAMPLES = [
    {
        "label": "Urdu QA: capital of Pakistan",
        "category": "QA",
        "language": "Urdu",
        "prompt": "پاکستان کا دارالحکومت کیا ہے؟ مختصر جواب دیں۔",
    },
    {
        "label": "English QA: capital of Pakistan",
        "category": "QA",
        "language": "English",
        "prompt": "What is the capital of Pakistan? Answer in one sentence.",
    },
    {
        "label": "Urdu to English translation",
        "category": "Translation",
        "language": "Urdu to English",
        "prompt": "اس جملے کا انگریزی میں ترجمہ کریں اور صرف ترجمہ لکھیں:\nصبح کی سیر صحت کے لیے اچھی ہے۔",
    },
    {
        "label": "English summarization",
        "category": "Summarization",
        "language": "English",
        "prompt": "Summarize in two sentences: A bakery tested reusable boxes for a month. Customers paid a refundable deposit, waste fell, but staff spent more time washing the boxes.",
    },
    {
        "label": "Urdu math word problem",
        "category": "Math",
        "language": "Urdu",
        "prompt": "ایک دکان پر تین کاپیاں ۲۴۰ روپے کی ہیں۔ پانچ کاپیاں کتنے روپے کی ہوں گی؟ سادہ حساب لکھیں۔",
    },
    {
        "label": "English to Urdu translation",
        "category": "Translation",
        "language": "English to Urdu",
        "prompt": "Translate into Urdu and output only the translation:\nPlease close the window before you leave.",
    },
]

APP_CSS = """
<style>
:root {
  --ink: #111111;
  --muted: #5c5c5c;
  --line: #e4e4e0;
  --soft: #f7f7f4;
  --paper: #ffffff;
  --primary-color: #111111;
}
html, body, .stApp {
  background: var(--paper);
  color: var(--ink);
  font-family: "Segoe UI", "Inter", system-ui, -apple-system, Arial, sans-serif;
}
.block-container {
  max-width: 1120px;
  padding-top: 1.4rem;
  padding-bottom: 3rem;
}
[data-testid="stHeader"] {
  background: rgba(255,255,255,0.92);
  border-bottom: 1px solid var(--line);
}
[data-testid="stSidebar"] {
  background: #fafaf8;
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] > div:first-child {
  padding-top: 1.1rem;
}
h1, h2, h3, h4 {
  font-family: Georgia, "Times New Roman", serif;
  color: var(--ink) !important;
  letter-spacing: -0.02em;
}
h1 { font-size: 2.35rem !important; line-height: 1.12 !important; margin-bottom: 0.35rem !important; }
h2 { font-size: 1.55rem !important; margin-top: 1.3rem !important; }
h3 { font-size: 1.18rem !important; margin-top: 1.1rem !important; }
p, li, .stMarkdown, .stText, label, .stCaption, [data-testid="stCaptionContainer"] {
  color: var(--ink);
}
[data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
a { color: var(--ink) !important; text-decoration: underline; }

/* Editorial cards and hero */
.hero {
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 1.55rem 1.7rem 1.45rem 1.7rem;
  background: var(--paper);
  margin-bottom: 1.1rem;
}
.eyebrow {
  font-size: 0.72rem;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--muted);
  font-weight: 700;
  margin-bottom: 0.55rem;
}
.lede {
  color: #333333;
  font-size: 1rem;
  line-height: 1.65;
  max-width: 760px;
  margin: 0.35rem 0 1rem 0;
}
.badge-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.7rem; }
.badge {
  display: inline-block;
  border: 1px solid var(--ink);
  border-radius: 999px;
  padding: 0.22rem 0.68rem;
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  background: var(--paper);
  color: var(--ink);
}
.badge.solid { background: var(--ink); color: #ffffff; }
.badge.soft { border-color: var(--line); color: var(--muted); }

.stat-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.75rem;
  margin: 0.9rem 0 1.15rem 0;
}
.stat-card {
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 0.85rem 0.95rem;
  background: var(--paper);
}
.stat-value { font-family: Georgia, serif; font-size: 1.55rem; font-weight: 700; line-height: 1.1; }
.stat-label { font-size: 0.8rem; font-weight: 700; margin-top: 0.35rem; }
.stat-note { font-size: 0.73rem; color: var(--muted); margin-top: 0.15rem; }

.pipeline-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.65rem;
  margin: 0.8rem 0 1rem 0;
}
.pipeline-card {
  border: 1px solid var(--line);
  border-top: 3px solid var(--ink);
  border-radius: 10px;
  padding: 0.8rem 0.8rem 0.7rem 0.8rem;
  background: var(--paper);
}
.pipeline-stage { font-size: 0.68rem; letter-spacing: 0.12em; text-transform: uppercase; font-weight: 700; color: var(--muted); }
.pipeline-title { font-weight: 700; margin: 0.3rem 0 0.3rem 0; font-size: 0.94rem; line-height: 1.25; }
.pipeline-owner { font-size: 0.72rem; font-weight: 700; margin-bottom: 0.25rem; }
.pipeline-text { font-size: 0.76rem; line-height: 1.45; color: #444444; }

.two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 0.85rem; margin: 0.75rem 0; }
.info-card {
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 0.95rem 1.05rem;
  background: var(--paper);
}
.info-card h4 { font-family: "Segoe UI", sans-serif; font-size: 0.78rem; letter-spacing: 0.1em; text-transform: uppercase; margin: 0 0 0.55rem 0; }
.kv { display: grid; grid-template-columns: 165px 1fr; gap: 0.45rem 0.7rem; font-size: 0.84rem; line-height: 1.5; }
.kv dt { font-weight: 700; color: var(--ink); margin: 0; }
.kv dd { margin: 0; color: #333333; }

.callout {
  border-left: 4px solid var(--ink);
  background: var(--soft);
  border-radius: 0 10px 10px 0;
  padding: 0.9rem 1.05rem;
  margin: 0.8rem 0;
  line-height: 1.62;
  font-size: 0.92rem;
}
.callout .label { font-size: 0.7rem; letter-spacing: 0.12em; text-transform: uppercase; font-weight: 700; margin-bottom: 0.35rem; color: var(--muted); }
.notice {
  border: 1px solid var(--ink);
  border-radius: 10px;
  padding: 0.8rem 1rem;
  background: var(--soft);
  margin: 0.7rem 0;
  font-size: 0.88rem;
  line-height: 1.55;
}
.notice .notice-title { font-weight: 700; margin-bottom: 0.2rem; }

/* Tables */
.table-wrap { overflow-x: auto; margin: 0.55rem 0 0.9rem 0; }
table.data {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.82rem;
  background: var(--paper);
}
table.data th {
  text-align: left;
  font-weight: 700;
  border-top: 2px solid var(--ink);
  border-bottom: 1px solid var(--ink);
  padding: 0.5rem 0.6rem;
  background: var(--paper);
  color: var(--ink);
  white-space: nowrap;
}
table.data td {
  border-bottom: 1px solid var(--line);
  padding: 0.48rem 0.6rem;
  color: #222222;
  vertical-align: top;
}
table.data td:first-child, table.data th:first-child { font-weight: 700; color: var(--ink); }
table.data tr:hover td { background: #fafaf7; }
.num { text-align: right; font-variant-numeric: tabular-nums; }

/* Streamlit widgets */
.stTabs [data-baseweb="tab-list"] {
  gap: 1.6rem;
  border-bottom: 1px solid var(--line);
}
.stTabs [data-baseweb="tab"] {
  color: var(--muted);
  font-weight: 700;
  padding-left: 0;
  padding-right: 0;
}
.stTabs [aria-selected="true"] { color: var(--ink) !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--ink) !important; height: 2px; }
.stButton > button, .stDownloadButton > button {
  background: var(--paper);
  color: var(--ink);
  border: 1px solid var(--ink);
  border-radius: 8px;
  font-weight: 600;
  transition: background 120ms ease, color 120ms ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  background: var(--ink);
  color: #ffffff;
  border-color: var(--ink);
}
.stButton > button:hover p, .stDownloadButton > button:hover p,
.stButton > button:hover div, .stDownloadButton > button:hover div {
  color: #ffffff !important;
}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible,
textarea:focus-visible, input:focus-visible, [role="slider"]:focus-visible {
  outline: 3px solid var(--ink) !important;
  outline-offset: 2px;
}
[data-testid="stChatMessage"] {
  background: var(--paper);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 0.85rem 1rem;
  margin-bottom: 0.7rem;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
  background: var(--soft);
}
.msg-body {
  white-space: pre-wrap;
  unicode-bidi: plaintext;
  line-height: 1.72;
  font-size: 0.98rem;
  color: var(--ink);
}
.msg-meta {
  margin-top: 0.55rem;
  font-size: 0.72rem;
  color: var(--muted);
  letter-spacing: 0.02em;
}
.empty-state {
  border: 1px dashed #bdbdb8;
  border-radius: 14px;
  padding: 1.4rem 1.4rem 1.1rem 1.4rem;
  text-align: center;
  background: var(--soft);
  margin: 0.8rem 0 0.9rem 0;
}
.empty-state .empty-title { font-family: Georgia, serif; font-size: 1.25rem; font-weight: 700; margin-bottom: 0.3rem; }
.empty-state .empty-text { color: #444444; font-size: 0.88rem; line-height: 1.55; }
.section-note { color: var(--muted); font-size: 0.82rem; margin-top: -0.2rem; margin-bottom: 0.7rem; }
.kicker { font-size: 0.7rem; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted); font-weight: 700; margin-bottom: 0.35rem; }
.side-card {
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 0.7rem 0.8rem;
  background: var(--paper);
  margin-bottom: 0.7rem;
  font-size: 0.8rem;
  line-height: 1.45;
}
.side-card .model-name { font-weight: 700; word-break: break-word; }
.footer-note {
  border-top: 1px solid var(--line);
  margin-top: 1.6rem;
  padding-top: 0.9rem;
  color: var(--muted);
  font-size: 0.76rem;
  line-height: 1.55;
}

@media (max-width: 900px) {
  .stat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .pipeline-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .two-col { grid-template-columns: 1fr; }
  h1 { font-size: 1.85rem !important; }
}
</style>
"""


def load_project_data():
    """Load shared project metadata, with a small fallback if the file is missing."""
    path = os.path.join(HERE, "project_data.json")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {
            "project": {
                "title": "Building a Bilingual (Urdu-English) Compact Language Model",
                "subtitle": "Continual Pre-Training and Instruction Tuning of Qwen2.5-0.5B",
                "date": "December 2026",
                "team": [],
            },
            "hero_stats": [],
            "pipeline": [],
            "dataset": {"rows": []},
            "cpt": {"settings": [], "mixes": []},
            "sft": {"runs": [], "settings": "", "data_note": ""},
            "evaluation": {"overall": [], "by_task_language": [], "findings": [], "q1": {}, "q2": {}},
            "failures": [],
            "limitations": [],
            "deployment": {"env_vars": [], "space_files": [], "model_files": []},
            "hci": [],
            "demo_features": [],
        }


def load_examples():
    path = os.path.join(HERE, "sample_prompts.json")
    try:
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        out = []
        for row in rows:
            if isinstance(row, dict) and row.get("prompt"):
                out.append(
                    {
                        "label": row.get("label", row["prompt"][:40]),
                        "category": row.get("category", ""),
                        "language": row.get("language", ""),
                        "prompt": row["prompt"],
                    }
                )
        if out:
            return out
    except Exception:
        pass
    return DEFAULT_EXAMPLES


def local_merged_exists():
    return os.path.isfile(os.path.join(LOCAL_MERGED_DIR, "config.json")) and os.path.isfile(
        os.path.join(LOCAL_MERGED_DIR, "model.safetensors")
    )


def resolve_target():
    """Pick the model source from environment variables or the local merged folder."""
    if MODEL_ID:
        return {
            "mode": "merged",
            "source_kind": "hub" if not os.path.isdir(MODEL_ID) else "local",
            "label": MODEL_ID,
            "model_id": MODEL_ID,
            "adapter_id": "",
            "fallback": False,
            "trained": True,
        }
    if local_merged_exists():
        return {
            "mode": "merged",
            "source_kind": "local",
            "label": "Local merged CPT+SFT model (cpt_sft/merged)",
            "model_id": LOCAL_MERGED_DIR,
            "adapter_id": "",
            "fallback": False,
            "trained": True,
        }
    if ADAPTER_ID:
        return {
            "mode": "adapter",
            "source_kind": "adapter",
            "label": f"{BASE_MODEL} + LoRA adapter ({ADAPTER_ID})",
            "model_id": BASE_MODEL,
            "adapter_id": ADAPTER_ID,
            "fallback": False,
            "trained": True,
        }
    return {
        "mode": "merged",
        "source_kind": "fallback",
        "label": FALLBACK_MODEL,
        "model_id": FALLBACK_MODEL,
        "adapter_id": "",
        "fallback": True,
        "trained": False,
    }


def _from_pretrained(cls, source, dtype):
    """Support older (torch_dtype=) and newer (dtype=) transformers releases."""
    try:
        import transformers

        major = int(str(transformers.__version__).split(".")[0])
    except Exception:
        major = 4
    if major >= 5:
        try:
            return cls.from_pretrained(source, dtype=dtype, trust_remote_code=True)
        except TypeError:
            return cls.from_pretrained(source, torch_dtype=dtype, trust_remote_code=True)
    try:
        return cls.from_pretrained(source, torch_dtype=dtype, trust_remote_code=True)
    except TypeError:
        return cls.from_pretrained(source, dtype=dtype, trust_remote_code=True)


@st.cache_resource(show_spinner=False)
def load_bundle(model_id, adapter_id):
    """Load tokenizer and model once per process."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer_source = adapter_id or model_id
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
        if getattr(tokenizer, "chat_template", None) is None:
            alt = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            if getattr(alt, "chat_template", None):
                tokenizer = alt
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

    if adapter_id:
        from peft import PeftModel

        base = _from_pretrained(AutoModelForCausalLM, BASE_MODEL, dtype)
        model = PeftModel.from_pretrained(base, adapter_id)
        model = model.merge_and_unload()
    else:
        model = _from_pretrained(AutoModelForCausalLM, model_id, dtype)

    model.to(device)
    model.eval()
    try:
        model.config.use_cache = True
    except Exception:
        pass

    eos_ids = []
    for token in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(token)
        if tid is not None and tid != getattr(tokenizer, "unk_token_id", None) and tid not in eos_ids:
            eos_ids.append(int(tid))
    if tokenizer.eos_token_id is not None and int(tokenizer.eos_token_id) not in eos_ids:
        eos_ids.append(int(tokenizer.eos_token_id))
    if not eos_ids:
        eos_ids = [tokenizer.eos_token_id or 0]

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = eos_ids[0]

    return {
        "model": model,
        "tokenizer": tokenizer,
        "device": device,
        "eos_ids": eos_ids,
    }


def build_prompt(tokenizer, system_prompt, history):
    """Create a ChatML prompt from system prompt and conversation history."""
    messages = [{"role": "system", "content": system_prompt}] + history
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            pass
    chunks = []
    for msg in messages:
        chunks.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
    chunks.append("<|im_start|>assistant\n")
    return "".join(chunks)


def recent_history(messages, max_turns):
    """Keep the current user message plus up to max_turns previous pairs."""
    if not messages:
        return []
    hist = list(messages[-(2 * max_turns + 1):])
    while hist and hist[0]["role"] != "user":
        hist = hist[1:]
    return hist


def generate_reply(
    bundle,
    system_prompt,
    history,
    max_new_tokens,
    temperature,
    top_p,
    repetition_penalty=1.0,
):
    """Generate an assistant reply and return text plus status metadata."""
    import torch

    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    device = bundle["device"]

    prompt = build_prompt(tokenizer, system_prompt, history)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids)).to(device)

    kwargs = {
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": tokenizer.pad_token_id or bundle["eos_ids"][0],
        "eos_token_id": bundle["eos_ids"],
        "repetition_penalty": float(repetition_penalty),
    }
    if temperature is not None and temperature > 0.01:
        kwargs.update(
            do_sample=True,
            temperature=float(temperature),
            top_p=float(top_p),
        )
    else:
        kwargs.update(do_sample=False)

    started = time.time()
    with torch.inference_mode():
        output = model.generate(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
    elapsed = time.time() - started

    new_tokens = output[0][input_ids.shape[1]:]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    for marker in ("<|im_end|>", "<|endoftext|>"):
        reply = reply.replace(marker, "").strip()

    meta = {
        "elapsed": elapsed,
        "tokens": int(new_tokens.shape[0]),
        "hit_limit": int(new_tokens.shape[0]) >= int(max_new_tokens),
        "greedy": temperature is None or temperature <= 0.01,
    }
    return reply, meta


def load_with_fallback(target):
    """Load the requested model; fall back to FALLBACK_MODEL if it fails."""
    try:
        bundle = load_bundle(target["model_id"], target["adapter_id"])
        return bundle, target["label"], target["fallback"], None
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        if target["fallback"]:
            raise RuntimeError(err)
        bundle = load_bundle(FALLBACK_MODEL, "")
        label = f"{FALLBACK_MODEL} (fallback; requested model failed)"
        return bundle, label, True, err


def is_urdu_text(text):
    urdu = sum(1 for ch in text if "\u0600" <= ch <= "\u06FF")
    return urdu > 0


def esc(value):
    return html.escape(str(value))


def render_table(headers, rows, numeric_from=1):
    """Render a clean HTML table. Rows are lists of cell values."""
    parts = ['<div class="table-wrap"><table class="data"><thead><tr>']
    for idx, header in enumerate(headers):
        cls = ' class="num"' if idx >= numeric_from else ""
        parts.append(f"<th{cls}>{esc(header)}</th>")
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append("<tr>")
        for idx, value in enumerate(row):
            cls = ' class="num"' if idx >= numeric_from else ""
            parts.append(f"<td{cls}>{esc(value)}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


def render_kv(rows):
    parts = ['<dl class="kv">']
    for label, value in rows:
        parts.append(f"<dt>{esc(label)}</dt><dd>{esc(value)}</dd>")
    parts.append("</dl>")
    return "".join(parts)


def render_message(msg):
    role = msg.get("role", "assistant")
    content = msg.get("content", "")
    with st.chat_message(role):
        direction = "rtl" if is_urdu_text(content) else "auto"
        align = "right" if direction == "rtl" else "left"
        st.markdown(
            '<div class="msg-body" dir="' + direction + '" style="text-align:' + align + ';">'
            + esc(content)
            + "</div>",
            unsafe_allow_html=True,
        )
        meta = msg.get("meta")
        if meta:
            st.markdown('<div class="msg-meta">' + esc(meta) + "</div>", unsafe_allow_html=True)


def render_hero(target, model_label, is_fallback):
    if is_fallback:
        status_badge = '<span class="badge">FALLBACK MODEL</span>'
    elif target["source_kind"] == "local":
        status_badge = '<span class="badge solid">TRAINED MODEL / LOCAL</span>'
    elif target["source_kind"] == "hub":
        status_badge = '<span class="badge solid">TRAINED MODEL / HUB</span>'
    else:
        status_badge = '<span class="badge solid">TRAINED ADAPTER</span>'
    st.markdown(
        '<div class="hero">'
        '<div class="eyebrow">Semester Group Project &nbsp;|&nbsp; Qwen2.5-0.5B</div>'
        '<h1>Urdu-English Bilingual Assistant</h1>'
        '<div class="lede">A compact 0.5B model adapted with continual pre-training (CPT) and '
        'supervised fine-tuning (SFT). Ask in Urdu or English and the model replies in the same '
        'language. Use the tabs below to inspect the full project, its evaluation and its deployment.</div>'
        '<div class="badge-row">' + status_badge
        + '<span class="badge soft">CPT + SFT</span>'
        + '<span class="badge soft">CHATML</span>'
        + '<span class="badge soft">STREAMLIT</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_notice(title, body):
    st.markdown(
        '<div class="notice"><div class="notice-title">' + esc(title) + '</div>'
        + esc(body) + '</div>',
        unsafe_allow_html=True,
    )


def build_transcript(messages, model_label):
    lines = [
        "Urdu-English Bilingual Assistant (Qwen2.5-0.5B, CPT + SFT)",
        "Model: " + str(model_label),
        "Exported: " + time.strftime("%Y-%m-%d %H:%M"),
        "=" * 64,
        "",
    ]
    for msg in messages:
        role = "User" if msg.get("role") == "user" else "Assistant"
        lines.append(role + ":")
        lines.append(msg.get("content", ""))
        if msg.get("meta"):
            lines.append("[" + msg["meta"] + "]")
        lines.append("")
    return "\n".join(lines)


def init_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    for key, value in (
        ("preset_name", "Balanced"),
        ("temperature", 0.7),
        ("top_p", 0.9),
        ("max_new_tokens", 160),
        ("repetition_penalty", 1.15),
        ("history_turns", MAX_HISTORY_TURNS),
        ("system_prompt", SYSTEM_PROMPT_DEFAULT),
    ):
        if key not in st.session_state:
            st.session_state[key] = value


def apply_preset():
    preset = PRESETS.get(st.session_state.preset_name)
    if preset:
        st.session_state.temperature = preset["temperature"]
        st.session_state.top_p = preset["top_p"]
        st.session_state.repetition_penalty = preset["repetition_penalty"]


def reset_settings():
    st.session_state.preset_name = "Balanced"
    st.session_state.temperature = 0.7
    st.session_state.top_p = 0.9
    st.session_state.max_new_tokens = 160
    st.session_state.repetition_penalty = 1.15
    st.session_state.history_turns = MAX_HISTORY_TURNS
    st.session_state.system_prompt = SYSTEM_PROMPT_DEFAULT


def sidebar(bundle, model_label, is_fallback, target, examples):
    with st.sidebar:
        st.markdown(
            '<div class="kicker">Bilingual LM Studio</div>'
            '<div style="font-family:Georgia,serif;font-size:1.45rem;font-weight:700;'
            'line-height:1.15;margin-bottom:0.15rem;">Qwen2.5-0.5B</div>'
            '<div style="font-size:0.78rem;color:#5c5c5c;margin-bottom:1rem;">'
            'CPT + SFT &nbsp;|&nbsp; Urdu + English</div>',
            unsafe_allow_html=True,
        )

        if is_fallback:
            badge = '<span class="badge">FALLBACK</span>'
        elif target["source_kind"] == "local":
            badge = '<span class="badge solid">READY / LOCAL</span>'
        elif target["source_kind"] == "hub":
            badge = '<span class="badge solid">READY / HUB</span>'
        else:
            badge = '<span class="badge solid">READY / ADAPTER</span>'
        st.markdown(
            '<div class="side-card">'
            '<div style="display:flex;justify-content:space-between;align-items:center;'
            'gap:0.5rem;margin-bottom:0.45rem;">'
            '<span style="font-size:0.7rem;letter-spacing:0.1em;text-transform:uppercase;'
            'font-weight:700;color:#5c5c5c;">Active model</span>' + badge + '</div>'
            '<div class="model-name">' + esc(model_label) + '</div>'
            '<div style="color:#5c5c5c;margin-top:0.35rem;">Device: '
            + esc(bundle["device"].upper()) + ' &nbsp;|&nbsp; History: '
            + str(st.session_state.history_turns) + ' turns</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown("#### Generation settings")
        st.selectbox(
            "Sampling preset",
            list(PRESETS.keys()),
            key="preset_name",
            on_change=apply_preset,
            help="Presets set temperature, top-p and repetition penalty. Move a slider to customize.",
        )
        st.slider(
            "Temperature (0 = deterministic)",
            min_value=0.0,
            max_value=1.2,
            step=0.1,
            key="temperature",
            help="Higher values give more varied replies. Zero repeats the same answer for the same prompt.",
        )
        st.slider(
            "Top-p",
            min_value=0.1,
            max_value=1.0,
            step=0.05,
            key="top_p",
            help="Nucleus sampling limit. Lower values keep the reply focused on likely tokens.",
        )
        st.slider(
            "Max new tokens",
            min_value=32,
            max_value=384,
            step=16,
            key="max_new_tokens",
            help="Hard limit on reply length. Longer replies are slower on CPU.",
        )
        st.slider(
            "Repetition penalty",
            min_value=1.0,
            max_value=1.5,
            step=0.05,
            key="repetition_penalty",
            help="Penalizes repeated tokens. A small value reduces loops without changing the language.",
        )
        st.slider(
            "History turns",
            min_value=1,
            max_value=8,
            step=1,
            key="history_turns",
            help="Number of previous question and answer pairs sent to the model.",
        )

        with st.expander("System prompt and reset", expanded=False):
            st.text_area(
                "System prompt",
                key="system_prompt",
                height=120,
                help="The instruction placed before every conversation. Clear or edit it to change model behaviour.",
            )
            st.button(
                "Reset settings",
                use_container_width=True,
                on_click=reset_settings,
                help="Restore the default preset, sliders and system prompt.",
            )

        st.markdown("#### Example prompts")
        st.caption("Click one to send it to the chat.")
        for idx, example in enumerate(examples[:7]):
            label = example["label"]
            if example.get("category") and example.get("language"):
                label = label + "  |  " + example["category"] + " / " + example["language"]
            if st.button(label, key=f"example_{idx}", use_container_width=True):
                st.session_state.pending_prompt = example["prompt"]

        st.markdown("#### Conversation")
        if st.session_state.messages:
            transcript = build_transcript(st.session_state.messages, model_label)
            st.download_button(
                "Download transcript",
                data=transcript,
                file_name="urdu-english-chat-transcript.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with st.popover("Clear conversation", use_container_width=True):
            st.write("This removes all messages from this session.")
            if st.button("Confirm clear", key="confirm_clear", use_container_width=True):
                st.session_state.messages = []
                st.session_state.pending_prompt = None
                st.toast("Conversation cleared.")
                st.rerun()

        st.markdown(
            '<div style="font-size:0.72rem;color:#5c5c5c;line-height:1.5;margin-top:0.8rem;">'
            'Research model: 0.5B parameters. Replies can be wrong, repeat text or mix languages. '
            'Always check important facts.</div>',
            unsafe_allow_html=True,
        )
        return


def chat_tab(bundle, model_label, examples, system_prompt, max_new_tokens, temperature, top_p, repetition_penalty):
    if not st.session_state.messages:
        st.markdown(
            '<div class="empty-state">'
            '<div class="empty-title">Start a bilingual conversation</div>'
            '<div class="empty-text">Type a question in Urdu or English below, or choose a starter prompt. '
            'Urdu text is shown right to left automatically.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        quick = examples[:4]
        cols = st.columns(2)
        for idx, example in enumerate(quick):
            with cols[idx % 2]:
                short = example["label"]
                if st.button(short, key=f"quick_{idx}", use_container_width=True):
                    st.session_state.pending_prompt = example["prompt"]
                    st.rerun()

        with st.expander("How to use this demo", expanded=False):
            st.markdown(
                "- Type in Urdu or English. The model should answer in the same language.\n"
                "- Pick a preset in the sidebar, or move the sliders for full control.\n"
                "- Click an example prompt to test a typical QA, summary or translation task.\n"
                "- The small caption under each answer shows time, tokens and whether the reply hit the token limit.\n"
                "- Use **Download transcript** to keep a copy of the conversation."
            )

    for msg in st.session_state.messages:
        render_message(msg)

    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        if st.button(
            "Regenerate last reply",
            key="regenerate",
            help="Remove the last answer and generate a new one for the same question.",
        ):
            last_user = None
            for msg in reversed(st.session_state.messages):
                if msg["role"] == "user":
                    last_user = msg["content"]
                    break
            if last_user:
                st.session_state.messages.pop()
                if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
                    st.session_state.messages.pop()
                st.session_state.pending_prompt = last_user
                st.rerun()

    typed_prompt = st.chat_input(
        "Type in Urdu or English... / اردو یا انگریزی میں لکھیں",
        max_chars=2000,
    )
    prompt = typed_prompt or st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    if not prompt:
        return

    prompt = str(prompt).strip()
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    render_message(st.session_state.messages[-1])

    history = recent_history(st.session_state.messages, st.session_state.history_turns)
    with st.chat_message("assistant"):
        with st.spinner("Generating reply... / جواب تیار ہو رہا ہے"):
            try:
                reply, meta = generate_reply(
                    bundle,
                    (system_prompt or SYSTEM_PROMPT_DEFAULT).strip(),
                    history,
                    max_new_tokens,
                    temperature,
                    top_p,
                    repetition_penalty,
                )
                if not reply:
                    reply = "(Empty reply. Raise Max new tokens or change the temperature and try again.)"
                parts = [
                    f"{meta['elapsed']:.1f}s",
                    f"{meta['tokens']} tokens",
                    "greedy" if meta["greedy"] else f"T={temperature:.2f}",
                ]
                if meta["hit_limit"]:
                    parts.append("reached token limit")
                meta_text = "  |  ".join(parts)
                st.markdown(
                    '<div class="msg-body" dir="' + ("rtl" if is_urdu_text(reply) else "auto") + '" '
                    'style="text-align:' + ("right" if is_urdu_text(reply) else "left") + ';">'
                    + esc(reply) + "</div>",
                    unsafe_allow_html=True,
                )
                st.markdown('<div class="msg-meta">' + esc(meta_text) + "</div>", unsafe_allow_html=True)
            except Exception as exc:
                reply = "Generation error: " + type(exc).__name__ + ": " + str(exc)
                meta_text = "error"
                st.markdown(
                    '<div class="msg-body" dir="auto">' + esc(reply) + "</div>",
                    unsafe_allow_html=True,
                )
                st.markdown('<div class="msg-meta">' + esc(meta_text) + "</div>", unsafe_allow_html=True)

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "meta": meta_text}
    )


def overview_tab(data):
    st.markdown('<div class="kicker">Project overview</div>', unsafe_allow_html=True)
    st.markdown("## From data to bilingual assistant")
    subtitle = data.get("project", {}).get("subtitle", "")
    if subtitle:
        st.markdown('<div class="section-note">' + esc(subtitle) + '</div>', unsafe_allow_html=True)

    stats = data.get("hero_stats", [])
    if stats:
        cards = []
        for item in stats:
            cards.append(
                '<div class="stat-card">'
                '<div class="stat-value">' + esc(item.get("value", "")) + '</div>'
                '<div class="stat-label">' + esc(item.get("label", "")) + '</div>'
                '<div class="stat-note">' + esc(item.get("note", "")) + '</div>'
                '</div>'
            )
        st.markdown('<div class="stat-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)

    pipeline = data.get("pipeline", [])
    if pipeline:
        st.markdown("### Five-stage pipeline")
        cards = []
        for item in pipeline:
            cards.append(
                '<div class="pipeline-card">'
                '<div class="pipeline-stage">' + esc(item.get("stage", "")) + '</div>'
                '<div class="pipeline-title">' + esc(item.get("title", "")) + '</div>'
                '<div class="pipeline-owner">' + esc(item.get("owner", "")) + " | "
                + esc(item.get("name", "")) + '</div>'
                '<div class="pipeline-text">' + esc(item.get("text", "")) + '</div>'
                '</div>'
            )
        st.markdown('<div class="pipeline-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)

    rows = data.get("dataset", {}).get("rows", [])
    if rows:
        st.markdown("### Dataset summary")
        st.markdown(
            render_table(
                ["Component", "Size and composition"],
                [[r.get("component", ""), r.get("detail", "")] for r in rows],
                numeric_from=99,
            ),
            unsafe_allow_html=True,
        )

    cpt = data.get("cpt", {})
    sft = data.get("sft", {})
    left = render_kv(
        [
            ("Base model", cpt.get("model", "Qwen/Qwen2.5-0.5B")),
            ("Objective", "Next-token prediction on mixed Urdu and English text"),
        ]
        + [(s.get("label", ""), s.get("value", "")) for s in cpt.get("settings", [])]
    )
    sft_rows = [
        ("Objective", "Instruction following with a standard ChatML template"),
        ("Settings", sft.get("settings", "")),
    ]
    for run in sft.get("runs", []):
        sft_rows.append(
            (
                run.get("name", ""),
                "Start: " + run.get("start", "") + " | val loss " + run.get("val_loss", "")
                + " | token accuracy " + run.get("token_accuracy", ""),
            )
        )
    right = render_kv(sft_rows)
    st.markdown(
        '<div class="two-col">'
        '<div class="info-card"><h4>Continual pre-training</h4>' + left + '</div>'
        '<div class="info-card"><h4>Supervised fine-tuning</h4>' + right + '</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    if sft.get("data_note"):
        st.markdown(
            '<div class="callout"><div class="label">Data quality fix</div>'
            + esc(sft["data_note"]) + '</div>',
            unsafe_allow_html=True,
        )


def evaluation_tab(data):
    ev = data.get("evaluation", {})
    st.markdown('<div class="kicker">Evaluation</div>', unsafe_allow_html=True)
    st.markdown("## Results and research questions")
    if ev.get("protocol"):
        st.markdown('<div class="section-note">' + esc(ev["protocol"]) + '</div>', unsafe_allow_html=True)

    st.markdown("### Q1. Urdu proportion versus English retention")
    q1 = ev.get("q1", {})
    if q1.get("question"):
        st.markdown("**Question:** " + esc(q1["question"]), unsafe_allow_html=True)
    mixes = data.get("cpt", {}).get("mixes", [])
    if mixes:
        rows = []
        for m in mixes:
            rows.append(
                [
                    m.get("name", ""),
                    m.get("steps", ""),
                    m.get("val_loss", ""),
                    m.get("ur_ppl", "") + " (" + m.get("ur_change", "") + ")",
                    m.get("en_ppl", "") + " (" + m.get("en_change", "") + ")",
                ]
            )
        st.markdown(
            render_table(
                ["Model", "Steps", "Val loss", "Urdu PPL (% vs Base)", "English PPL (% vs Base)"],
                rows,
                numeric_from=1,
            ),
            unsafe_allow_html=True,
        )
    if q1.get("answer"):
        st.markdown(
            '<div class="callout"><div class="label">Finding</div>' + esc(q1["answer"]) + '</div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Q2. CPT+SFT versus Direct-SFT")
    q2 = ev.get("q2", {})
    if q2.get("question"):
        st.markdown("**Question:** " + esc(q2["question"]), unsafe_allow_html=True)
    stats = q2.get("stats", [])
    if stats:
        cards = []
        for item in stats:
            cards.append(
                '<div class="stat-card">'
                '<div class="stat-value" style="font-size:1.25rem;">' + esc(item.get("value", "")) + '</div>'
                '<div class="stat-label">' + esc(item.get("label", "")) + '</div>'
                '</div>'
            )
        st.markdown(
            '<div class="stat-grid" style="grid-template-columns:repeat(3,minmax(0,1fr));">'
            + "".join(cards) + '</div>',
            unsafe_allow_html=True,
        )

    overall = ev.get("overall", [])
    if overall:
        st.markdown("#### Mean judge score by rubric dimension (1 to 5, higher is better)")
        rows = [
            [
                m.get("model", ""),
                m.get("correctness", ""),
                m.get("instruction_following", ""),
                m.get("language_consistency", ""),
                m.get("fluency", ""),
                m.get("overall", ""),
            ]
            for m in overall
        ]
        st.markdown(
            render_table(
                ["Model", "Correctness", "Instruction follow.", "Language consist.", "Fluency", "Overall"],
                rows,
            ),
            unsafe_allow_html=True,
        )

    by_task = ev.get("by_task_language", [])
    if by_task:
        st.markdown("#### Mean judge score by task and target language (n = 10 prompts per cell)")
        rows = [
            [
                m.get("model", ""),
                m.get("qa_en", ""),
                m.get("qa_ur", ""),
                m.get("sum_en", ""),
                m.get("sum_ur", ""),
                m.get("tr_en", ""),
                m.get("tr_ur", ""),
                m.get("overall", ""),
            ]
            for m in by_task
        ]
        st.markdown(
            render_table(
                ["Model", "QA en", "QA ur", "Summ. en", "Summ. ur", "Transl. en", "Transl. ur", "Overall"],
                rows,
            ),
            unsafe_allow_html=True,
        )
    if q2.get("answer"):
        st.markdown(
            '<div class="callout"><div class="label">Finding</div>' + esc(q2["answer"]) + '</div>',
            unsafe_allow_html=True,
        )
    findings = ev.get("findings", [])
    if findings:
        st.markdown("#### Additional observations")
        for item in findings:
            st.markdown("- " + esc(item), unsafe_allow_html=True)

    failures = data.get("failures", [])
    if failures:
        st.markdown("### Failure-case analysis")
        for item in failures:
            st.markdown("<div class=\"info-card\" style=\"margin-bottom:0.55rem;\">"
                        "<div style=\"font-weight:700;margin-bottom:0.25rem;\">"
                        + esc(item.get("title", "")) + "</div>"
                        "<div style=\"font-size:0.86rem;line-height:1.55;color:#333333;\">"
                        + esc(item.get("text", "")) + "</div></div>", unsafe_allow_html=True)

    limitations = data.get("limitations", [])
    if limitations:
        with st.expander("Limitations", expanded=False):
            for item in limitations:
                st.markdown("- " + esc(item), unsafe_allow_html=True)


def deployment_tab(data, target, model_label, bundle, is_fallback):
    dep = data.get("deployment", {})
    st.markdown('<div class="kicker">Model and deployment</div>', unsafe_allow_html=True)
    st.markdown("## Trained model, demo and deployment")

    st.markdown("### Active configuration")
    st.markdown(
        '<div class="info-card">'
        + render_kv(
            [
                ("Source", model_label),
                ("Mode", target.get("mode", "") + " / " + target.get("source_kind", "")),
                ("Trained weights", "No, fallback model for interface testing" if is_fallback else "Yes"),
                ("Device", bundle["device"].upper()),
                ("Merged model folder", dep.get("model_path", "member5/cpt_sft/merged")),
                ("Merged model size", dep.get("model_size", "1.98 GB (float32)")),
            ]
        )
        + '</div>',
        unsafe_allow_html=True,
    )

    model_files = dep.get("model_files", [])
    space_files = dep.get("space_files", [])
    left = "<ul style=\"margin:0.2rem 0 0 1rem;padding:0;font-size:0.86rem;line-height:1.6;\">" + "".join(
        "<li>" + esc(f) + "</li>" for f in model_files
    ) + "</ul>"
    right = "<ul style=\"margin:0.2rem 0 0 1rem;padding:0;font-size:0.86rem;line-height:1.6;\">" + "".join(
        "<li>" + esc(f) + "</li>" for f in space_files
    ) + "</ul>"
    st.markdown(
        '<div class="two-col">'
        '<div class="info-card"><h4>Merged model repo files</h4>' + left + '</div>'
        '<div class="info-card"><h4>Hugging Face Space files</h4>' + right + '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    env_vars = dep.get("env_vars", [])
    if env_vars:
        st.markdown("### Environment variables")
        st.markdown(
            render_table(
                ["Variable", "Meaning"],
                [[e.get("name", ""), e.get("meaning", "")] for e in env_vars],
                numeric_from=99,
            ),
            unsafe_allow_html=True,
        )

    features = data.get("demo_features", [])
    if features:
        st.markdown("### Demo features")
        for item in features:
            st.markdown("- " + esc(item), unsafe_allow_html=True)

    hci = data.get("hci", [])
    if hci:
        st.markdown("### Human-computer interaction principles in the interface")
        st.markdown(
            render_table(
                ["Principle", "How the interface implements it"],
                [[h.get("principle", ""), h.get("how", "")] for h in hci],
                numeric_from=99,
            ),
            unsafe_allow_html=True,
        )

    st.markdown("### Local run and Hugging Face deployment")
    st.code(
        "pip install -r requirements.txt\n"
        "streamlit run app.py\n\n"
        "# Optional: use an uploaded Hub model\n"
        "export MODEL_ID=\"YOUR_USERNAME/qwen2.5-0.5b-urdu-english-cpt-sft\"\n"
        "streamlit run app.py",
        language="bash",
    )
    st.markdown(
        '<div class="section-note">The public upload needs your personal Hugging Face token. '
        'Full steps are in DEPLOYMENT_INSTRUCTIONS.txt.</div>',
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="Urdu-English Bilingual Assistant | Qwen2.5-0.5B",
        page_icon="U",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)
    init_state()
    data = load_project_data()
    examples = load_examples()
    target = resolve_target()

    with st.spinner("Loading model. The first load can take a minute on CPU..."):
        try:
            bundle, model_label, is_fallback, load_error = load_with_fallback(target)
        except Exception as exc:
            st.markdown("## Model could not be loaded")
            render_notice(
                "No model is available",
                "Check the Space logs and the MODEL_ID variable, then reload. Details: " + str(exc),
            )
            st.stop()

    sidebar(bundle, model_label, is_fallback, target, examples)

    render_hero(target, model_label, is_fallback)
    if is_fallback:
        render_notice(
            "Fallback model active",
            "No project model is set, so the interface uses " + model_label
            + ". Set MODEL_ID to the uploaded merged model, or place the merged model at "
            "member5/cpt_sft/merged next to this folder.",
        )
    if load_error:
        render_notice(
            "Requested model could not be loaded",
            "The fallback model is active. Error: " + load_error,
        )

    tab_chat, tab_overview, tab_eval, tab_deploy = st.tabs(
        ["Chat", "Project overview", "Evaluation", "Model and deployment"]
    )
    with tab_chat:
        chat_tab(
            bundle=bundle,
            model_label=model_label,
            examples=examples,
            system_prompt=st.session_state.system_prompt,
            max_new_tokens=st.session_state.max_new_tokens,
            temperature=st.session_state.temperature,
            top_p=st.session_state.top_p,
            repetition_penalty=st.session_state.repetition_penalty,
        )
    with tab_overview:
        overview_tab(data)
    with tab_eval:
        evaluation_tab(data)
    with tab_deploy:
        deployment_tab(data, target, model_label, bundle, is_fallback)

    st.markdown(
        '<div class="footer-note">Semester Group Project: bilingual Urdu-English compact language model '
        '(Qwen2.5-0.5B via continual pre-training and instruction tuning). Demo and deployment by Member 5. '
        'This is a research model with known limits. Check DEPLOYMENT_INSTRUCTIONS.txt for hosting steps.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
