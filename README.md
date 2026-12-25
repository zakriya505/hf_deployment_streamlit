---
title: Urdu English Bilingual Chat
emoji: "💬"
colorFrom: gray
colorTo: blue
sdk: streamlit
sdk_version: 1.40.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Bilingual Urdu-English chat demo with Qwen2.5-0.5B CPT+SFT
---

# Urdu-English Bilingual Chat Demo

Streamlit demo for **Qwen2.5-0.5B** adapted with continual pre-training (CPT)
and supervised fine-tuning (SFT) on Urdu and English.

The interface has four tabs: Chat, Project overview, Evaluation, and Model and
deployment. It uses black text on white, high contrast, automatic right-to-left
Urdu rendering, visible model status, sampling presets, example prompts,
transcript download and clear help text. It follows HCI principles: visibility
of system status, user control, error prevention, recognition over recall,
help and documentation, consistency and accessibility.

## Model loading order

1. `MODEL_ID` env var: merged model repo id or local folder (recommended).
2. `../cpt_sft/merged`: local merged CPT+SFT model, auto-detected when running
   inside the project folder.
3. `ADAPTER_ID` env var: `BASE_MODEL` plus LoRA adapter, merged at load time.
4. Fallback: `Qwen/Qwen2.5-0.5B-Instruct`, used only for interface testing and
   clearly labelled as a fallback.

For the final project model, set:

```text
MODEL_ID = <your-hf-username>/qwen2.5-0.5b-urdu-english-cpt-sft
```

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit chat and project demo |
| `requirements.txt` | Python packages installed by Hugging Face Spaces |
| `README.md` | This Space card (keep the YAML header) |
| `sample_prompts.json` | Example prompts shown in the sidebar |
| `project_data.json` | Dataset, training, evaluation and HCI facts shown in tabs |
| `.streamlit/config.toml` | Monochrome Streamlit theme |
| `upload_to_hf.py` | Helper to upload model or Space folders to the Hub |
| `DEPLOYMENT_INSTRUCTIONS.txt` | Full step-by-step deployment guide |

## Environment variables

| Variable | Meaning |
|---|---|
| `MODEL_ID` | Merged trained model repo id or local folder (recommended) |
| `BASE_MODEL` | Base model for adapter mode (default `Qwen/Qwen2.5-0.5B`) |
| `ADAPTER_ID` | LoRA adapter repo id or local folder (used if `MODEL_ID` is empty) |
| `FALLBACK_MODEL` | Model used if no project model is configured (default `Qwen/Qwen2.5-0.5B-Instruct`) |
| `MAX_HISTORY_TURNS` | Previous user/assistant pairs sent as context (default `4`) |

## Files needed on the Space

Upload `app.py`, `requirements.txt`, `README.md`, `sample_prompts.json`,
`project_data.json` and optionally `.streamlit/config.toml`. See
`DEPLOYMENT_INSTRUCTIONS.txt` for the full deployment steps.

## Model details

The merged CPT+SFT checkpoint is stored in the project at
`member5/cpt_sft/merged` (about 1.98 GB, float32). It is enough to run and
host the demo; no base model or adapter folder is required.

This is a small research model. It can make mistakes, repeat text, mix
languages or stop at the token limit.
