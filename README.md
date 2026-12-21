# Multilingual Voice-Based AI Customer Support Assistant

A production-oriented, research-grade **Multilingual Voice-Based AI Customer Support Assistant** supporting **English (`en`)** and **Hindi (`hi`)** with local open-source models and automatic CPU/CUDA GPU detection.

## Architecture

Voice Input -> Audio Preprocessing (16kHz mono) -> Language Detection & ASR (`faster-whisper`) -> NLP Intent & Entity Extraction -> Multilingual RAG (`paraphrase-multilingual-MiniLM-L12-v2` + `FAISS`) -> Grounded Response Generation (`google/flan-t5-small` + extractive fallback) -> Text-to-Speech (`edge-tts`) -> Spoken Playback.

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Hardware Diagnostics:**
   ```bash
   python scripts/hardware_diagnostics.py
   ```

3. **Start the FastAPI Backend:**
   ```bash
   uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

4. **Start the Streamlit Frontend:**
   ```bash
   streamlit run app/frontend/streamlit_app.py
   ```

5. **Run Tests:**
   ```bash
   pytest
   ```
