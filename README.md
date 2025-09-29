# PDF2Talk

PDF2Talk turns long-form research papers into an approachable summary, bullet point highlights, and an MP3 narration you can listen to anywhere.

## Features

- 📄 Upload any PDF research paper.
- 🧠 Uses Ollama's local LLMs with embedding-based chunk selection to stay grounded in the paper.
- 🗒️ Generates a concise, plain-language summary plus key takeaways.
- 🔊 Produces a natural-sounding MP3 narration of the entire paper with Google Text-to-Speech.
- 🌐 Gradio front-end for a simple, shareable UI.

## Prerequisites

1. **Python 3.9+**
2. **Ollama** installed and running locally. Follow the instructions at <https://ollama.ai>.
3. **Models pulled into Ollama**:
   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3
   ```
4. **Internet access** for Google Text-to-Speech (gTTS) during audio generation.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the app

Ensure Ollama is running (`ollama serve`) and then start the Gradio interface:

```bash
python app.py
```

Open the printed URL in your browser, upload a research paper PDF, and the app will produce:

- A summary written in accessible language
- 3–5 key bullet points
- A downloadable MP3 narration of the full paper

## Testing

```bash
pytest
```

## Configuration

- **LLM models**: Adjust the `generation_model` or `embedding_model` in `app.py` by passing arguments to `OllamaSummarizer`.
- **TTS voice**: Adjust the `language`, `slow`, or `tld` parameters in `SpeechSynthesizer` (in `pdf2talk/tts.py`) to tune the gTTS voice.

## Known limitations & tips

- Extracting text from PDFs with heavy math or scanned images may yield limited results.
- The first request may take longer while models download and warm up.
- For best summaries, upload the final PDF version (not slide decks or posters).
- The first audio request requires an internet connection for gTTS.
- Full-paper narration can take several minutes for long PDFs and produces larger MP3 files.
