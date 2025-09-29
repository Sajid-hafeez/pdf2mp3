"""Gradio application for converting research papers into summaries and audio."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import gradio as gr
from ollama import Client

from pdf2talk.processing import chunk_text, extract_text_from_pdf
from pdf2talk.summarizer import OllamaSummarizer
from pdf2talk.tts import SpeechSynthesizer


OLLAMA_CLIENT = Client()
SUMMARIZER = OllamaSummarizer(client=OLLAMA_CLIENT)
SYNTHESIZER = SpeechSynthesizer()


def _format_key_points(points: list[str]) -> str:
    return "\n".join(f"• {point}" for point in points)


def _empty_response(message: str) -> Tuple[str, str, Optional[str]]:
    return (message, "", None)


def generate_outputs(pdf_file: gr.File) -> Tuple[str, str, Optional[str]]:
    if pdf_file is None:
        return _empty_response("Please upload a PDF file.")

    pdf_path = Path(pdf_file.name)
    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        return _empty_response("No extractable text found in the PDF.")

    chunks = chunk_text(text)
    if not chunks:
        return _empty_response("Failed to create meaningful text chunks from the PDF.")

    try:
        summary_result = SUMMARIZER.summarize_document(chunks)
    except Exception as exc:  # noqa: BLE001
        return _empty_response(f"Summarization failed: {exc}")

    summary_text = summary_result.summary
    key_points_text = _format_key_points(summary_result.key_points)
    audio_path: Optional[str] = None

    try:
        mp3_path = SYNTHESIZER.synthesize_to_mp3(text)
        audio_path = str(mp3_path)
    except Exception as exc:  # noqa: BLE001
        summary_text = f"{summary_text}\n\n(Audio narration of the full paper unavailable: {exc})"

    return (
        summary_text,
        key_points_text,
        audio_path,
    )


def build_interface() -> gr.Interface:
    description = (
    "Upload a research paper (PDF) to generate a plain-language summary, key insights, "
    "and a full-paper MP3 narration you can listen to on the go."
    )

    return gr.Interface(
        fn=generate_outputs,
        inputs=gr.File(label="Research paper (PDF)", file_types=[".pdf"]),
        outputs=[
            gr.Textbox(label="Summary", lines=8),
            gr.Textbox(label="Key Points", lines=6),
            gr.Audio(label="Narration", type="filepath"),
        ],
        title="PDF2Talk",
        description=description,
        flagging_mode="never",
        analytics_enabled=False,
    )


def main() -> None:
    interface = build_interface()
    interface.launch()


if __name__ == "__main__":
    main()
