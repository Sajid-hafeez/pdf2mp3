"""Text-to-speech support for generating human-like narration."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Iterator, Optional

from gtts import gTTS


class SpeechSynthesizer:
    """Convert text into an MP3 audio file using Google TTS voices."""

    def __init__(
        self,
        *,
        language: str = "en",
        slow: bool = False,
        tld: str = "com",
        max_chunk_chars: int = 4000,
    ) -> None:
        if max_chunk_chars <= 0:
            raise ValueError("max_chunk_chars must be positive")

        self.language = language
        self.slow = slow
        self.tld = tld
        self.max_chunk_chars = max_chunk_chars

    def synthesize_to_mp3(
        self,
        text: str,
        output_path: Optional[Path | str] = None,
        *,
        max_chunk_chars: Optional[int] = None,
    ) -> Path:
        """Synthesize speech from the provided text and return the MP3 path."""
        cleaned_text = " ".join(text.split())
        if not cleaned_text:
            raise ValueError("Cannot synthesize empty text")

        chunk_limit = max_chunk_chars or self.max_chunk_chars
        if chunk_limit <= 0:
            raise ValueError("max_chunk_chars must be positive")

        mp3_path = self._prepare_output_path(output_path)

        chunks_emitted = False
        with open(mp3_path, "wb") as fp:
            for chunk in self._chunk_text(cleaned_text, chunk_limit):
                chunks_emitted = True
                gTTS(text=chunk, lang=self.language, slow=self.slow, tld=self.tld).write_to_fp(fp)
            fp.flush()

        if not chunks_emitted:
            raise ValueError("No text chunks were generated for synthesis")

        return mp3_path

    def _prepare_output_path(self, output_path: Optional[Path | str]) -> Path:
        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            return path

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            return Path(tmp.name)

    def _chunk_text(self, text: str, max_chars: int) -> Iterator[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        buffer = ""
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(sentence) > max_chars:
                if buffer:
                    yield buffer.strip()
                    buffer = ""
                for start in range(0, len(sentence), max_chars):
                    chunk = sentence[start : start + max_chars].strip()
                    if chunk:
                        yield chunk
                continue

            projected_length = len(buffer) + len(sentence) + (1 if buffer else 0)
            if projected_length <= max_chars:
                buffer = f"{buffer} {sentence}".strip()
            else:
                if buffer:
                    yield buffer.strip()
                buffer = sentence

        if buffer:
            yield buffer.strip()