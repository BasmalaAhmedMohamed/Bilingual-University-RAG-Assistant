"""OpenAI Speech-to-Text service supporting Arabic, English, and code-switched academic voice queries."""

import io
from typing import Literal

from openai import AsyncOpenAI

from campus_mind.schemas import TranscriptResponse
from campus_mind.utils.arabic import detect_question_language, normalize_unicode_display

BILINGUAL_STT_PROMPT = (
    "University student question in Arabic, English, or mixed Arabic and English "
    "(e.g., Machine Learning, supervised learning, قواعد العمل, أخلاقيات العمل)."
)


class SpeechToTextService:
    """Transcribes student audio files using gpt-4o-transcribe with whisper-1 fallback."""

    def __init__(
        self,
        client: AsyncOpenAI,
        primary_model: str = "gpt-4o-transcribe",
        fallback_model: str = "whisper-1",
    ) -> None:
        self._client = client
        self._primary_model = primary_model
        self._fallback_model = fallback_model

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "question.wav",
        language_hint: Literal["ar", "en"] | None = None,
    ) -> TranscriptResponse:
        if not audio_bytes:
            raise ValueError("Audio payload is empty.")

        models_to_try = [self._primary_model]
        if self._fallback_model and self._fallback_model != self._primary_model:
            models_to_try.append(self._fallback_model)

        last_error: Exception | None = None
        for model_name in models_to_try:
            audio_file = io.BytesIO(audio_bytes)
            audio_file.name = filename or "question.wav"
            try:
                kwargs: dict = {
                    "model": model_name,
                    "file": audio_file,
                    "prompt": BILINGUAL_STT_PROMPT,
                }
                if language_hint:
                    kwargs["language"] = language_hint
                result = await self._client.audio.transcriptions.create(**kwargs)
                clean_text = normalize_unicode_display(result.text or "")
                detected = detect_question_language(clean_text)
                return TranscriptResponse(
                    text=clean_text,
                    detected_language=detected,
                    model_used=model_name,
                )
            except Exception as exc:
                last_error = exc
                continue

        raise RuntimeError(f"Speech-to-text failed for all models: {last_error}")
