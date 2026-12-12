"""LLM-based user query router for general chat, subject material, and university rules."""

from openai import AsyncOpenAI

from campus_mind.schemas import ChatMessageRecord, QueryRoute, RouterDecision

ROUTER_SYSTEM_PROMPT = """You are the query router for Campus Mind, a bilingual (Arabic & English) university student assistant.
Classify the student's latest message into one of three routes using the conversation history for context:

1. `general_query`: Greetings, thanks, small talk, or meta questions about what Campus Mind can do.
2. `subject_material`: Questions about academic course topics, lectures, algorithms, theories, ethics material, definitions, diagrams, or follow-ups on academic subjects.
3. `university_rules`: Questions about university policies, work rules (قواعد العمل), regulations, schedules, employee attendance hours, organizational/company improvement charts, or administrative data-submission workflows.

Also:
- Detect the user's question language (`"ar"` or `"en"`).
- If the route is `subject_material` and the question matches one of the available subject names provided, set `inferred_subject` to that exact subject name; otherwise set `inferred_subject` to null.
- Never classify a follow-up question (e.g. "What about the second one?", "اشرح النقطة الرابعة") as `general_query` if the recent history is about a subject or university rule.
"""


def format_recent_history(
    messages: list[ChatMessageRecord],
    running_summary: str,
) -> str:
    """Format rolling summary and recent turns for prompt context."""
    parts: list[str] = []
    if running_summary.strip():
        parts.append(f"Conversation summary so far:\n{running_summary.strip()}")
    if messages:
        lines = [f"{m.role.upper()}: {m.content}" for m in messages]
        parts.append("Recent turns:\n" + "\n".join(lines))
    return "\n\n".join(parts) if parts else "No prior conversation history."


class QueryRouter:
    """Routes student queries to general chat, subject material, or university rules."""

    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self._client = client
        self._model = model

    async def route(
        self,
        question: str,
        recent_history: list[ChatMessageRecord],
        running_summary: str,
        available_subjects: list[str],
    ) -> RouterDecision:
        history_block = format_recent_history(recent_history, running_summary)
        subjects_str = ", ".join(available_subjects) if available_subjects else "None indexed yet"
        user_prompt = (
            f"Available indexed subjects: {subjects_str}\n\n"
            f"{history_block}\n\n"
            f"Latest student message: {question}"
        )

        completion = await self._client.beta.chat.completions.parse(
            model=self._model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format=RouterDecision,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            return RouterDecision(
                route=QueryRoute.SUBJECT_MATERIAL,
                detected_language="en",
                inferred_subject=None,
                reasoning="Fallback route when router output was empty.",
            )
        return parsed
