"""Conversational coreference resolution and bilingual (AR/EN) query rewriting."""

from openai import AsyncOpenAI

from campus_mind.rag.router import format_recent_history
from campus_mind.schemas import ChatMessageRecord, RewrittenQueries

REWRITER_SYSTEM_PROMPT = """You are a bilingual (Arabic & English) search query rewriter for a university RAG system.
Documents in the database may be in Arabic, English, or mixed bilingual format. Students can ask in either language.

Given the conversation history and the student's latest question, produce:
1. `standalone_query`: Rewrite the question so it is completely self-contained (resolving pronouns like "it", "the second one", "هذه القاعدة", "النوع الثاني" from history).
2. `arabic_query`: A clear Arabic search query expressing the standalone question and domain terms.
3. `english_query`: A clear English search query expressing the standalone question and domain terms.
4. `lexical_keywords`: 4 to 8 high-signal Arabic and English keywords, rule numbers, entity names, or technical terms for BM25 lexical search.
"""


class BilingualQueryRewriter:
    """Resolves conversational references and expands queries across Arabic and English."""

    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self._client = client
        self._model = model

    async def rewrite(
        self,
        question: str,
        recent_history: list[ChatMessageRecord],
        running_summary: str,
    ) -> RewrittenQueries:
        history_block = format_recent_history(recent_history, running_summary)
        user_prompt = (
            f"{history_block}\n\n"
            f"Latest student question: {question}"
        )

        completion = await self._client.beta.chat.completions.parse(
            model=self._model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": REWRITER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format=RewrittenQueries,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            return RewrittenQueries(
                standalone_query=question,
                arabic_query=question,
                english_query=question,
                lexical_keywords=[question],
            )
        return parsed
