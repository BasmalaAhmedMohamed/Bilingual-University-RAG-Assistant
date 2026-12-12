"""SQLite persistence for documents, sessions, chat messages, and rolling memory summaries."""

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite

from campus_mind.schemas import (
    ChatMessageRecord,
    DocumentCategory,
    DocumentRecord,
    LanguageCode,
    PageCitation,
    QueryRoute,
    SessionSummary,
)


class SQLiteStore:
    """Async SQLite repository for document registry and persistent chat memory."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    async def init_db(self) -> None:
        """Create tables if they do not already exist."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute("PRAGMA foreign_keys = ON;")
            await db.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    doc_name TEXT NOT NULL,
                    file_hash TEXT NOT NULL UNIQUE,
                    doc_category TEXT NOT NULL,
                    subject_name TEXT NOT NULL,
                    language TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    running_summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    route TEXT,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    input_mode TEXT NOT NULL DEFAULT 'text',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
                """
            )
            await db.commit()

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------

    async def save_document(self, record: DocumentRecord) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO documents (
                    doc_id, doc_name, file_hash, doc_category,
                    subject_name, language, page_count, chunk_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.doc_id,
                    record.doc_name,
                    record.file_hash,
                    record.doc_category.value,
                    record.subject_name,
                    record.language.value,
                    record.page_count,
                    record.chunk_count,
                    record.created_at.isoformat(),
                ),
            )
            await db.commit()

    async def get_document_by_hash(self, file_hash: str) -> DocumentRecord | None:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM documents WHERE file_hash = ?", (file_hash,)
            )
            row = await cursor.fetchone()
            return self._row_to_document(row) if row else None

    async def get_document(self, doc_id: str) -> DocumentRecord | None:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
            row = await cursor.fetchone()
            return self._row_to_document(row) if row else None

    async def list_documents(self) -> list[DocumentRecord]:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM documents ORDER BY created_at DESC")
            rows = await cursor.fetchall()
            return [self._row_to_document(row) for row in rows]

    async def list_subjects(self) -> list[str]:
        async with aiosqlite.connect(self._db_path) as db:
            cursor = await db.execute(
                "SELECT DISTINCT subject_name FROM documents ORDER BY subject_name ASC"
            )
            rows = await cursor.fetchall()
            return [str(r[0]) for r in rows]

    async def delete_document(self, doc_id: str) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            await db.commit()

    @staticmethod
    def _row_to_document(row: aiosqlite.Row) -> DocumentRecord:
        return DocumentRecord(
            doc_id=row["doc_id"],
            doc_name=row["doc_name"],
            file_hash=row["file_hash"],
            doc_category=DocumentCategory(row["doc_category"]),
            subject_name=row["subject_name"],
            language=LanguageCode(row["language"]),
            page_count=int(row["page_count"]),
            chunk_count=int(row["chunk_count"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    # ------------------------------------------------------------------
    # Sessions & Messages
    # ------------------------------------------------------------------

    async def create_session(self, title: str = "New Chat", session_id: str | None = None) -> SessionSummary:
        sid = session_id or str(uuid.uuid4())
        now = datetime.now(UTC).isoformat()
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO sessions (session_id, title, running_summary, created_at, updated_at)
                VALUES (?, ?, '', ?, ?)
                """,
                (sid, title, now, now),
            )
            await db.commit()
        return SessionSummary(
            session_id=sid,
            title=title,
            running_summary="",
            created_at=datetime.fromisoformat(now),
            updated_at=datetime.fromisoformat(now),
        )

    async def ensure_session(self, session_id: str | None, first_question: str = "") -> SessionSummary:
        if session_id:
            existing = await self.get_session(session_id)
            if existing is not None:
                return existing
        title = (first_question.strip()[:48] + "...") if len(first_question.strip()) > 48 else (first_question.strip() or "New Chat")
        return await self.create_session(title=title, session_id=session_id)

    async def get_session(self, session_id: str) -> SessionSummary | None:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            )
            row = await cursor.fetchone()
            return self._row_to_session(row) if row else None

    async def list_sessions(self) -> list[SessionSummary]:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM sessions ORDER BY updated_at DESC")
            rows = await cursor.fetchall()
            return [self._row_to_session(row) for row in rows]

    async def delete_session(self, session_id: str) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute("PRAGMA foreign_keys = ON;")
            await db.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            await db.commit()

    async def update_session_summary(self, session_id: str, running_summary: str) -> None:
        now = datetime.now(UTC).isoformat()
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                "UPDATE sessions SET running_summary = ?, updated_at = ? WHERE session_id = ?",
                (running_summary, now, session_id),
            )
            await db.commit()

    async def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        route: QueryRoute | None = None,
        citations: list[PageCitation] | None = None,
        input_mode: str = "text",
    ) -> ChatMessageRecord:
        now = datetime.now(UTC).isoformat()
        citations_json = json.dumps([c.model_dump() for c in (citations or [])], ensure_ascii=False)
        async with aiosqlite.connect(self._db_path) as db:
            cursor = await db.execute(
                """
                INSERT INTO messages (session_id, role, content, route, citations_json, input_mode, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    route.value if route else None,
                    citations_json,
                    input_mode,
                    now,
                ),
            )
            msg_id = int(cursor.lastrowid or 0)
            await db.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            await db.commit()

        return ChatMessageRecord(
            id=msg_id,
            session_id=session_id,
            role=role,  # type: ignore[arg-type]
            content=content,
            route=route,
            citations=citations or [],
            input_mode=input_mode,  # type: ignore[arg-type]
            created_at=datetime.fromisoformat(now),
        )

    async def get_messages(self, session_id: str, limit: int | None = None) -> list[ChatMessageRecord]:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            if limit is not None:
                cursor = await db.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?
                    ) sub ORDER BY id ASC
                    """,
                    (session_id, limit),
                )
            else:
                cursor = await db.execute(
                    "SELECT * FROM messages WHERE session_id = ? ORDER BY id ASC",
                    (session_id,),
                )
            rows = await cursor.fetchall()
            return [self._row_to_message(row) for row in rows]

    async def count_messages(self, session_id: str) -> int:
        async with aiosqlite.connect(self._db_path) as db:
            cursor = await db.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?", (session_id,)
            )
            row = await cursor.fetchone()
            return int(row[0]) if row else 0

    @staticmethod
    def _row_to_session(row: aiosqlite.Row) -> SessionSummary:
        return SessionSummary(
            session_id=row["session_id"],
            title=row["title"],
            running_summary=row["running_summary"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    @staticmethod
    def _row_to_message(row: aiosqlite.Row) -> ChatMessageRecord:
        raw_citations = json.loads(row["citations_json"] or "[]")
        return ChatMessageRecord(
            id=int(row["id"]),
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            route=QueryRoute(row["route"]) if row["route"] else None,
            citations=[PageCitation(**c) for c in raw_citations],
            input_mode=row["input_mode"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )
