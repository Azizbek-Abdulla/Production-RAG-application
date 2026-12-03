import sqlite3
from pathlib import Path

from app.config import settings


def get_connection() -> sqlite3.Connection:
    db_path = Path(settings.database_url)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(database=db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("""
                    CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, 
                    session_id TEXT NOT NULL, 
                    role TEXT NOT NULL CHECK(role IN ("user", "assistant")), 
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)
                """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_session_id ON messages(session_id, id)")
    conn.commit()
    return conn

def save_turn(session_id: str, user_text: str, assistant_text: str) -> None:
    with get_connection() as conn:
        conn.executemany("""
                    INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)""",
                     [
                         (session_id, "user", user_text),
                         (session_id, "assistant", assistant_text)
                     ],
                    )

def get_history(session_id: str, limit: int = 10) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute("""
                    SELECT role, content FROM messages
                    WHERE session_id = ?
                    ORDER BY id DESC                
                    LIMIT ?""",
                    (session_id, limit),).fetchall()
                    
    return [{"role": role, "content": content} for role, content in reversed(rows)]

def clear_history(session_id: str) -> None:
    with get_connection() as conn:
        conn.execute("""DELETE FROM messages
                        WHERE session_id = ?""",
                     (session_id,))

def list_sessions() -> list[dict[str, str]]:
    """Returns all unique sessions with their first user message as a preview title."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT 
                session_id,
                (
                    SELECT content 
                    FROM messages m2 
                    WHERE m2.session_id = m1.session_id AND m2.role = 'user' 
                    ORDER BY m2.id ASC LIMIT 1
                ) AS title,
                MAX(id) AS last_msg_id
            FROM messages m1
            GROUP BY session_id
            ORDER BY last_msg_id DESC
            """
        ).fetchall()
    return [
        {
            "session_id": row[0],
            "title": (
                        (row[1][:35] + "...") if row[1] and 
                        len(row[1]) > 35 else (row[1] or "New Chat")
                    ),

        }
        for row in rows
    ]