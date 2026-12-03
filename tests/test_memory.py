from pathlib import Path

import pytest

from app.config import settings
from database import memory


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    test_db_path = Path(tmp_path / "test.db")

    monkeypatch.setattr(settings, "database_url", str(test_db_path))
    yield test_db_path

def test_save_turn_and_get_history():
    memory.save_turn("ses_1", "hello", "hi")
    memory.save_turn("ses_1", "give me help with this top", "i can help you " \
    "with me pleasure")

    history = memory.get_history(session_id="ses_1")
    assert history == [{"role": "user", "content": "hello"}, 
                       {"role": "assistant", "content": "hi"},
                       {"role": "user", "content": "give me help with this top"}, 
                       {"role": "assistant", "content": "i can help you with me pleasure"}]
    sessions = memory.list_sessions()
    assert len(sessions) == 1 and sessions[0]["session_id"] == "ses_1"

def test_clear_history():
    memory.save_turn("ses_1", "delete session", "I will delete it")
    memory.save_turn("ses_2", "keep this", "I will keep it")

    memory.clear_history("ses_1")

    assert memory.get_history("ses_1") == []
    assert memory.get_history("ses_2") == [{"role": "user", "content": "keep this"},
                                           {"role": "assistant", "content": "I will keep it"}]