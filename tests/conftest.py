"""
By default the tests use temporary SQLite files. To run the same tests on PostgreSQL (the online database):
    TEST_DATABASE_URL=postgresql://... python -m pytest -q
Use an EMPTY TEST database: every test wipes it.
"""
import os

import pytest

TEST_URL = os.environ.get("TEST_DATABASE_URL", "").strip()
os.environ.pop("DATABASE_URL", None)          # never touch the real online database from a test


@pytest.fixture(autouse=True)
def _database(monkeypatch, request):
    if not TEST_URL:
        yield
        return
    if request.node.name.startswith("test_old_database"):
        pytest.skip("upgrades an old SQLite file")
    import psycopg
    with psycopg.connect(TEST_URL, autocommit=True) as c:
        c.execute("DROP SCHEMA public CASCADE")
        c.execute("CREATE SCHEMA public")
    monkeypatch.setenv("DATABASE_URL", TEST_URL)
    yield
