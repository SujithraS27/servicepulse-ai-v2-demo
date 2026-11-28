"""Read-only SQLAlchemy database session management for V2 cleaned SQLite database."""

from __future__ import annotations

from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from v2.backend.config import DB_PATH


def create_v2_engine(db_path=DB_PATH):
    uri = f"sqlite:///file:{db_path.as_posix()}?mode=ro&uri=true"
    eng = create_engine(uri, connect_args={"check_same_thread": False})

    @event.listens_for(eng, "connect")
    def _set_pragma(dbapi_conn, _conn_record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA query_only = ON")
        cur.close()

    return eng


engine = create_v2_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def get_db() -> Generator[Session, None, None]:
    """Yield a read-only SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
