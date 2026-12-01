"""
database.py
------------
Simple SQLite wrapper for storing noise readings and retrieving history.
"""

import sqlite3
import os
from datetime import datetime, timedelta

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "noise_data.db")


def get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            noise_level_db REAL NOT NULL,
            sound_category TEXT NOT NULL,
            confidence REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def insert_reading(noise_level_db: float, sound_category: str, confidence: float):
    conn = get_connection()
    conn.execute(
        "INSERT INTO readings (timestamp, noise_level_db, sound_category, confidence) VALUES (?, ?, ?, ?)",
        (datetime.utcnow().isoformat(), noise_level_db, sound_category, confidence),
    )
    conn.commit()
    conn.close()


def get_recent_readings(limit: int = 100):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM readings ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in reversed(rows)]


def get_readings_since(hours: int = 24):
    conn = get_connection()
    since = (datetime.utcnow() - timedelta(hours=hours)).isoformat()
    rows = conn.execute(
        "SELECT * FROM readings WHERE timestamp >= ? ORDER BY id ASC", (since,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_readings():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM readings ORDER BY id ASC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def count_readings():
    conn = get_connection()
    n = conn.execute("SELECT COUNT(*) as c FROM readings").fetchone()["c"]
    conn.close()
    return n
