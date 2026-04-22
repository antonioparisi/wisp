//! Meeting persistence layer using `SQLite`.

use rusqlite::{params, Connection, Result};
use std::path::PathBuf;
use std::sync::Mutex;

/// A persisted meeting record.
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct Meeting {
    pub id: i64,
    pub title: String,
    pub started_at: String, // ISO 8601
    pub ended_at: Option<String>,
    pub transcript: String,
    pub summary: Option<String>,
    pub action_items: Option<String>,
}

/// Database handle — created once at app startup.
pub(crate) struct MeetingDb {
    conn: Mutex<Connection>,
}

impl MeetingDb {
    /// Open (or create) the `SQLite` database in the app support directory.
    pub(crate) fn open(dir: &PathBuf) -> Result<Self> {
        let path = dir.join("meetings.db");
        let conn = Connection::open(&path)?;
        let db = Self {
            conn: Mutex::new(conn),
        };
        db.init_schema()?;
        eprintln!("Meeting DB ready at {path:?}");
        Ok(db)
    }

    fn init_schema(&self) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "CREATE TABLE IF NOT EXISTS meetings (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                title       TEXT NOT NULL DEFAULT '',
                started_at  TEXT NOT NULL,
                ended_at    TEXT,
                transcript  TEXT NOT NULL DEFAULT '',
                summary     TEXT,
                action_items TEXT,
                created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
            )",
            [],
        )?;
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_meetings_started_at ON meetings(started_at DESC)",
            [],
        )?;
        conn.execute(
            "CREATE TABLE IF NOT EXISTS meeting_segments (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                meeting_id  INTEGER NOT NULL,
                speaker     TEXT NOT NULL DEFAULT '',
                text        TEXT NOT NULL DEFAULT '',
                created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(meeting_id) REFERENCES meetings(id) ON DELETE CASCADE
            )",
            [],
        )?;
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_segments_meeting_id ON meeting_segments(meeting_id)",
            [],
        )?;
        Ok(())
    }

    /// Insert a new meeting and return its ID.
    pub(crate) fn create_meeting(&self, started_at: &str) -> Result<i64> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO meetings (started_at, transcript) VALUES (?1, '')",
            params![started_at],
        )?;
        Ok(conn.last_insert_rowid())
    }

    /// Append text to an existing meeting transcript.
    pub(crate) fn append_transcript(&self, id: i64, text: &str) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE meetings SET transcript = transcript || ?1 WHERE id = ?2",
            params![text, id],
        )?;
        Ok(())
    }

    /// Mark a meeting as ended and set its title.
    pub(crate) fn end_meeting(&self, id: i64, title: &str, ended_at: &str) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE meetings SET title = ?1, ended_at = ?2 WHERE id = ?3",
            params![title, ended_at, id],
        )?;
        Ok(())
    }

    /// Update summary and action items for a meeting.
    #[allow(dead_code)]
    pub(crate) fn set_summary(&self, id: i64, summary: &str, action_items: &str) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE meetings SET summary = ?1, action_items = ?2 WHERE id = ?3",
            params![summary, action_items, id],
        )?;
        Ok(())
    }

    /// List all meetings, most recent first.
    pub(crate) fn list_meetings(&self) -> Result<Vec<Meeting>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, title, started_at, ended_at, transcript, summary, action_items
             FROM meetings ORDER BY started_at DESC",
        )?;
        let meetings = stmt
            .query_map([], |row| {
                Ok(Meeting {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    started_at: row.get(2)?,
                    ended_at: row.get(3)?,
                    transcript: row.get(4)?,
                    summary: row.get(5)?,
                    action_items: row.get(6)?,
                })
            })?
            .collect::<Result<Vec<_>>>()?;
        Ok(meetings)
    }

    /// Get a single meeting by ID.
    pub(crate) fn get_meeting(&self, id: i64) -> Result<Option<Meeting>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, title, started_at, ended_at, transcript, summary, action_items
             FROM meetings WHERE id = ?1",
        )?;
        let mut rows = stmt.query(params![id])?;
        if let Some(row) = rows.next()? {
            Ok(Some(Meeting {
                id: row.get(0)?,
                title: row.get(1)?,
                started_at: row.get(2)?,
                ended_at: row.get(3)?,
                transcript: row.get(4)?,
                summary: row.get(5)?,
                action_items: row.get(6)?,
            }))
        } else {
            Ok(None)
        }
    }

    /// Search meeting transcripts and titles.
    pub(crate) fn search_meetings(&self, query: &str) -> Result<Vec<Meeting>> {
        let pattern = format!("%{query}%");
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, title, started_at, ended_at, transcript, summary, action_items
             FROM meetings
             WHERE title LIKE ?1 OR transcript LIKE ?1 OR summary LIKE ?1
             ORDER BY started_at DESC",
        )?;
        let meetings = stmt
            .query_map(params![pattern], |row| {
                Ok(Meeting {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    started_at: row.get(2)?,
                    ended_at: row.get(3)?,
                    transcript: row.get(4)?,
                    summary: row.get(5)?,
                    action_items: row.get(6)?,
                })
            })?
            .collect::<Result<Vec<_>>>()?;
        Ok(meetings)
    }

    /// Update a meeting title.
    pub(crate) fn update_title(&self, id: i64, title: &str) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE meetings SET title = ?1 WHERE id = ?2",
            params![title, id],
        )?;
        Ok(())
    }

    /// Delete a meeting by ID.
    pub(crate) fn delete_meeting(&self, id: i64) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute("DELETE FROM meetings WHERE id = ?1", params![id])?;
        Ok(())
    }

    /// Add a transcript segment with speaker label.
    pub(crate) fn add_segment(&self, meeting_id: i64, speaker: &str, text: &str) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO meeting_segments (meeting_id, speaker, text) VALUES (?1, ?2, ?3)",
            params![meeting_id, speaker, text],
        )?;
        Ok(())
    }

    /// Get all segments for a meeting, in order.
    pub(crate) fn get_segments(&self, meeting_id: i64) -> Result<Vec<(String, String)>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT speaker, text FROM meeting_segments WHERE meeting_id = ?1 ORDER BY id",
        )?;
        let rows = stmt
            .query_map(params![meeting_id], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?
            .collect::<Result<Vec<_>>>()?;
        Ok(rows)
    }
}
