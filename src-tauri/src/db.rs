//! Meeting persistence layer using `SQLite`.

use rusqlite::{params, Connection, Result, Row};
use std::path::Path;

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

const MEETING_COLUMNS: &str =
    "SELECT id, title, started_at, ended_at, transcript, summary, action_items FROM meetings";

impl Meeting {
    fn from_row(row: &Row<'_>) -> Result<Self> {
        Ok(Self {
            id: row.get(0)?,
            title: row.get(1)?,
            started_at: row.get(2)?,
            ended_at: row.get(3)?,
            transcript: row.get(4)?,
            summary: row.get(5)?,
            action_items: row.get(6)?,
        })
    }
}

/// Database handle — created once at app startup. Callers serialize access
/// through the mutex in `AppState`.
pub(crate) struct MeetingDb {
    conn: Connection,
}

impl MeetingDb {
    /// Open (or create) the `SQLite` database in the app support directory.
    pub(crate) fn open(dir: &Path) -> Result<Self> {
        let path = dir.join("meetings.db");
        let conn = Connection::open(&path)?;
        // `foreign_keys` makes `ON DELETE CASCADE` work for segments; WAL keeps
        // reads responsive while the transcription loop writes.
        conn.execute_batch(
            "PRAGMA foreign_keys = ON;
             PRAGMA journal_mode = WAL;
             CREATE TABLE IF NOT EXISTS meetings (
                 id           INTEGER PRIMARY KEY AUTOINCREMENT,
                 title        TEXT NOT NULL DEFAULT '',
                 started_at   TEXT NOT NULL,
                 ended_at     TEXT,
                 transcript   TEXT NOT NULL DEFAULT '',
                 summary      TEXT,
                 action_items TEXT,
                 created_at   DATETIME DEFAULT CURRENT_TIMESTAMP
             );
             CREATE INDEX IF NOT EXISTS idx_meetings_started_at ON meetings(started_at DESC);
             CREATE TABLE IF NOT EXISTS meeting_segments (
                 id          INTEGER PRIMARY KEY AUTOINCREMENT,
                 meeting_id  INTEGER NOT NULL,
                 speaker     TEXT NOT NULL DEFAULT '',
                 text        TEXT NOT NULL DEFAULT '',
                 created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
                 FOREIGN KEY(meeting_id) REFERENCES meetings(id) ON DELETE CASCADE
             );
             CREATE INDEX IF NOT EXISTS idx_segments_meeting_id ON meeting_segments(meeting_id);
             -- Segments orphaned before foreign keys were enforced.
             DELETE FROM meeting_segments WHERE meeting_id NOT IN (SELECT id FROM meetings);",
        )?;
        eprintln!("Meeting DB ready at {}", path.display());
        Ok(Self { conn })
    }

    /// Insert a new meeting and return its ID.
    pub(crate) fn create_meeting(&self, started_at: &str) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO meetings (started_at, transcript) VALUES (?1, '')",
            params![started_at],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Append a transcribed chunk: extends the full transcript and records
    /// the speaker-labelled segment, atomically.
    pub(crate) fn append_chunk(&mut self, id: i64, speaker: &str, text: &str) -> Result<()> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "UPDATE meetings SET transcript = transcript || ?1 || ' ' WHERE id = ?2",
            params![text, id],
        )?;
        tx.execute(
            "INSERT INTO meeting_segments (meeting_id, speaker, text) VALUES (?1, ?2, ?3)",
            params![id, speaker, text],
        )?;
        tx.commit()
    }

    /// Mark a meeting as ended and set its title.
    pub(crate) fn end_meeting(&self, id: i64, title: &str, ended_at: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE meetings SET title = ?1, ended_at = ?2 WHERE id = ?3",
            params![title, ended_at, id],
        )?;
        Ok(())
    }

    /// Update summary and action items for a meeting.
    pub(crate) fn set_summary(&self, id: i64, summary: &str, action_items: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE meetings SET summary = ?1, action_items = ?2 WHERE id = ?3",
            params![summary, action_items, id],
        )?;
        Ok(())
    }

    /// List all meetings, most recent first.
    pub(crate) fn list_meetings(&self) -> Result<Vec<Meeting>> {
        self.conn
            .prepare(&format!("{MEETING_COLUMNS} ORDER BY started_at DESC"))?
            .query_map([], Meeting::from_row)?
            .collect()
    }

    /// Get a single meeting by ID.
    pub(crate) fn get_meeting(&self, id: i64) -> Result<Option<Meeting>> {
        let mut stmt = self
            .conn
            .prepare(&format!("{MEETING_COLUMNS} WHERE id = ?1"))?;
        let mut rows = stmt.query_map(params![id], Meeting::from_row)?;
        rows.next().transpose()
    }

    /// Update a meeting title.
    pub(crate) fn update_title(&self, id: i64, title: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE meetings SET title = ?1 WHERE id = ?2",
            params![title, id],
        )?;
        Ok(())
    }

    /// Delete a meeting (its segments cascade).
    pub(crate) fn delete_meeting(&self, id: i64) -> Result<()> {
        self.conn
            .execute("DELETE FROM meetings WHERE id = ?1", params![id])?;
        Ok(())
    }

    /// Get all segments for a meeting, in order.
    pub(crate) fn get_segments(&self, meeting_id: i64) -> Result<Vec<(String, String)>> {
        self.conn
            .prepare(
                "SELECT speaker, text FROM meeting_segments WHERE meeting_id = ?1 ORDER BY id",
            )?
            .query_map(params![meeting_id], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meeting_lifecycle() {
        let dir = std::env::temp_dir().join(format!("wisp-db-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut db = MeetingDb::open(&dir).unwrap();

        let id = db.create_meeting("2026-10-01T10:00:00Z").unwrap();
        db.append_chunk(id, "You", "hello").unwrap();
        db.append_chunk(id, "Participant", "world").unwrap();
        db.end_meeting(id, "hello", "2026-10-01T10:05:00Z").unwrap();

        let m = db.get_meeting(id).unwrap().unwrap();
        assert_eq!(m.transcript, "hello world ");
        assert_eq!(db.get_segments(id).unwrap().len(), 2);
        assert_eq!(db.list_meetings().unwrap().len(), 1);

        db.delete_meeting(id).unwrap();
        assert!(db.get_meeting(id).unwrap().is_none());
        assert!(db.get_segments(id).unwrap().is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }
}
