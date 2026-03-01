import sqlite3
import json
import os
from datetime import datetime

class Database:
    def __init__(self, db_path="powerbank.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Create detections table
            cursor.execute('''
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                detected_at DATETIME NOT NULL,
                has_3c_logo BOOLEAN NOT NULL,
                mah_value INTEGER,
                is_compliant BOOLEAN NOT NULL,
                non_compliant_reasons TEXT,
                detection_mode VARCHAR(20) NOT NULL,
                ocr_raw_texts TEXT,
                snapshot_path VARCHAR(255)
            )
            ''')
            
            # Create rules table
            cursor.execute('''
            CREATE TABLE IF NOT EXISTS rules (
                id INTEGER PRIMARY KEY DEFAULT 1,
                mah_limit INTEGER DEFAULT 20000,
                require_3c BOOLEAN DEFAULT 1,
                updated_at DATETIME
            )
            ''')
            
            # Initialize default rule if not exists
            cursor.execute('SELECT COUNT(*) FROM rules')
            if cursor.fetchone()[0] == 0:
                cursor.execute(
                    'INSERT INTO rules (id, mah_limit, require_3c, updated_at) VALUES (1, 20000, 1, ?)',
                    (datetime.utcnow().isoformat(),)
                )
            conn.commit()

    def insert_detection(self, data):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
            INSERT INTO detections 
            (detected_at, has_3c_logo, mah_value, is_compliant, non_compliant_reasons, 
             detection_mode, ocr_raw_texts, snapshot_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                datetime.utcnow().isoformat(),
                data.get("has_3c_logo"),
                data.get("mah_value"),
                data.get("is_compliant"),
                json.dumps(data.get("non_compliant_reasons", [])),
                data.get("detection_mode", "unknown"),
                json.dumps(data.get("ocr_raw_texts", [])),
                data.get("snapshot_path")
            ))
            conn.commit()
            return cursor.lastrowid

    def get_detections(self, limit=20, offset=0, compliant_only=None):
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            query = 'SELECT * FROM detections'
            params = []
            
            if compliant_only is not None:
                query += ' WHERE is_compliant = ?'
                params.append(compliant_only)
                
            query += ' ORDER BY detected_at DESC LIMIT ? OFFSET ?'
            params.extend([limit, offset])
            
            cursor.execute(query, params)
            rows = [dict(row) for row in cursor.fetchall()]
            
            # Parse JSON fields
            for row in rows:
                row["non_compliant_reasons"] = json.loads(row["non_compliant_reasons"])
                row["ocr_raw_texts"] = json.loads(row["ocr_raw_texts"])
            return rows
            
    def get_rules(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute('SELECT mah_limit, require_3c FROM rules WHERE id=1')
            return dict(cursor.fetchone())

    def update_rules(self, mah_limit, require_3c):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                UPDATE rules 
                SET mah_limit=?, require_3c=?, updated_at=?
                WHERE id=1
            ''', (mah_limit, require_3c, datetime.utcnow().isoformat()))
            conn.commit()
            return cursor.rowcount > 0
