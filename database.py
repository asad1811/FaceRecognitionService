# database.py
import io
import sqlite3
import numpy as np
import datetime

CREATE_TABLE_SQL = '''
CREATE TABLE IF NOT EXISTS embeddings (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 person_id TEXT,
 name TEXT,
 image_path TEXT,
 embedding BLOB,
 dim INTEGER,
 timestamp TEXT
);
'''

class EmbeddingDB:
    def __init__(self, path="embeddings.db"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute(CREATE_TABLE_SQL)
        self.conn.commit()

    def add(self, emb, pid, name, img_path=""):
        ts = datetime.datetime.utcnow().isoformat() + "Z"
        blob = io.BytesIO()
        np.save(blob, emb)
        data = blob.getvalue()
        self.conn.execute(
            'INSERT INTO embeddings(person_id,name,image_path,embedding,dim,timestamp) VALUES (?,?,?,?,?,?)',
            (pid, name, img_path, data, emb.size, ts)
        )
        self.conn.commit()

    def list_all(self):
        rows = self.conn.execute('SELECT person_id,name,embedding FROM embeddings').fetchall()
        out = []
        for r in rows:
            pid, name, emb_blob = r
            emb = np.load(io.BytesIO(emb_blob), allow_pickle=False).flatten()
            out.append((pid, name, emb))
        return out
