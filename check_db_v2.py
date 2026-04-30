import sqlite3
import os

db_path = r'c:\Users\hp\Downloads\StudyHub_AI_Project final\StudyHub_AI\instance\studyhub.db'
if not os.path.exists(db_path):
    print(f"Database not found at {db_path}")
else:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(note)")
    columns = cursor.fetchall()
    print("Columns in 'note' table:")
    for col in columns:
        print(col)
    conn.close()
