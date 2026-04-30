import sqlite3
import os

db_path = r'c:\Users\hp\Downloads\StudyHub_AI_Project final\StudyHub_AI\instance\studyhub.db'
if not os.path.exists(db_path):
    print(f"Database not found at {db_path}")
else:
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        print("Adding 'tags' column to 'note' table...")
        cursor.execute("ALTER TABLE note ADD COLUMN tags VARCHAR(300) DEFAULT ''")
        conn.commit()
        print("Success!")
        conn.close()
    except Exception as e:
        print(f"Error: {e}")
