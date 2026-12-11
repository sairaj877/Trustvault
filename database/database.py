
import os
import sqlite3

# Keep the database in the main TRUSTVAULT project folder
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DB_NAME = os.path.join(BASE_DIR, "trustvault.db")


def get_connection():
    return sqlite3.connect(DB_NAME)


def initialize_database():

    connection = get_connection()
    cursor = connection.cursor()

    # Create evidence table with digital signature column
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS evidence (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            sha256_hash TEXT NOT NULL,
            registered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            digital_signature TEXT
        )
    """)

    # Check existing table columns
    cursor.execute("PRAGMA table_info(evidence)")

    columns = [
        column[1]
        for column in cursor.fetchall()
    ]

    # Add signature column to an existing database
    if "digital_signature" not in columns:

        cursor.execute("""
            ALTER TABLE evidence
            ADD COLUMN digital_signature TEXT
        """)

        print("DIGITAL SIGNATURE COLUMN ADDED")

    connection.commit()
    connection.close()

    print("TRUSTVAULT DATABASE INITIALIZED")


def register_evidence(filename, sha256_hash):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO evidence (filename, sha256_hash)
        VALUES (?, ?)
        """,
        (filename, sha256_hash)
    )

    evidence_id = cursor.lastrowid

    connection.commit()
    connection.close()

    print("EVIDENCE REGISTERED SUCCESSFULLY")
    print("Evidence ID:", evidence_id)

    return evidence_id


if __name__ == "__main__":
    initialize_database()
