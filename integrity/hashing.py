
import hashlib


def calculate_sha256(file_path):
    """
    Calculate SHA-256 fingerprint of a file.
    Reads the file in chunks to support large videos.
    """

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


if __name__ == "__main__":
    print("TRUSTVAULT SHA-256 MODULE READY")
