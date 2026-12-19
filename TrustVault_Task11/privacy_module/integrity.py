import hashlib, os
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()
def save_original(file_storage, dest):
    """Writes the upload with mode 'xb' (never overwrites) and makes it read-only."""
    with open(dest, 'xb') as f:
        for c in iter(lambda: file_storage.stream.read(1 << 20), b''): f.write(c)
    os.chmod(dest, 0o444)
