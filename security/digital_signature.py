
import json
import hashlib

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey
)

from cryptography.hazmat.primitives import serialization


PRIVATE_KEY_FILE = "keys/private_key.pem"
PUBLIC_KEY_FILE = "keys/public_key.pem"


def generate_keys():

    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key()

    private_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption()
    )

    public_bytes = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo
    )

    with open(PRIVATE_KEY_FILE, "wb") as file:
        file.write(private_bytes)

    with open(PUBLIC_KEY_FILE, "wb") as file:
        file.write(public_bytes)

    print("ED25519 KEYS GENERATED SUCCESSFULLY")


def load_private_key():

    with open(PRIVATE_KEY_FILE, "rb") as file:
        return serialization.load_pem_private_key(
            file.read(),
            password=None
        )


def load_public_key():

    with open(PUBLIC_KEY_FILE, "rb") as file:
        return serialization.load_pem_public_key(file.read())


def sign_record(record):

    private_key = load_private_key()

    canonical_record = json.dumps(
        record,
        sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")

    signature = private_key.sign(canonical_record)

    return signature.hex()


def verify_signature(record, signature):

    public_key = load_public_key()

    canonical_record = json.dumps(
        record,
        sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")

    try:
        public_key.verify(
            bytes.fromhex(signature),
            canonical_record
        )

        return True

    except Exception:
        return False


if __name__ == "__main__":
    generate_keys()
