import base64
import binascii
import hashlib
import hmac


def valid_signature(
    *,
    signing_tokens: tuple[str, ...],
    message_id: str,
    timestamp: str,
    body: bytes,
    received_signatures: str,
) -> bool:
    if not message_id or not timestamp or not received_signatures:
        return False
    # The delimiter framing below is injective only while the message id cannot
    # contain the separator.  Without this check a single signature can
    # authenticate more than one (id, timestamp, body) split of the same bytes.
    if "." in message_id:
        return False

    # Compare bytes rather than str: hmac.compare_digest raises TypeError when a
    # str argument holds non-ASCII characters, and header values arrive decoded
    # as latin-1.  Comparing str would let an unauthenticated request turn a
    # signature mismatch into an unhandled error instead of a rejection.
    signatures = [
        candidate.encode("latin-1", "replace") for candidate in received_signatures.split()
    ]
    message = f"{message_id}.{timestamp}.".encode() + body
    for token in signing_tokens:
        if not token.startswith("whsec_"):
            continue
        try:
            key = base64.b64decode(token.removeprefix("whsec_"), validate=True)
        except (binascii.Error, ValueError):
            continue
        # A short or empty key still produces a verifiable HMAC, so enforce the
        # length here too and not only in the settings validator.
        if len(key) != 32:
            continue
        expected = b"v1," + base64.b64encode(hmac.new(key, message, hashlib.sha256).digest())
        if any(hmac.compare_digest(expected, signature) for signature in signatures):
            return True
    return False
