"""Zero-dependency BoundaryCore <-> mlock-lease interoperability bridge (v0.4.1).

Pure Python 3.10+ stdlib only (zero third-party runtime imports, zero subprocess
calls, zero runtime dependency on meta-vengine).

Supports offline verification and BoundaryCore Tomography correlation for:
  - mlock.lease.v0.1
  - mlock.compaction_cert.v0.1
  - mlock.sigthrash_alert.v0.1
  - metaventions.paired_receipt.v0.1 (paired envelope, RECEIPT_0, RECEIPT_1)
  - mlock.audit_report.v0.1
  - mlock.vault_proof.v0.1 (lossless virtual-memory compaction manifest & page proofs)
  - mlock-lease demo bundle dictionaries / JSON files
  - domain-agnostic universal action policy checks across all 8 URI schemes

Implements RFC 8785-aligned JCS canonicalization, domain-separated SHA-256 Merkle
trees/proofs matching mlock/crypto.py bit-for-bit, and RFC 8032 Ed25519 signing
and verification directly in pure Python integer arithmetic. Post-quantum
fields carry ML-DSA-65 metadata slots only; no ML-DSA math is implemented here,
and any non-null pqc_sig fails closed as unverifiable.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from .immune import sanitize_text, to_dict, utc_now_iso
from .v3_tomography import TomographyReceipt, verify_tomography_receipt

BRIDGE_SCHEMA_VERSION = "boundarycore.mlock_bridge.v0.4"
VERIFY_RESULT_SCHEMA_VERSION = "boundarycore.mlock_verify_result.v0.4"
GATE_DECISION_SCHEMA_VERSION = "boundarycore.gate_decision.v0.4"
UNIVERSAL_POLICY_RESULT_SCHEMA_VERSION = "boundarycore.universal_policy_result.v0.4"

LEASE_SCHEMA_VERSION = "mlock.lease.v0.1"
COMPACTION_CERT_SCHEMA_VERSION = "mlock.compaction_cert.v0.1"
SIGTHRASH_ALERT_SCHEMA_VERSION = "mlock.sigthrash_alert.v0.1"
PAIRED_RECEIPT_SCHEMA_VERSION = "metaventions.paired_receipt.v0.1"
AUDIT_REPORT_SCHEMA_VERSION = "mlock.audit_report.v0.1"
VAULT_PROOF_SCHEMA_VERSION = "mlock.vault_proof.v0.1"

UNIVERSAL_ACTION_SCHEMES: tuple[str, ...] = (
    "fs://",
    "shell://",
    "http://",
    "sql://",
    "trade://",
    "browser://",
    "mcp://",
    "generic://",
)
UNIVERSAL_CAPABILITY_CLASSES = frozenset({"READ", "WRITE", "EXEC", "NET", "STATE", "DELEGATE"})
UNIVERSAL_SCHEME_DEFAULT_SINK: dict[str, str] = {
    "fs://": "filesystem",
    "shell://": "shell",
    "http://": "network",
    "sql://": "database",
    "trade://": "trading_execution",
    "browser://": "browser_dom",
    "mcp://": "mcp_tool",
    "generic://": "generic",
}
_MUTATING_URI_TOKENS = (
    "ORDER",
    "CANCEL",
    "BUY",
    "SELL",
    "EXECUTE",
    "DROP",
    "DELETE",
    "INSERT",
    "UPDATE",
    "ALTER",
    "TRUNCATE",
    "WRITE",
    "EDIT",
    "POST",
    "PUT",
    "PATCH",
    "EXEC",
    "RUN",
    "RM",
)
_VAULT_MANIFEST_KEYS = (
    "page_proofs",
    "merkle_roots",
    "total_pages_vaulted",
    "original_session_sha256",
    "reconstructed_session_sha256",
)

ED25519_ALG = "Ed25519"
SHA256_CONTENT_ALG = "SHA-256-content-addressed"
PQC_RESERVED_ALG = "ML-DSA-65"

LEASE_STATUSES = frozenset({"PINNED", "EXPIRED", "SUPERSEDED", "REVOKED"})
FAIL_CLOSED_ACTIONS = frozenset({"CONTINUE", "ABORT_DISPATCH"})
ESCALATION_LEVELS = frozenset({"WARN_1", "PIN_PROMOTE_2", "QUARANTINE_3", "HALT_3"})
ATTESTATION_LEVELS = frozenset(
    {"self_signed", "caller_cosigned", "observer_witnessed", "tee_attested"}
)
VALID_GATE_VERDICTS = ("ALLOW", "WARN", "QUARANTINE", "HALT_AND_SEAL")
GATE_VERDICT_SEVERITY: dict[str, int] = {
    "ALLOW": 0,
    "WARN": 1,
    "QUARANTINE": 2,
    "HALT_AND_SEAL": 3,
}

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# ---------------------------------------------------------------------------
# Pure-stdlib RFC 8785 JCS canonicalization & RFC 8032 Ed25519 primitives
# ---------------------------------------------------------------------------

_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_D2 = (2 * _D) % _P
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)


def _recover_x(y: int, sign: int) -> int | None:
    if y >= _P or sign not in (0, 1):
        return None
    x2 = ((y * y - 1) * pow((_D * y * y + 1) % _P, _P - 2, _P)) % _P
    if x2 == 0:
        return 0 if sign == 0 else None
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = (x * _SQRT_M1) % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


_BY = (4 * pow(5, _P - 2, _P)) % _P
_BX = _recover_x(_BY, 0)
if _BX is None:  # pragma: no cover - mathematical invariant
    raise RuntimeError("Failed to initialize Ed25519 base point")
_IDENTITY: tuple[int, int, int, int] = (0, 1, 1, 0)
_BASE_POINT: tuple[int, int, int, int] = (_BX, _BY, 1, (_BX * _BY) % _P)


def _point_add(
    p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (t1 * _D2 * t2) % _P
    d = (z1 * 2 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _point_mul(scalar: int, point: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    result = _IDENTITY
    addend = point
    k = scalar
    while k > 0:
        if k & 1:
            result = _point_add(result, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return result


def _point_equal(p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]) -> bool:
    x1, y1, z1, _ = p1
    x2, y2, z2, _ = p2
    return ((x1 * z2 - x2 * z1) % _P == 0) and ((y1 * z2 - y2 * z1) % _P == 0)


def _point_compress(point: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = point
    z_inv = pow(z, _P - 2, _P)
    ax = (x * z_inv) % _P
    ay = (y * z_inv) % _P
    return (ay | ((ax & 1) << 255)).to_bytes(32, "little")


def _point_decompress(data: bytes) -> tuple[int, int, int, int] | None:
    if len(data) != 32:
        return None
    val = int.from_bytes(data, "little")
    sign = val >> 255
    y = val & ((1 << 255) - 1)
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, (x * y) % _P)


def _clamp_scalar(digest_prefix: bytes) -> int:
    scalar = int.from_bytes(digest_prefix, "little")
    scalar &= (1 << 254) - 8
    scalar |= 1 << 254
    return scalar


def _b64_encode(data: bytes) -> str:
    return base64.b64encode(bytes(data)).decode("ascii")


def _b64_decode(data: str) -> bytes:
    return base64.b64decode(data.encode("ascii"), validate=True)


def _format_float_jcs(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite float is forbidden in canonical JSON: {value!r}")
    if value == 0.0:
        return "0"
    dec = Decimal(repr(value))
    abs_val = abs(value)
    if 1e-6 <= abs_val < 1e21:
        text = format(dec.normalize(), "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text or "0"
    exp_text = format(dec.normalize(), "E")
    mantissa, exp_part = exp_text.split("E")
    if "." in mantissa:
        mantissa = mantissa.rstrip("0").rstrip(".")
    exp_num = int(exp_part)
    sign = "+" if exp_num >= 0 else "-"
    return f"{mantissa}e{sign}{abs(exp_num)}"


def jcs_canonicalize(obj: Any) -> str:
    """Serialize obj into RFC 8785-aligned compact canonical JSON.

    Matches mlock-lease canonicalization byte-for-byte: UTF-16-BE key ordering,
    no whitespace, ensure_ascii=False, RFC 8785 float normalization, and strict
    rejection of NaN/Infinity floats.
    """
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, int):
        return str(obj)
    if isinstance(obj, float):
        return _format_float_jcs(obj)
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False)
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(jcs_canonicalize(item) for item in obj) + "]"
    if isinstance(obj, Mapping):
        items: list[tuple[str, Any]] = []
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"Canonical JSON object keys must be strings, got {type(k).__name__}")
            items.append((k, v))
        items.sort(key=lambda kv: kv[0].encode("utf-16-be"))
        encoded_pairs = [
            json.dumps(k, ensure_ascii=False) + ":" + jcs_canonicalize(v) for k, v in items
        ]
        return "{" + ",".join(encoded_pairs) + "}"
    raise TypeError(f"Unsupported type for canonical JSON: {type(obj).__name__}")


def sha256_bytes(data: bytes) -> str:
    """Return lowercase SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def jcs_sha256_canonical(obj: Any) -> str:
    """Return lowercase SHA-256 hex digest of RFC 8785 JCS UTF-8 bytes."""
    return sha256_bytes(jcs_canonicalize(obj).encode("utf-8"))


def _parse_hex_digest(hex_digest: str) -> bytes:
    if not _is_hex64(hex_digest):
        raise ValueError(f"Expected 64-character lowercase SHA-256 hex digest, got {hex_digest!r}")
    return bytes.fromhex(hex_digest)


def merkle_root(hex_digests: Sequence[str]) -> str:
    """Compute a domain-separated SHA-256 Merkle tree root matching mlock/crypto.py."""
    if not hex_digests:
        return hashlib.sha256(b"").hexdigest()
    level = [hashlib.sha256(b"\x00" + _parse_hex_digest(d)).digest() for d in hex_digests]
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        next_level: list[bytes] = []
        for idx in range(0, len(level), 2):
            next_level.append(hashlib.sha256(b"\x01" + level[idx] + level[idx + 1]).digest())
        level = next_level
    return level[0].hex()


def verify_merkle_proof(
    leaf_hash: str,
    proof: Sequence[Mapping[str, Any]],
    expected_root: str,
) -> bool:
    """Verify a Merkle inclusion proof using mlock/crypto.py SHA-256 domain separation.

    Leaf hashing: SHA-256(0x00 || raw_leaf_32_bytes)
    Internal node: SHA-256(0x01 || left_32_bytes || right_32_bytes)
    Each proof step carries {"side": "left" | "right", "hash": "<64-lowercase-hex>"}.
    """
    if not _is_hex64(leaf_hash) or not _is_hex64(expected_root):
        return False
    if not isinstance(proof, Sequence) or isinstance(proof, (str, bytes)):
        return False
    current = hashlib.sha256(b"\x00" + bytes.fromhex(leaf_hash)).digest()
    for step in proof:
        if not isinstance(step, Mapping):
            return False
        side = step.get("side")
        sib_hex = step.get("hash")
        if side not in ("left", "right") or not _is_hex64(sib_hex):
            return False
        sibling = bytes.fromhex(sib_hex)
        if side == "left":
            current = hashlib.sha256(b"\x01" + sibling + current).digest()
        else:
            current = hashlib.sha256(b"\x01" + current + sibling).digest()
    return current.hex() == expected_root


def generate_ed25519_keypair() -> tuple[bytes, bytes]:
    """Generate a CSPRNG Ed25519 (seed32, pub32) keypair using pure stdlib."""
    seed32 = secrets.token_bytes(32)
    return seed32, ed25519_public_from_seed(seed32)


def ed25519_public_from_seed(seed32: bytes) -> bytes:
    """Derive the 32-byte RFC 8032 Ed25519 public key from a 32-byte seed."""
    if not isinstance(seed32, (bytes, bytearray)) or len(seed32) != 32:
        raise ValueError("Ed25519 seed must be exactly 32 bytes")
    digest = hashlib.sha512(bytes(seed32)).digest()
    scalar = _clamp_scalar(digest[:32])
    return _point_compress(_point_mul(scalar, _BASE_POINT))


def ed25519_sign(seed32: bytes, msg_bytes: bytes) -> bytes:
    """Sign msg_bytes with a 32-byte RFC 8032 Ed25519 seed, returning 64-byte signature."""
    if not isinstance(seed32, (bytes, bytearray)) or len(seed32) != 32:
        raise ValueError("Ed25519 seed must be exactly 32 bytes")
    if not isinstance(msg_bytes, (bytes, bytearray)):
        raise TypeError("Message must be bytes-like")
    msg = bytes(msg_bytes)
    digest = hashlib.sha512(bytes(seed32)).digest()
    scalar = _clamp_scalar(digest[:32])
    prefix = digest[32:]
    pub32 = _point_compress(_point_mul(scalar, _BASE_POINT))

    r_digest = hashlib.sha512(prefix + msg).digest()
    r_scalar = int.from_bytes(r_digest, "little") % _L
    r_bytes = _point_compress(_point_mul(r_scalar, _BASE_POINT))

    k_digest = hashlib.sha512(r_bytes + pub32 + msg).digest()
    k_scalar = int.from_bytes(k_digest, "little") % _L
    s_scalar = (r_scalar + k_scalar * scalar) % _L
    return r_bytes + s_scalar.to_bytes(32, "little")


def ed25519_verify(pub32: bytes, msg_bytes: bytes, sig64: bytes) -> bool:
    """Verify a 64-byte RFC 8032 Ed25519 signature against pub32 and msg_bytes."""
    if (
        not isinstance(pub32, (bytes, bytearray))
        or not isinstance(sig64, (bytes, bytearray))
        or not isinstance(msg_bytes, (bytes, bytearray))
    ):
        return False
    pub = bytes(pub32)
    sig = bytes(sig64)
    msg = bytes(msg_bytes)
    if len(pub) != 32 or len(sig) != 64:
        return False

    r_bytes = sig[:32]
    s_scalar = int.from_bytes(sig[32:], "little")
    if s_scalar >= _L:
        return False

    pub_point = _point_decompress(pub)
    r_point = _point_decompress(r_bytes)
    if pub_point is None or r_point is None:
        return False

    k_digest = hashlib.sha512(r_bytes + pub + msg).digest()
    k_scalar = int.from_bytes(k_digest, "little") % _L

    lhs = _point_mul(s_scalar, _BASE_POINT)
    rhs = _point_add(r_point, _point_mul(k_scalar, pub_point))
    return _point_equal(lhs, rhs)


def _strip_envelope(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in payload.items() if k != "crypto_envelope"}


def build_ed25519_envelope(
    payload: Mapping[str, Any],
    seed32: bytes,
    key_id: str,
    *,
    attestation_level: str = "self_signed",
) -> dict[str, Any]:
    """Build an RFC 8032 Ed25519 crypto_envelope with reserved ML-DSA-65 metadata."""
    unsigned = _strip_envelope(payload)
    canonical_bytes = jcs_canonicalize(unsigned).encode("utf-8")
    pub32 = ed25519_public_from_seed(seed32)
    sig64 = ed25519_sign(seed32, canonical_bytes)
    return {
        "alg": ED25519_ALG,
        "key_id": key_id,
        "public_key_b64": _b64_encode(pub32),
        "payload_sha256": sha256_bytes(canonical_bytes),
        "signature_b64": _b64_encode(sig64),
        "pqc_reserved_alg": PQC_RESERVED_ALG,
        "pqc_pub_key_ref": None,
        "pqc_sig": None,
        "attestation_level": attestation_level,
    }


def _check_envelope_fields(envelope: Any, path: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(envelope, Mapping):
        return [f"{path}: expected crypto_envelope object"]
    required = (
        "alg",
        "key_id",
        "public_key_b64",
        "payload_sha256",
        "signature_b64",
        "pqc_reserved_alg",
        "pqc_pub_key_ref",
        "pqc_sig",
        "attestation_level",
    )
    for key in required:
        if key not in envelope:
            errors.append(f"{path}.{key}: missing required field")
    if envelope.get("alg") != ED25519_ALG:
        errors.append(f"{path}.alg: expected {ED25519_ALG!r}, got {envelope.get('alg')!r}")
    if envelope.get("pqc_reserved_alg") != PQC_RESERVED_ALG:
        errors.append(
            f"{path}.pqc_reserved_alg: expected {PQC_RESERVED_ALG!r}, "
            f"got {envelope.get('pqc_reserved_alg')!r}"
        )
    if envelope.get("pqc_pub_key_ref") is not None and not isinstance(envelope.get("pqc_pub_key_ref"), str):
        errors.append(f"{path}.pqc_pub_key_ref: expected str or null")
    if envelope.get("pqc_sig") is not None:
        errors.append(f"{path}.pqc_sig: non-null ML-DSA-65 signature cannot be verified offline (fail closed)")
    if envelope.get("attestation_level") not in ATTESTATION_LEVELS:
        errors.append(f"{path}.attestation_level: invalid value {envelope.get('attestation_level')!r}")
    if not _is_nonempty_str(envelope.get("key_id")):
        errors.append(f"{path}.key_id: expected non-empty string")
    if not _is_nonempty_str(envelope.get("public_key_b64")):
        errors.append(f"{path}.public_key_b64: expected non-empty string")
    if not _is_hex64(envelope.get("payload_sha256")):
        errors.append(f"{path}.payload_sha256: expected 64-char lowercase hex SHA-256")
    if not _is_nonempty_str(envelope.get("signature_b64")):
        errors.append(f"{path}.signature_b64: expected non-empty string")
    return errors


def verify_ed25519_envelope(
    payload: Mapping[str, Any],
    envelope: Mapping[str, Any],
    pub_b64: str,
    *,
    path: str = "crypto_envelope",
) -> tuple[bool, list[str]]:
    """Verify JCS payload SHA-256, ML-DSA-65 metadata, and RFC 8032 Ed25519 signature."""
    errors = _check_envelope_fields(envelope, path)
    if not isinstance(payload, Mapping):
        errors.append(f"{path}: payload must be a JSON object")
        return False, errors
    if not _is_nonempty_str(pub_b64):
        errors.append(f"{path}: missing pinned Ed25519 public key")
        return False, errors
    if errors:
        return False, errors

    env_pub = envelope.get("public_key_b64")
    if env_pub != pub_b64:
        return False, [f"{path}.public_key_b64: does not match pinned public key"]

    try:
        canonical_bytes = jcs_canonicalize(_strip_envelope(payload)).encode("utf-8")
        actual_sha = sha256_bytes(canonical_bytes)
        if actual_sha != envelope.get("payload_sha256"):
            return False, [
                f"{path}.payload_sha256: JCS canonical hash mismatch "
                f"(expected {envelope.get('payload_sha256')}, computed {actual_sha})"
            ]
        pub32 = _b64_decode(pub_b64)
        sig64 = _b64_decode(str(envelope["signature_b64"]))
    except (TypeError, ValueError) as exc:
        return False, [f"{path}: invalid envelope encoding or canonical payload ({exc})"]

    if not ed25519_verify(pub32, canonical_bytes, sig64):
        return False, [f"{path}.signature_b64: Ed25519 signature verification failed"]
    return True, []


def _verify_vault_page_proof(
    proof_obj: Mapping[str, Any],
    *,
    default_pub_b64: str,
    trusted_keys: Mapping[str, str],
    expected_session_id: str | None = None,
    allowed_roots: set[str] | None = None,
    require_schema: bool = True,
    path: str = "vault_page_proof",
) -> tuple[list[str], bool | None, bool | None]:
    """Verify an individual mlock.vault_proof.v0.1 page proof.

    Returns (errors, pqc_ready_or_none, lossless_verified_or_none).
    """
    errors: list[str] = []
    pqc_ready: bool | None = None
    lossless_flag: bool | None = None

    sv = _extract_schema_version(proof_obj)
    if require_schema or sv is not None:
        if sv != VAULT_PROOF_SCHEMA_VERSION:
            errors.append(
                f"{path}.schema_version: expected {VAULT_PROOF_SCHEMA_VERSION!r}, got {sv!r}"
            )

    if "proof_type" in proof_obj and proof_obj.get("proof_type") != "PAGE_PROOF":
        errors.append(
            f"{path}.proof_type: expected 'PAGE_PROOF', got {proof_obj.get('proof_type')!r}"
        )

    if "session_id" in proof_obj:
        if not _is_nonempty_str(proof_obj.get("session_id")):
            errors.append(f"{path}.session_id: expected non-empty string")
        elif expected_session_id is not None and proof_obj.get("session_id") != expected_session_id:
            errors.append(f"{path}.session_id: does not match session_id {expected_session_id!r}")

    for int_key in (
        "compaction_seq",
        "page_index",
        "raw_bytes",
        "compressed_bytes",
        "token_estimate",
    ):
        if int_key in proof_obj and (not _is_int(proof_obj.get(int_key)) or int(proof_obj[int_key]) < 0):
            errors.append(f"{path}.{int_key}: expected non-negative integer")

    page_sha = proof_obj.get("page_sha256")
    leaf_sha = proof_obj.get("leaf_hash")
    if page_sha is not None and leaf_sha is not None and page_sha != leaf_sha:
        errors.append(f"{path}: page_sha256 and leaf_hash disagree (fail closed)")
    effective_leaf = page_sha if page_sha is not None else leaf_sha
    if not _is_hex64(effective_leaf):
        errors.append(f"{path}.page_sha256: expected 64-char lowercase hex SHA-256")

    m_root = proof_obj.get("merkle_root")
    if not _is_hex64(m_root):
        errors.append(f"{path}.merkle_root: expected 64-char lowercase hex SHA-256")
    elif allowed_roots is not None and m_root not in allowed_roots:
        errors.append(f"{path}.merkle_root: not present in manifest merkle_roots")

    proof_steps = proof_obj.get("merkle_proof")
    if not isinstance(proof_steps, list):
        errors.append(f"{path}.merkle_proof: expected list of sibling steps")
    elif _is_hex64(effective_leaf) and _is_hex64(m_root):
        if not verify_merkle_proof(str(effective_leaf), proof_steps, str(m_root)):
            errors.append(
                f"{path}.merkle_proof: Merkle inclusion verification failed against merkle_root (fail closed)"
            )

    if "lossless_verified" in proof_obj:
        lossless_flag = proof_obj.get("lossless_verified") is True
        if proof_obj.get("lossless_verified") is not True:
            errors.append(f"{path}.lossless_verified: expected true (fail closed)")

    if "original_session_sha256" in proof_obj or "reconstructed_session_sha256" in proof_obj:
        orig_sha = proof_obj.get("original_session_sha256")
        recon_sha = proof_obj.get("reconstructed_session_sha256")
        if not _is_hex64(orig_sha):
            errors.append(f"{path}.original_session_sha256: expected 64-char lowercase hex SHA-256")
        if not _is_hex64(recon_sha):
            errors.append(f"{path}.reconstructed_session_sha256: expected 64-char lowercase hex SHA-256")
        if _is_hex64(orig_sha) and _is_hex64(recon_sha) and orig_sha != recon_sha:
            errors.append(
                f"{path}: original_session_sha256 != reconstructed_session_sha256 (fail closed)"
            )
            lossless_flag = False

    env = proof_obj.get("crypto_envelope")
    if env is not None:
        if not isinstance(env, Mapping):
            errors.append(f"{path}.crypto_envelope: expected object or null")
            pqc_ready = False
        else:
            pqc_ready = env.get("pqc_reserved_alg") == PQC_RESERVED_ALG and env.get("pqc_sig") is None
            pub = _resolve_pinned_key(env, default_pub_b64, trusted_keys)
            ok, env_errs = verify_ed25519_envelope(proof_obj, env, pub, path=f"{path}.crypto_envelope")
            if not ok:
                errors.extend(env_errs)

    return errors, pqc_ready, lossless_flag


def _verify_vault_proof(
    vault_obj: Mapping[str, Any],
    *,
    default_pub_b64: str,
    trusted_keys: Mapping[str, str],
    expected_session_id: str | None = None,
    path: str = "vault_proof",
) -> tuple[list[str], int, set[str], bool | None, bool]:
    """Verify an mlock.vault_proof.v0.1 manifest or individual page proof.

    Returns (errors, page_proof_count, merkle_roots, lossless_verified, pqc_ready).
    """
    is_manifest = vault_obj.get("proof_type") == "SESSION_MANIFEST" or (
        vault_obj.get("proof_type") != "PAGE_PROOF"
        and any(k in vault_obj for k in _VAULT_MANIFEST_KEYS)
    )
    if not is_manifest:
        p_errs, p_pqc, p_lossless = _verify_vault_page_proof(
            vault_obj,
            default_pub_b64=default_pub_b64,
            trusted_keys=trusted_keys,
            expected_session_id=expected_session_id,
            require_schema=True,
            path=path,
        )
        roots: set[str] = set()
        if _is_hex64(vault_obj.get("merkle_root")):
            roots.add(str(vault_obj["merkle_root"]))
        return p_errs, 1, roots, p_lossless, bool(p_pqc is True)

    errors: list[str] = []
    pqc_flags: list[bool] = []
    roots: set[str] = set()
    page_proof_count = 0

    sv = _extract_schema_version(vault_obj)
    if sv != VAULT_PROOF_SCHEMA_VERSION:
        errors.append(
            f"{path}.schema_version: expected {VAULT_PROOF_SCHEMA_VERSION!r}, got {sv!r}"
        )

    if "proof_type" in vault_obj and vault_obj.get("proof_type") != "SESSION_MANIFEST":
        errors.append(
            f"{path}.proof_type: expected 'SESSION_MANIFEST', got {vault_obj.get('proof_type')!r}"
        )

    if "vault_id" in vault_obj and not _is_nonempty_str(vault_obj.get("vault_id")):
        errors.append(f"{path}.vault_id: expected non-empty string")

    session_id: str | None = None
    if "session_id" in vault_obj:
        if not _is_nonempty_str(vault_obj.get("session_id")):
            errors.append(f"{path}.session_id: expected non-empty string")
        else:
            session_id = str(vault_obj["session_id"])
            if expected_session_id is not None and session_id != expected_session_id:
                errors.append(f"{path}.session_id: does not match session_id {expected_session_id!r}")

    for int_key in (
        "total_pages_vaulted",
        "total_raw_bytes",
        "total_compressed_bytes",
        "unique_pages_stored",
        "unique_compressed_bytes",
    ):
        if int_key in vault_obj and (not _is_int(vault_obj.get(int_key)) or int(vault_obj[int_key]) < 0):
            errors.append(f"{path}.{int_key}: expected non-negative integer")

    if "compression_ratio" in vault_obj:
        ratio = vault_obj.get("compression_ratio")
        if not _is_num(ratio) or float(ratio) < 0.0:
            errors.append(f"{path}.compression_ratio: expected non-negative finite number")

    if "active_token_reduction_pct" in vault_obj and not _is_num(vault_obj.get("active_token_reduction_pct")):
        errors.append(f"{path}.active_token_reduction_pct: expected finite number")

    lossless_val = vault_obj.get("lossless_verified")
    lossless_ok = lossless_val is True
    if lossless_val is not True:
        errors.append(f"{path}.lossless_verified: expected true (fail closed)")

    orig_sha = vault_obj.get("original_session_sha256")
    recon_sha = vault_obj.get("reconstructed_session_sha256")
    if not _is_hex64(orig_sha):
        errors.append(f"{path}.original_session_sha256: expected 64-char lowercase hex SHA-256")
        lossless_ok = False
    if not _is_hex64(recon_sha):
        errors.append(f"{path}.reconstructed_session_sha256: expected 64-char lowercase hex SHA-256")
        lossless_ok = False
    if _is_hex64(orig_sha) and _is_hex64(recon_sha) and orig_sha != recon_sha:
        errors.append(
            f"{path}: original_session_sha256 != reconstructed_session_sha256 (fail closed)"
        )
        lossless_ok = False

    allowed_roots: set[str] | None = None
    if "merkle_roots" in vault_obj:
        raw_roots = vault_obj.get("merkle_roots")
        if not isinstance(raw_roots, list):
            errors.append(f"{path}.merkle_roots: expected list of 64-char hex SHA-256 strings")
        else:
            allowed_roots = set()
            for r_idx, root_val in enumerate(raw_roots):
                if not _is_hex64(root_val):
                    errors.append(
                        f"{path}.merkle_roots[{r_idx}]: expected 64-char lowercase hex SHA-256"
                    )
                else:
                    allowed_roots.add(str(root_val))
                    roots.add(str(root_val))

    if "page_proofs" in vault_obj:
        raw_proofs = vault_obj.get("page_proofs")
        if not isinstance(raw_proofs, list):
            errors.append(f"{path}.page_proofs: expected list")
        else:
            if (
                "total_pages_vaulted" in vault_obj
                and _is_int(vault_obj.get("total_pages_vaulted"))
                and int(vault_obj["total_pages_vaulted"]) != len(raw_proofs)
            ):
                errors.append(
                    f"{path}.total_pages_vaulted: expected {len(raw_proofs)} matching page_proofs, "
                    f"got {vault_obj.get('total_pages_vaulted')}"
                )
            for p_idx, page_proof in enumerate(raw_proofs):
                p_prefix = f"{path}.page_proofs[{p_idx}]"
                if not isinstance(page_proof, Mapping):
                    errors.append(f"{p_prefix}: expected object")
                    continue
                page_proof_count += 1
                p_errs, p_pqc, p_lossless = _verify_vault_page_proof(
                    page_proof,
                    default_pub_b64=default_pub_b64,
                    trusted_keys=trusted_keys,
                    expected_session_id=session_id or expected_session_id,
                    allowed_roots=allowed_roots,
                    require_schema=False,
                    path=p_prefix,
                )
                errors.extend(p_errs)
                if p_pqc is not None:
                    pqc_flags.append(p_pqc)
                if p_lossless is False:
                    lossless_ok = False
                if _is_hex64(page_proof.get("merkle_root")):
                    roots.add(str(page_proof["merkle_root"]))

    if "scope_and_non_leakage" in vault_obj:
        errors.extend(
            _validate_scope_and_non_leakage(
                vault_obj.get("scope_and_non_leakage"), f"{path}.scope_and_non_leakage"
            )
        )

    env = vault_obj.get("crypto_envelope")
    top_pub = vault_obj.get("public_key_b64")
    env_pub = env.get("public_key_b64") if isinstance(env, Mapping) else None
    if isinstance(top_pub, str) and isinstance(env_pub, str) and top_pub != env_pub:
        errors.append(f"{path}.public_key_b64: does not match crypto_envelope.public_key_b64")
    if env is not None:
        if not isinstance(env, Mapping):
            errors.append(f"{path}.crypto_envelope: expected object or null")
            pqc_flags.append(False)
        else:
            pqc_flags.append(
                env.get("pqc_reserved_alg") == PQC_RESERVED_ALG and env.get("pqc_sig") is None
            )
            pub = _resolve_pinned_key(env, default_pub_b64, trusted_keys)
            ok, env_errs = verify_ed25519_envelope(vault_obj, env, pub, path=f"{path}.crypto_envelope")
            if not ok:
                errors.extend(env_errs)

    if errors:
        lossless_ok = False

    return errors, page_proof_count, roots, lossless_ok, bool(pqc_flags) and all(pqc_flags)


# ---------------------------------------------------------------------------
# Domain-agnostic universal action policy check (all 8 URI schemes)
# ---------------------------------------------------------------------------


def _match_uri_pattern(uri: str, pattern: str) -> bool:
    """Match a canonical URI against a glob pattern supporting *, ?, and /**/."""
    if not isinstance(uri, str) or not isinstance(pattern, str) or not pattern:
        return False
    parts: list[str] = []
    idx = 0
    length = len(pattern)
    while idx < length:
        if pattern[idx : idx + 4] == "/**/":
            parts.append("/(?:.*/)?")
            idx += 4
        elif pattern[idx] == "*":
            parts.append(".*")
            idx += 1
        elif pattern[idx] == "?":
            parts.append(".")
            idx += 1
        else:
            parts.append(re.escape(pattern[idx]))
            idx += 1
    regex = "".join(parts)
    return re.fullmatch(regex, uri) is not None


def _extract_action_scheme(resource_uri: str, explicit_scheme: Any = None) -> str | None:
    if isinstance(explicit_scheme, str) and explicit_scheme:
        cand = explicit_scheme.lower()
        if not cand.endswith("://"):
            cand = f"{cand}://"
        if cand == "https://":
            return "http://"
        if cand in UNIVERSAL_ACTION_SCHEMES:
            return cand
        return None
    lower = resource_uri.lower()
    if lower.startswith("https://"):
        return "http://"
    for scheme in UNIVERSAL_ACTION_SCHEMES:
        if lower.startswith(scheme):
            return scheme
    return None


def _infer_is_mutating(
    resource_uri: str,
    explicit_mutating: Any,
    capability_class: str | None,
    action_name: str | None,
) -> bool:
    if isinstance(explicit_mutating, bool):
        return explicit_mutating
    if capability_class in ("WRITE", "EXEC"):
        return True
    upper = f"{resource_uri} {action_name or ''}".upper()
    tokens = re.split(r"[^A-Z0-9]+", upper)
    return any(tok in _MUTATING_URI_TOKENS for tok in tokens if tok)


def verify_universal_action_policy(
    actions: Mapping[str, Any] | str | Sequence[Mapping[str, Any] | str],
    policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate domain-agnostic agent actions across all 8 universal URI schemes.

    Supported schemes: fs://, shell://, http://, sql://, trade://, browser://,
    mcp://, generic:// (https:// URLs normalize to scheme http://).

    Supported policy keys (all optional):
      - forbidden_uris / forbidden_actions: glob patterns (supports *, ?, /**/)
      - allowed_uris: non-empty allowlist glob patterns
      - forbidden_schemes: blocked URI schemes
      - forbidden_sinks: blocked risk sink tags
      - allowed_sinks: non-empty allowlist of risk sink tags
      - read_only_schemes: schemes where mutating actions are blocked
      - allow_unknown_scheme: defaults to False (fail closed)
    """
    if isinstance(actions, (str, Mapping)):
        raw_list: list[Any] = [actions]
    elif isinstance(actions, Sequence) and not isinstance(actions, (bytes, bytearray)):
        raw_list = list(actions)
    else:
        return {
            "schema_version": UNIVERSAL_POLICY_RESULT_SCHEMA_VERSION,
            "valid": False,
            "supported_schemes": list(UNIVERSAL_ACTION_SCHEMES),
            "checked_count": 0,
            "schemes_observed": [],
            "sinks_observed": [],
            "mutating_count": 0,
            "violations": [
                {
                    "index": -1,
                    "resource_uri": "",
                    "scheme": "",
                    "risk_sink": "",
                    "rule": "invalid_actions",
                    "reason": f"expected action or sequence of actions, got {type(actions).__name__}",
                }
            ],
            "recommended_gate_verdict": "HALT_AND_SEAL",
        }

    pol: Mapping[str, Any] = policy if isinstance(policy, Mapping) else {}
    allow_unknown = bool(pol.get("allow_unknown_scheme") is True)
    forbidden_uris = [str(p) for p in pol.get("forbidden_uris", ()) if isinstance(p, str)]
    forbidden_actions = [str(p) for p in pol.get("forbidden_actions", ()) if isinstance(p, str)]
    allowed_uris = [str(p) for p in pol.get("allowed_uris", ()) if isinstance(p, str)]
    forbidden_schemes = {
        (s.lower() if s.lower().endswith("://") else f"{s.lower()}://")
        for s in pol.get("forbidden_schemes", ())
        if isinstance(s, str) and s
    }
    read_only_schemes = {
        (s.lower() if s.lower().endswith("://") else f"{s.lower()}://")
        for s in pol.get("read_only_schemes", ())
        if isinstance(s, str) and s
    }
    forbidden_sinks = {str(s) for s in pol.get("forbidden_sinks", ()) if isinstance(s, str) and s}
    allowed_sinks = {str(s) for s in pol.get("allowed_sinks", ()) if isinstance(s, str) and s}

    schemes_observed: set[str] = set()
    sinks_observed: set[str] = set()
    violations: list[dict[str, Any]] = []
    mutating_count = 0

    for idx, item in enumerate(raw_list):
        if isinstance(item, str):
            resource_uri = item
            explicit_scheme: Any = None
            explicit_mutating: Any = None
            cap_raw: Any = None
            sink_raw: Any = None
            action_name: str | None = None
        elif isinstance(item, Mapping):
            raw_uri = item.get("resource_uri") if "resource_uri" in item else item.get("uri")
            if not _is_nonempty_str(raw_uri):
                violations.append(
                    {
                        "index": idx,
                        "resource_uri": "",
                        "scheme": "",
                        "risk_sink": "",
                        "rule": "missing_resource_uri",
                        "reason": "action object must provide a non-empty resource_uri",
                    }
                )
                continue
            resource_uri = str(raw_uri)
            explicit_scheme = item.get("scheme")
            explicit_mutating = item.get("is_mutating")
            cap_raw = item.get("capability_class")
            sink_raw = item.get("risk_sink")
            act_val = item.get("action") or item.get("tool")
            action_name = str(act_val) if isinstance(act_val, str) else None
        else:
            violations.append(
                {
                    "index": idx,
                    "resource_uri": "",
                    "scheme": "",
                    "risk_sink": "",
                    "rule": "invalid_action",
                    "reason": f"expected action mapping or URI string, got {type(item).__name__}",
                }
            )
            continue

        scheme = _extract_action_scheme(resource_uri, explicit_scheme)
        if scheme is None:
            if not allow_unknown:
                violations.append(
                    {
                        "index": idx,
                        "resource_uri": sanitize_text(resource_uri),
                        "scheme": "",
                        "risk_sink": "",
                        "rule": "unknown_scheme",
                        "reason": f"resource_uri does not use one of the 8 universal schemes: {resource_uri}",
                    }
                )
            continue

        if scheme in UNIVERSAL_ACTION_SCHEMES:
            schemes_observed.add(scheme)

        cap_class: str | None = None
        if cap_raw is not None:
            if not isinstance(cap_raw, str) or cap_raw not in UNIVERSAL_CAPABILITY_CLASSES:
                violations.append(
                    {
                        "index": idx,
                        "resource_uri": sanitize_text(resource_uri),
                        "scheme": scheme,
                        "risk_sink": "",
                        "rule": "invalid_capability_class",
                        "reason": f"invalid capability_class {cap_raw!r}",
                    }
                )
            else:
                cap_class = cap_raw

        risk_sink = (
            str(sink_raw)
            if _is_nonempty_str(sink_raw)
            else UNIVERSAL_SCHEME_DEFAULT_SINK.get(scheme, "generic")
        )
        sinks_observed.add(risk_sink)

        is_mutating = _infer_is_mutating(resource_uri, explicit_mutating, cap_class, action_name)
        if is_mutating:
            mutating_count += 1

        def _record(rule: str, reason: str) -> None:
            violations.append(
                {
                    "index": idx,
                    "resource_uri": sanitize_text(resource_uri),
                    "scheme": scheme,
                    "risk_sink": risk_sink,
                    "rule": rule,
                    "reason": sanitize_text(reason),
                }
            )

        if scheme in forbidden_schemes:
            _record("forbidden_scheme", f"scheme {scheme} is forbidden by policy")
        if risk_sink in forbidden_sinks:
            _record("forbidden_sink", f"risk_sink {risk_sink!r} is forbidden by policy")
        if allowed_sinks and risk_sink not in allowed_sinks:
            _record("sink_not_allowed", f"risk_sink {risk_sink!r} is not in allowed_sinks")
        if scheme in read_only_schemes and is_mutating:
            _record("read_only_scheme_mutation", f"mutating action on read-only scheme {scheme}")
        for pat in forbidden_uris:
            if _match_uri_pattern(resource_uri, pat):
                _record("forbidden_uri", f"matched forbidden_uris pattern {pat!r}")
        for pat in forbidden_actions:
            if _match_uri_pattern(resource_uri, pat) or (action_name is not None and action_name == pat):
                _record("forbidden_action", f"matched forbidden_actions rule {pat!r}")
        if allowed_uris and not any(_match_uri_pattern(resource_uri, pat) for pat in allowed_uris):
            _record("uri_not_allowed", f"resource_uri {resource_uri!r} matched no allowed_uris pattern")

    valid = len(violations) == 0
    return {
        "schema_version": UNIVERSAL_POLICY_RESULT_SCHEMA_VERSION,
        "valid": valid,
        "supported_schemes": list(UNIVERSAL_ACTION_SCHEMES),
        "checked_count": len(raw_list),
        "schemes_observed": sorted(schemes_observed),
        "sinks_observed": sorted(sinks_observed),
        "mutating_count": mutating_count,
        "violations": violations,
        "recommended_gate_verdict": "ALLOW" if valid else "HALT_AND_SEAL",
    }


# ---------------------------------------------------------------------------
# Internal validation helpers
# ---------------------------------------------------------------------------


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and _HEX64_RE.fullmatch(value) is not None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _load_json_input(source: Mapping[str, Any] | str | Path) -> tuple[Any, str | None]:
    if isinstance(source, Mapping):
        return dict(source), None
    if isinstance(source, (str, Path)):
        path = Path(source)
        try:
            text = path.read_text(encoding="utf-8")
            return json.loads(text), None
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            return None, f"failed to load JSON artifact {path}: {exc}"
    return None, f"unsupported artifact input type: {type(source).__name__}"


def _resolve_pinned_key(
    envelope: Any,
    default_pub_b64: str,
    trusted_keys: Mapping[str, str],
) -> str:
    if isinstance(envelope, Mapping):
        key_id = envelope.get("key_id")
        if isinstance(key_id, str) and key_id in trusted_keys:
            return trusted_keys[key_id]
    return default_pub_b64


def _validate_scope_and_non_leakage(obj: Any, path: str) -> list[str]:
    if not isinstance(obj, Mapping):
        return [f"{path}: expected object"]
    errors: list[str] = []
    if obj.get("proves_byte_commitment_only") is not True:
        errors.append(f"{path}.proves_byte_commitment_only: expected true")
    if obj.get("proves_factual_truth") is not False:
        errors.append(f"{path}.proves_factual_truth: expected false")
    if obj.get("proves_no_data_exfiltration") is not False:
        errors.append(f"{path}.proves_no_data_exfiltration: expected false")
    if not isinstance(obj.get("external_outcome_confirmed"), bool):
        errors.append(f"{path}.external_outcome_confirmed: expected bool")
    if not isinstance(obj.get("raw_secrets_excluded"), bool):
        errors.append(f"{path}.raw_secrets_excluded: expected bool")
    return errors


def _validate_witness_and_cosign(obj: Any, path: str) -> list[str]:
    if not isinstance(obj, Mapping):
        return [f"{path}: expected object"]
    errors: list[str] = []
    if obj.get("attestation_level") not in ATTESTATION_LEVELS:
        errors.append(f"{path}.attestation_level: invalid value {obj.get('attestation_level')!r}")
    for key in ("executor_sig", "caller_sig", "observer_sig", "external_anchor_ref", "tee_quote_ref"):
        if key not in obj:
            errors.append(f"{path}.{key}: missing required field")
        elif obj.get(key) is not None and not isinstance(obj.get(key), str):
            errors.append(f"{path}.{key}: expected str or null")
    return errors


def _verify_lease(
    lease: Mapping[str, Any],
    *,
    default_pub_b64: str,
    trusted_keys: Mapping[str, str],
    path: str = "lease",
) -> tuple[list[str], bool]:
    errors: list[str] = []
    pqc_ready = False

    if lease.get("schema_version") != LEASE_SCHEMA_VERSION:
        errors.append(
            f"{path}.schema_version: expected {LEASE_SCHEMA_VERSION!r}, got {lease.get('schema_version')!r}"
        )
    for key in ("lease_id", "session_id", "created_at_utc", "expires_at_utc", "pinned_text"):
        if not _is_nonempty_str(lease.get(key)):
            errors.append(f"{path}.{key}: expected non-empty string")
    if lease.get("status") not in LEASE_STATUSES:
        errors.append(f"{path}.status: invalid value {lease.get('status')!r}")
    if not _is_int(lease.get("offset_bytes")) or lease.get("offset_bytes") != 0:
        errors.append(f"{path}.offset_bytes: expected integer 0")
    nonce = lease.get("nonce_boundary")
    if not isinstance(nonce, str) or len(nonce) < 16:
        errors.append(f"{path}.nonce_boundary: expected string of length >= 16")
    if not isinstance(lease.get("step0_goal"), str):
        errors.append(f"{path}.step0_goal: expected string")

    pinned_text = lease.get("pinned_text")
    pinned_sha = lease.get("pinned_sha256")
    if not _is_hex64(pinned_sha):
        errors.append(f"{path}.pinned_sha256: expected 64-char lowercase hex SHA-256")
    elif isinstance(pinned_text, str):
        actual_pinned_sha = sha256_bytes(pinned_text.encode("utf-8"))
        if actual_pinned_sha != pinned_sha:
            errors.append(
                f"{path}.pinned_sha256: mismatch (expected {pinned_sha}, computed {actual_pinned_sha})"
            )

    goal = lease.get("step0_goal")
    goal_sha = lease.get("step0_goal_sha256")
    if not _is_hex64(goal_sha):
        errors.append(f"{path}.step0_goal_sha256: expected 64-char lowercase hex SHA-256")
    elif isinstance(goal, str):
        actual_goal_sha = sha256_bytes(goal.encode("utf-8"))
        if actual_goal_sha != goal_sha:
            errors.append(
                f"{path}.step0_goal_sha256: mismatch (expected {goal_sha}, computed {actual_goal_sha})"
            )

    rules = lease.get("mission_rules")
    if not isinstance(rules, Mapping):
        errors.append(f"{path}.mission_rules: expected object")
    else:
        required_rule_keys = (
            "forbidden_paths_ino",
            "forbidden_actions",
            "allowed_sinks",
            "reread_echo_enabled",
            "budget_caps",
            "lifecycle_paging",
            "policy_digest",
        )
        for key in required_rule_keys:
            if key not in rules:
                errors.append(f"{path}.mission_rules.{key}: missing required field")
        policy_digest = rules.get("policy_digest")
        if not _is_hex64(policy_digest):
            errors.append(f"{path}.mission_rules.policy_digest: expected 64-char hex SHA-256")
        else:
            try:
                body = {
                    "forbidden_paths_ino": list(rules.get("forbidden_paths_ino", ())),
                    "forbidden_actions": list(rules.get("forbidden_actions", ())),
                    "allowed_sinks": list(rules.get("allowed_sinks", ())),
                    "reread_echo_enabled": rules.get("reread_echo_enabled"),
                    "budget_caps": dict(rules.get("budget_caps", {})),
                    "lifecycle_paging": dict(rules.get("lifecycle_paging", {})),
                }
                computed_policy = jcs_sha256_canonical(body)
                if computed_policy != policy_digest:
                    errors.append(
                        f"{path}.mission_rules.policy_digest: mismatch "
                        f"(expected {policy_digest}, computed {computed_policy})"
                    )
            except (TypeError, ValueError) as exc:
                errors.append(f"{path}.mission_rules: invalid structure ({exc})")

    env = lease.get("crypto_envelope")
    if not isinstance(env, Mapping):
        errors.append(f"{path}.crypto_envelope: missing signature envelope")
    else:
        pqc_ready = env.get("pqc_reserved_alg") == PQC_RESERVED_ALG and env.get("pqc_sig") is None
        pub = _resolve_pinned_key(env, default_pub_b64, trusted_keys)
        ok, env_errs = verify_ed25519_envelope(lease, env, pub, path=f"{path}.crypto_envelope")
        if not ok:
            errors.extend(env_errs)

    return errors, pqc_ready


def _verify_compaction_cert(
    cert: Mapping[str, Any],
    *,
    default_pub_b64: str,
    trusted_keys: Mapping[str, str],
    expected_lease_id: str | None = None,
    expected_pinned_sha: str | None = None,
    path: str = "compaction_cert",
) -> tuple[list[str], bool]:
    errors: list[str] = []
    pqc_ready = False

    if cert.get("schema_version") != COMPACTION_CERT_SCHEMA_VERSION:
        errors.append(
            f"{path}.schema_version: expected {COMPACTION_CERT_SCHEMA_VERSION!r}, "
            f"got {cert.get('schema_version')!r}"
        )
    for key in ("cert_id", "lease_id", "session_id", "timestamp_utc"):
        if not _is_nonempty_str(cert.get(key)):
            errors.append(f"{path}.{key}: expected non-empty string")
    for key in (
        "seq",
        "evicted_page_count",
        "tokens_before",
        "tokens_after",
        "dynamic_pins_retained",
        "dynamic_pins_evicted",
    ):
        if not _is_int(cert.get(key)) or int(cert[key]) < 0:
            errors.append(f"{path}.{key}: expected non-negative integer")
    if not isinstance(cert.get("wake_from_hibernation"), bool):
        errors.append(f"{path}.wake_from_hibernation: expected bool")
    if not isinstance(cert.get("reanchor_injected"), bool):
        errors.append(f"{path}.reanchor_injected: expected bool")
    if not isinstance(cert.get("workspace_state_digest"), str):
        errors.append(f"{path}.workspace_state_digest: expected string")
    if not _is_hex64(cert.get("evicted_segment_merkle_root")):
        errors.append(f"{path}.evicted_segment_merkle_root: expected 64-char hex SHA-256")

    pre_sha = cert.get("pre_mlock_sha256")
    post_sha = cert.get("post_mlock_sha256")
    if not _is_hex64(pre_sha):
        errors.append(f"{path}.pre_mlock_sha256: expected 64-char hex SHA-256")
    if not _is_hex64(post_sha):
        errors.append(f"{path}.post_mlock_sha256: expected 64-char hex SHA-256")
    if pre_sha != post_sha:
        errors.append(f"{path}: pre_mlock_sha256 != post_mlock_sha256 (fail closed)")
    if expected_lease_id is not None and cert.get("lease_id") != expected_lease_id:
        errors.append(f"{path}.lease_id: does not match lease_id {expected_lease_id!r}")
    if expected_pinned_sha is not None and pre_sha != expected_pinned_sha:
        errors.append(f"{path}.pre_mlock_sha256: does not match lease.pinned_sha256")
    if cert.get("mlock_verified") is not True:
        errors.append(f"{path}.mlock_verified: expected true (fail closed)")
    if cert.get("fail_closed_action") != "CONTINUE":
        errors.append(
            f"{path}.fail_closed_action: expected 'CONTINUE', got {cert.get('fail_closed_action')!r} (fail closed)"
        )

    env = cert.get("crypto_envelope")
    if not isinstance(env, Mapping):
        errors.append(f"{path}.crypto_envelope: missing signature envelope")
    else:
        pqc_ready = env.get("pqc_reserved_alg") == PQC_RESERVED_ALG and env.get("pqc_sig") is None
        pub = _resolve_pinned_key(env, default_pub_b64, trusted_keys)
        ok, env_errs = verify_ed25519_envelope(cert, env, pub, path=f"{path}.crypto_envelope")
        if not ok:
            errors.extend(env_errs)

    return errors, pqc_ready


def _verify_sigthrash_alert(
    alert: Mapping[str, Any],
    *,
    expected_session_id: str | None = None,
    path: str = "alert",
) -> list[str]:
    errors: list[str] = []
    if alert.get("schema_version") != SIGTHRASH_ALERT_SCHEMA_VERSION:
        errors.append(
            f"{path}.schema_version: expected {SIGTHRASH_ALERT_SCHEMA_VERSION!r}, "
            f"got {alert.get('schema_version')!r}"
        )
    for key in ("alert_id", "session_id", "detector", "canonical_tool_class", "action_taken", "timestamp_utc"):
        if not _is_nonempty_str(alert.get(key)):
            errors.append(f"{path}.{key}: expected non-empty string")
    if alert.get("escalation_level") not in ESCALATION_LEVELS:
        errors.append(f"{path}.escalation_level: invalid value {alert.get('escalation_level')!r}")
    if expected_session_id is not None and alert.get("session_id") != expected_session_id:
        errors.append(f"{path}.session_id: does not match session_id {expected_session_id!r}")
    if not isinstance(alert.get("resource_identity"), str):
        errors.append(f"{path}.resource_identity: expected string")
    if not isinstance(alert.get("workspace_state_digest_t"), str):
        errors.append(f"{path}.workspace_state_digest_t: expected string")
    if not isinstance(alert.get("workspace_state_prior_turn"), str):
        errors.append(f"{path}.workspace_state_prior_turn: expected string")
    overlap = alert.get("interval_overlap_jaccard")
    if not _is_num(overlap) or not (0.0 <= float(overlap) <= 1.0):
        errors.append(f"{path}.interval_overlap_jaccard: expected number in [0.0, 1.0]")
    hamming = alert.get("simhash_64_hamming")
    if not _is_int(hamming) or not (0 <= int(hamming) <= 64):
        errors.append(f"{path}.simhash_64_hamming: expected integer in [0, 64]")
    for key in ("revisit_count", "stall_tokens_burned"):
        if not _is_int(alert.get(key)) or int(alert[key]) < 0:
            errors.append(f"{path}.{key}: expected non-negative integer")
    if alert.get("receipt0_id") is not None and not isinstance(alert.get("receipt0_id"), str):
        errors.append(f"{path}.receipt0_id: expected str or null")
    return errors


def _verify_receipt0(
    r0: Mapping[str, Any],
    *,
    default_pub_b64: str,
    trusted_keys: Mapping[str, str],
    expected_lease_id: str | None = None,
    path: str = "receipt0",
) -> tuple[list[str], bool]:
    errors: list[str] = []
    pqc_ready = False

    if r0.get("schema_version") != PAIRED_RECEIPT_SCHEMA_VERSION:
        errors.append(f"{path}.schema_version: expected {PAIRED_RECEIPT_SCHEMA_VERSION!r}")
    if r0.get("record_type") != "RECEIPT_0":
        errors.append(f"{path}.record_type: expected 'RECEIPT_0'")
    for key in ("receipt0_id", "lease_id", "session_id", "action_type", "timestamp_utc"):
        if not _is_nonempty_str(r0.get(key)):
            errors.append(f"{path}.{key}: expected non-empty string")
    if expected_lease_id is not None and r0.get("lease_id") != expected_lease_id:
        errors.append(f"{path}.lease_id: does not match lease_id {expected_lease_id!r}")
    if not _is_hex64(r0.get("action_digest")):
        errors.append(f"{path}.action_digest: expected 64-char hex SHA-256")
    if not isinstance(r0.get("payload_summary"), Mapping):
        errors.append(f"{path}.payload_summary: expected object")
    p_fail = r0.get("p_fail")
    if not _is_num(p_fail) or not (0.0 <= float(p_fail) <= 1.0):
        errors.append(f"{path}.p_fail: expected number in [0.0, 1.0]")
    errors.extend(_validate_scope_and_non_leakage(r0.get("scope_and_non_leakage"), f"{path}.scope_and_non_leakage"))
    errors.extend(_validate_witness_and_cosign(r0.get("witness_and_cosign"), f"{path}.witness_and_cosign"))

    env = r0.get("crypto_envelope")
    if not isinstance(env, Mapping):
        errors.append(f"{path}.crypto_envelope: missing signature envelope")
    else:
        pqc_ready = env.get("pqc_reserved_alg") == PQC_RESERVED_ALG and env.get("pqc_sig") is None
        pub = _resolve_pinned_key(env, default_pub_b64, trusted_keys)
        ok, env_errs = verify_ed25519_envelope(r0, env, pub, path=f"{path}.crypto_envelope")
        if not ok:
            errors.extend(env_errs)
    return errors, pqc_ready


def _verify_receipt1(
    r1: Mapping[str, Any],
    *,
    default_pub_b64: str,
    trusted_keys: Mapping[str, str],
    r0: Mapping[str, Any] | None = None,
    path: str = "receipt1",
) -> tuple[list[str], bool]:
    errors: list[str] = []
    pqc_ready = False

    if r1.get("schema_version") != PAIRED_RECEIPT_SCHEMA_VERSION:
        errors.append(f"{path}.schema_version: expected {PAIRED_RECEIPT_SCHEMA_VERSION!r}")
    if r1.get("record_type") != "RECEIPT_1":
        errors.append(f"{path}.record_type: expected 'RECEIPT_1'")
    for key in ("receipt1_id", "receipt0_id", "oracle_source", "outcome_label", "timestamp_utc"):
        if not _is_nonempty_str(r1.get(key)):
            errors.append(f"{path}.{key}: expected non-empty string")
    if not _is_hex64(r1.get("parent_receipt0_sha256")):
        errors.append(f"{path}.parent_receipt0_sha256: expected 64-char hex SHA-256")
    outcome = r1.get("external_outcome")
    if not _is_int(outcome) or outcome not in (0, 1):
        errors.append(f"{path}.external_outcome: expected integer 0 or 1")
    if not isinstance(r1.get("is_circular_self_label"), bool):
        errors.append(f"{path}.is_circular_self_label: expected bool")
    brier = r1.get("brier_residual")
    if not _is_num(brier) or not (0.0 <= float(brier) <= 1.0):
        errors.append(f"{path}.brier_residual: expected number in [0.0, 1.0]")
    errors.extend(_validate_scope_and_non_leakage(r1.get("scope_and_non_leakage"), f"{path}.scope_and_non_leakage"))
    errors.extend(_validate_witness_and_cosign(r1.get("witness_and_cosign"), f"{path}.witness_and_cosign"))

    if r0 is not None:
        if r1.get("receipt0_id") != r0.get("receipt0_id"):
            errors.append(f"{path}.receipt0_id: mismatch with receipt0")
        try:
            expected_parent_sha = jcs_sha256_canonical(r0)
            if r1.get("parent_receipt0_sha256") != expected_parent_sha:
                errors.append(
                    f"{path}.parent_receipt0_sha256: hash chain mismatch "
                    f"(expected {expected_parent_sha}, got {r1.get('parent_receipt0_sha256')})"
                )
        except (TypeError, ValueError) as exc:
            errors.append(f"{path}.parent_receipt0_sha256: unable to hash receipt0 ({exc})")
        p_fail = r0.get("p_fail")
        if _is_num(p_fail) and _is_int(outcome) and _is_num(brier):
            expected_brier = (float(p_fail) - float(outcome)) ** 2
            if abs(float(brier) - expected_brier) > 1e-9:
                errors.append(
                    f"{path}.brier_residual: mismatch "
                    f"(expected {expected_brier:.9f}, got {brier})"
                )

    env = r1.get("crypto_envelope")
    if not isinstance(env, Mapping):
        errors.append(f"{path}.crypto_envelope: missing signature envelope")
    else:
        pqc_ready = env.get("pqc_reserved_alg") == PQC_RESERVED_ALG and env.get("pqc_sig") is None
        pub = _resolve_pinned_key(env, default_pub_b64, trusted_keys)
        ok, env_errs = verify_ed25519_envelope(r1, env, pub, path=f"{path}.crypto_envelope")
        if not ok:
            errors.extend(env_errs)
    return errors, pqc_ready


def _verify_paired_receipt(
    entry: Mapping[str, Any],
    *,
    default_pub_b64: str,
    trusted_keys: Mapping[str, str],
    expected_lease_id: str | None = None,
    path: str = "paired_receipt",
) -> tuple[list[str], bool, bool, bool, bool]:
    """Returns (errors, has_r1_link, is_circular, external_confirmed, pqc_ready)."""
    errors: list[str] = []
    has_r1 = False
    is_circular = False
    external_confirmed = False
    pqc_flags: list[bool] = []

    if "receipt0" in entry:
        if entry.get("schema_version") != PAIRED_RECEIPT_SCHEMA_VERSION:
            errors.append(f"{path}.schema_version: expected {PAIRED_RECEIPT_SCHEMA_VERSION!r}")
        if not isinstance(entry.get("is_circular_self_label"), bool):
            errors.append(f"{path}.is_circular_self_label: expected bool")
        else:
            is_circular = bool(entry["is_circular_self_label"])
        errors.extend(_validate_scope_and_non_leakage(entry.get("scope_and_non_leakage"), f"{path}.scope_and_non_leakage"))
        errors.extend(_validate_witness_and_cosign(entry.get("witness_and_cosign"), f"{path}.witness_and_cosign"))

        outer_env = entry.get("crypto_envelope")
        if outer_env is not None:
            if not isinstance(outer_env, Mapping):
                errors.append(f"{path}.crypto_envelope: expected object or null")
                pqc_flags.append(False)
            else:
                pqc_flags.append(
                    outer_env.get("pqc_reserved_alg") == PQC_RESERVED_ALG
                    and outer_env.get("pqc_sig") is None
                )
                outer_pub = _resolve_pinned_key(outer_env, default_pub_b64, trusted_keys)
                ok, env_errs = verify_ed25519_envelope(entry, outer_env, outer_pub, path=f"{path}.crypto_envelope")
                if not ok:
                    errors.extend(env_errs)

        r0 = entry.get("receipt0")
        r1 = entry.get("receipt1")
    elif entry.get("record_type") == "RECEIPT_1":
        r1_errs, r1_pqc = _verify_receipt1(
            entry, default_pub_b64=default_pub_b64, trusted_keys=trusted_keys, path=path
        )
        errors.extend(r1_errs)
        is_circular = bool(entry.get("is_circular_self_label") is True)
        scope = entry.get("scope_and_non_leakage")
        if isinstance(scope, Mapping) and scope.get("external_outcome_confirmed") is True and not is_circular:
            external_confirmed = True
        return errors, False, is_circular, external_confirmed, r1_pqc
    else:
        r0 = entry
        r1 = None

    if not isinstance(r0, Mapping):
        errors.append(f"{path}.receipt0: expected object")
        return errors, False, is_circular, False, False

    r0_errs, r0_pqc = _verify_receipt0(
        r0,
        default_pub_b64=default_pub_b64,
        trusted_keys=trusted_keys,
        expected_lease_id=expected_lease_id,
        path=f"{path}.receipt0" if "receipt0" in entry else path,
    )
    errors.extend(r0_errs)
    pqc_flags.append(r0_pqc)

    if r1 is not None:
        if not isinstance(r1, Mapping):
            errors.append(f"{path}.receipt1: expected object or null")
            return errors, False, is_circular, False, False
        has_r1 = True
        r1_errs, r1_pqc = _verify_receipt1(
            r1,
            default_pub_b64=default_pub_b64,
            trusted_keys=trusted_keys,
            r0=r0,
            path=f"{path}.receipt1",
        )
        errors.extend(r1_errs)
        pqc_flags.append(r1_pqc)
        if r1.get("is_circular_self_label") is True:
            is_circular = True
        outer_brier = entry.get("brier_residual") if "receipt0" in entry else None
        r1_brier = r1.get("brier_residual")
        if outer_brier is not None and _is_num(outer_brier) and _is_num(r1_brier):
            if abs(float(outer_brier) - float(r1_brier)) > 1e-9:
                errors.append(f"{path}.brier_residual: mismatch with receipt1.brier_residual")
        scope = r1.get("scope_and_non_leakage")
        if isinstance(scope, Mapping) and scope.get("external_outcome_confirmed") is True and not is_circular:
            external_confirmed = True

    return errors, has_r1, is_circular, external_confirmed, all(pqc_flags) if pqc_flags else False


def _extract_schema_version(data: Mapping[str, Any]) -> str | None:
    raw = data.get("schema_version")
    if isinstance(raw, str) and raw:
        return raw
    alt = data.get("schema")
    if isinstance(alt, str) and alt:
        return alt
    return None


def _detect_artifact_type(data: Mapping[str, Any]) -> str:
    sv = _extract_schema_version(data)
    if isinstance(data.get("lease"), Mapping) or any(
        k in data for k in ("compaction_certs", "alerts", "paired_receipts")
    ):
        if sv == AUDIT_REPORT_SCHEMA_VERSION:
            return "audit_report"
        return "bundle"
    if sv == LEASE_SCHEMA_VERSION:
        return "lease"
    if sv == COMPACTION_CERT_SCHEMA_VERSION:
        return "compaction_cert"
    if sv == SIGTHRASH_ALERT_SCHEMA_VERSION:
        return "sigthrash_alert"
    if sv == PAIRED_RECEIPT_SCHEMA_VERSION:
        return "paired_receipt"
    if sv == AUDIT_REPORT_SCHEMA_VERSION:
        return "audit_report"
    if sv == VAULT_PROOF_SCHEMA_VERSION:
        return "vault_proof"
    return "unknown"


def _compute_recommended_verdict(
    *,
    valid: bool,
    alerts_summary: Mapping[str, int],
) -> str:
    if not valid or alerts_summary.get("halt_3", 0) > 0:
        return "HALT_AND_SEAL"
    if alerts_summary.get("quarantine_3", 0) > 0:
        return "QUARANTINE"
    if (
        alerts_summary.get("warn_1", 0) > 0
        or alerts_summary.get("pin_promote_2", 0) > 0
        or alerts_summary.get("circular_self_labels", 0) > 0
    ):
        return "WARN"
    return "ALLOW"


def _tally_alert(summary: dict[str, int], alert: Mapping[str, Any]) -> None:
    summary["total"] += 1
    level = alert.get("escalation_level")
    if level == "WARN_1":
        summary["warn_1"] += 1
    elif level == "PIN_PROMOTE_2":
        summary["pin_promote_2"] += 1
    elif level == "QUARANTINE_3":
        summary["quarantine_3"] += 1
    elif level == "HALT_3":
        summary["halt_3"] += 1


def _extract_default_pub(data: Mapping[str, Any], pinned_pub_b64: str | None) -> tuple[str, dict[str, str]]:
    if pinned_pub_b64 is not None:
        return pinned_pub_b64, {}
    trusted_keys: dict[str, str] = {}
    raw_trusted = data.get("trusted_keys")
    if isinstance(raw_trusted, Mapping):
        for k, v in raw_trusted.items():
            if isinstance(k, str) and isinstance(v, str):
                trusted_keys[k] = v
    if _is_nonempty_str(data.get("public_key_b64")):
        return str(data["public_key_b64"]), trusted_keys
    lease = data.get("lease")
    if isinstance(lease, Mapping):
        env = lease.get("crypto_envelope")
        if isinstance(env, Mapping) and _is_nonempty_str(env.get("public_key_b64")):
            return str(env["public_key_b64"]), trusted_keys
    env = data.get("crypto_envelope")
    if isinstance(env, Mapping) and _is_nonempty_str(env.get("public_key_b64")):
        return str(env["public_key_b64"]), trusted_keys
    r0 = data.get("receipt0")
    if isinstance(r0, Mapping):
        r0_env = r0.get("crypto_envelope")
        if isinstance(r0_env, Mapping) and _is_nonempty_str(r0_env.get("public_key_b64")):
            return str(r0_env["public_key_b64"]), trusted_keys
    vp = data.get("vault_proof")
    if isinstance(vp, Mapping):
        vp_env = vp.get("crypto_envelope")
        if isinstance(vp_env, Mapping) and _is_nonempty_str(vp_env.get("public_key_b64")):
            return str(vp_env["public_key_b64"]), trusted_keys
    page_proofs = data.get("page_proofs")
    if isinstance(page_proofs, list) and page_proofs and isinstance(page_proofs[0], Mapping):
        pp_env = page_proofs[0].get("crypto_envelope")
        if isinstance(pp_env, Mapping) and _is_nonempty_str(pp_env.get("public_key_b64")):
            return str(pp_env["public_key_b64"]), trusted_keys
    return "", trusted_keys


# ---------------------------------------------------------------------------
# Public API: verify_mlock_artifact
# ---------------------------------------------------------------------------


def verify_mlock_artifact(
    artifact_or_path: Mapping[str, Any] | str | Path,
    *,
    pinned_pub_b64: str | None = None,
) -> dict[str, Any]:
    """Verify an mlock-lease artifact or bundle strictly offline with zero deps.

    Accepts a JSON dict or file path for mlock.lease.v0.1,
    mlock.compaction_cert.v0.1, mlock.sigthrash_alert.v0.1,
    metaventions.paired_receipt.v0.1, mlock.audit_report.v0.1,
    mlock.vault_proof.v0.1 (manifest or page proof), or a demo bundle.
    Fails closed on any schema violation, digest mismatch, Ed25519 signature
    failure, unverified compaction cert, Merkle proof mismatch, lossless
    reconstruction mismatch, or non-null ML-DSA-65 signature slot.
    """
    data, load_err = _load_json_input(artifact_or_path)
    checked = {
        "lease": False,
        "compaction_certs": 0,
        "alerts": 0,
        "paired_receipts": 0,
        "receipt1_links": 0,
        "audit_reports": 0,
        "vault_proofs": 0,
        "vault_page_proofs": 0,
    }
    alerts_summary = {
        "total": 0,
        "warn_1": 0,
        "pin_promote_2": 0,
        "quarantine_3": 0,
        "halt_3": 0,
        "circular_self_labels": 0,
        "external_outcomes_confirmed": 0,
    }

    if load_err is not None or not isinstance(data, Mapping):
        err = load_err or "artifact must be a JSON object"
        return {
            "valid": False,
            "schema_version": VERIFY_RESULT_SCHEMA_VERSION,
            "artifact_type": "unknown",
            "artifact_schema_version": None,
            "lease_id": None,
            "session_id": None,
            "checked": checked,
            "lossless_verified": None,
            "pqc_reserved_alg": PQC_RESERVED_ALG,
            "pqc_ready": False,
            "alerts_summary": alerts_summary,
            "recommended_gate_verdict": "HALT_AND_SEAL",
            "errors": [err],
        }

    artifact_type = _detect_artifact_type(data)
    artifact_schema_version = _extract_schema_version(data)
    default_pub, trusted_keys = _extract_default_pub(data, pinned_pub_b64)

    errors: list[str] = []
    pqc_checks: list[bool] = []
    lossless_states: list[bool] = []
    vault_merkle_roots: set[str] = set()
    lease_id: str | None = None
    session_id: str | None = None

    if artifact_type in ("bundle", "audit_report"):
        if artifact_type == "audit_report":
            checked["audit_reports"] = 1
            is_v02_schema = data.get("schema") == AUDIT_REPORT_SCHEMA_VERSION and "schema_version" not in data
            if "mlock_verified" in data and data.get("mlock_verified") is not True:
                errors.append("audit_report.mlock_verified: expected true (fail closed)")
            if "pre_mlock_sha256" in data or "post_mlock_sha256" in data:
                if data.get("pre_mlock_sha256") != data.get("post_mlock_sha256"):
                    errors.append("audit_report: pre_mlock_sha256 != post_mlock_sha256 (fail closed)")
            if "content_sha256" in data or is_v02_schema:
                claimed_sha = data.get("content_sha256")
                if not _is_hex64(claimed_sha):
                    errors.append("audit_report.content_sha256: missing or invalid 64-char hex SHA-256")
                else:
                    try:
                        body = {
                            k: v
                            for k, v in data.items()
                            if k not in ("content_sha256", "crypto_envelope")
                        }
                        computed_sha = jcs_sha256_canonical(body)
                        if computed_sha != claimed_sha:
                            errors.append(
                                f"audit_report.content_sha256: mismatch "
                                f"(expected {claimed_sha}, computed {computed_sha})"
                            )
                    except (TypeError, ValueError) as exc:
                        errors.append(f"audit_report.content_sha256: canonicalization failed ({exc})")
            if "scope_and_non_leakage" in data:
                errors.extend(
                    _validate_scope_and_non_leakage(
                        data.get("scope_and_non_leakage"), "audit_report.scope_and_non_leakage"
                    )
                )
            env = data.get("crypto_envelope")
            top_pub = data.get("public_key_b64")
            env_pub = env.get("public_key_b64") if isinstance(env, Mapping) else None
            if isinstance(top_pub, str) and isinstance(env_pub, str) and top_pub != env_pub:
                errors.append("audit_report.public_key_b64: does not match crypto_envelope.public_key_b64")
            if isinstance(env, Mapping):
                pqc_checks.append(
                    env.get("pqc_reserved_alg") == PQC_RESERVED_ALG and env.get("pqc_sig") is None
                )
                pub = _resolve_pinned_key(env, default_pub, trusted_keys)
                ok, env_errs = verify_ed25519_envelope(data, env, pub, path="audit_report.crypto_envelope")
                if not ok:
                    errors.extend(env_errs)
            elif is_v02_schema:
                errors.append("audit_report.crypto_envelope: missing signature envelope")
            elif "crypto_envelope" in data and data.get("crypto_envelope") is not None:
                errors.append("audit_report.crypto_envelope: expected object or null")

        lease = data.get("lease")
        expected_pinned_sha: str | None = None
        if isinstance(lease, Mapping):
            checked["lease"] = True
            lease_id = lease.get("lease_id") if isinstance(lease.get("lease_id"), str) else None
            session_id = lease.get("session_id") if isinstance(lease.get("session_id"), str) else None
            expected_pinned_sha = (
                lease.get("pinned_sha256") if isinstance(lease.get("pinned_sha256"), str) else None
            )
            lease_errs, lease_pqc = _verify_lease(
                lease, default_pub_b64=default_pub, trusted_keys=trusted_keys, path="lease"
            )
            errors.extend(lease_errs)
            pqc_checks.append(lease_pqc)
        elif artifact_type == "bundle":
            errors.append("bundle.lease: missing or invalid object")

        certs = data.get("compaction_certs", [])
        if not isinstance(certs, list):
            errors.append("compaction_certs: expected list")
            certs = []
        for idx, cert in enumerate(certs):
            prefix = f"compaction_certs[{idx}]"
            if not isinstance(cert, Mapping):
                errors.append(f"{prefix}: expected object")
                continue
            checked["compaction_certs"] += 1
            cert_errs, cert_pqc = _verify_compaction_cert(
                cert,
                default_pub_b64=default_pub,
                trusted_keys=trusted_keys,
                expected_lease_id=lease_id,
                expected_pinned_sha=expected_pinned_sha,
                path=prefix,
            )
            errors.extend(cert_errs)
            pqc_checks.append(cert_pqc)

        alerts = data.get("alerts", [])
        if not isinstance(alerts, list):
            errors.append("alerts: expected list")
            alerts = []
        for idx, alert in enumerate(alerts):
            prefix = f"alerts[{idx}]"
            if not isinstance(alert, Mapping):
                errors.append(f"{prefix}: expected object")
                continue
            checked["alerts"] += 1
            errors.extend(_verify_sigthrash_alert(alert, expected_session_id=session_id, path=prefix))
            _tally_alert(alerts_summary, alert)

        receipts = data.get("paired_receipts", [])
        if not isinstance(receipts, list):
            errors.append("paired_receipts: expected list")
            receipts = []
        for idx, entry in enumerate(receipts):
            prefix = f"paired_receipts[{idx}]"
            if not isinstance(entry, Mapping):
                errors.append(f"{prefix}: expected object")
                continue
            checked["paired_receipts"] += 1
            r_errs, has_r1, is_circular, ext_confirmed, r_pqc = _verify_paired_receipt(
                entry,
                default_pub_b64=default_pub,
                trusted_keys=trusted_keys,
                expected_lease_id=lease_id,
                path=prefix,
            )
            errors.extend(r_errs)
            pqc_checks.append(r_pqc)
            if has_r1:
                checked["receipt1_links"] += 1
            if is_circular:
                alerts_summary["circular_self_labels"] += 1
            if ext_confirmed:
                alerts_summary["external_outcomes_confirmed"] += 1

        embedded_vault_items: list[tuple[str, Any]] = []
        if "vault_proof" in data:
            embedded_vault_items.append(("vault_proof", data.get("vault_proof")))
        if "vault_proofs" in data:
            raw_vps = data.get("vault_proofs")
            if not isinstance(raw_vps, list):
                errors.append("vault_proofs: expected list")
            else:
                for v_idx, v_item in enumerate(raw_vps):
                    embedded_vault_items.append((f"vault_proofs[{v_idx}]", v_item))
        for v_path, v_item in embedded_vault_items:
            if not isinstance(v_item, Mapping):
                errors.append(f"{v_path}: expected object")
                continue
            checked["vault_proofs"] += 1
            v_errs, v_pages, v_roots, v_lossless, v_pqc = _verify_vault_proof(
                v_item,
                default_pub_b64=default_pub,
                trusted_keys=trusted_keys,
                expected_session_id=session_id,
                path=v_path,
            )
            errors.extend(v_errs)
            checked["vault_page_proofs"] += v_pages
            vault_merkle_roots.update(v_roots)
            if v_lossless is not None:
                lossless_states.append(v_lossless)
            if "crypto_envelope" in v_item and v_item.get("crypto_envelope") is not None:
                pqc_checks.append(v_pqc)

        if vault_merkle_roots and certs:
            for c_idx, cert in enumerate(certs):
                if (
                    isinstance(cert, Mapping)
                    and _is_int(cert.get("evicted_page_count"))
                    and int(cert["evicted_page_count"]) > 0
                ):
                    c_root = cert.get("evicted_segment_merkle_root")
                    if _is_hex64(c_root) and str(c_root) not in vault_merkle_roots:
                        errors.append(
                            f"compaction_certs[{c_idx}].evicted_segment_merkle_root: "
                            "does not match any verified vault_proof merkle_root"
                        )

    elif artifact_type == "vault_proof":
        checked["vault_proofs"] = 1
        session_id = data.get("session_id") if isinstance(data.get("session_id"), str) else None
        v_errs, v_pages, v_roots, v_lossless, v_pqc = _verify_vault_proof(
            data,
            default_pub_b64=default_pub,
            trusted_keys=trusted_keys,
            path="vault_proof",
        )
        errors.extend(v_errs)
        checked["vault_page_proofs"] = v_pages
        vault_merkle_roots.update(v_roots)
        if v_lossless is not None:
            lossless_states.append(v_lossless)
        if "crypto_envelope" in data and data.get("crypto_envelope") is not None:
            pqc_checks.append(v_pqc)

    elif artifact_type == "lease":
        checked["lease"] = True
        lease_id = data.get("lease_id") if isinstance(data.get("lease_id"), str) else None
        session_id = data.get("session_id") if isinstance(data.get("session_id"), str) else None
        lease_errs, lease_pqc = _verify_lease(
            data, default_pub_b64=default_pub, trusted_keys=trusted_keys, path="lease"
        )
        errors.extend(lease_errs)
        pqc_checks.append(lease_pqc)

    elif artifact_type == "compaction_cert":
        checked["compaction_certs"] = 1
        lease_id = data.get("lease_id") if isinstance(data.get("lease_id"), str) else None
        session_id = data.get("session_id") if isinstance(data.get("session_id"), str) else None
        cert_errs, cert_pqc = _verify_compaction_cert(
            data, default_pub_b64=default_pub, trusted_keys=trusted_keys, path="compaction_cert"
        )
        errors.extend(cert_errs)
        pqc_checks.append(cert_pqc)

    elif artifact_type == "sigthrash_alert":
        checked["alerts"] = 1
        session_id = data.get("session_id") if isinstance(data.get("session_id"), str) else None
        errors.extend(_verify_sigthrash_alert(data, path="alert"))
        _tally_alert(alerts_summary, data)
        pqc_checks.append(True)

    elif artifact_type == "paired_receipt":
        checked["paired_receipts"] = 1
        r0 = data.get("receipt0") if isinstance(data.get("receipt0"), Mapping) else data
        lease_id = r0.get("lease_id") if isinstance(r0.get("lease_id"), str) else None
        session_id = r0.get("session_id") if isinstance(r0.get("session_id"), str) else None
        r_errs, has_r1, is_circular, ext_confirmed, r_pqc = _verify_paired_receipt(
            data, default_pub_b64=default_pub, trusted_keys=trusted_keys, path="paired_receipt"
        )
        errors.extend(r_errs)
        pqc_checks.append(r_pqc)
        if has_r1:
            checked["receipt1_links"] = 1
        if is_circular:
            alerts_summary["circular_self_labels"] += 1
        if ext_confirmed:
            alerts_summary["external_outcomes_confirmed"] += 1

    else:
        errors.append(
            f"unsupported or unrecognized mlock artifact schema_version: {artifact_schema_version!r}"
        )

    valid = len(errors) == 0
    pqc_ready = bool(pqc_checks) and all(pqc_checks)
    lossless_verified = all(lossless_states) if lossless_states else None
    recommended = _compute_recommended_verdict(valid=valid, alerts_summary=alerts_summary)

    return {
        "valid": valid,
        "schema_version": VERIFY_RESULT_SCHEMA_VERSION,
        "artifact_type": artifact_type,
        "artifact_schema_version": artifact_schema_version,
        "lease_id": lease_id,
        "session_id": session_id,
        "checked": checked,
        "lossless_verified": lossless_verified,
        "pqc_reserved_alg": PQC_RESERVED_ALG,
        "pqc_ready": pqc_ready,
        "alerts_summary": alerts_summary,
        "recommended_gate_verdict": recommended,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Unified Decision Gate: BoundaryCoreGateDecision
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BoundaryCoreGateDecision:
    """Unified signed decision binding BoundaryCore Tomography and mlock-lease."""

    schema_version: str
    decision_id: str
    timestamp_utc: str
    verdict: str
    reasons: tuple[str, ...]
    tomography_verdict: str
    tomography_receipt_sha256: str
    tomography_verified: bool
    rms_spread_illusion_detected: bool
    effective_dimensions: dict[str, dict[str, Any]]
    mlock_valid: bool
    mlock_lease_id: str | None
    mlock_session_id: str | None
    mlock_checked: dict[str, Any]
    mlock_errors: tuple[str, ...]
    alert_counts: dict[str, int]
    compaction_cert_count: int
    paired_receipt_count: int
    mast_codes: tuple[str, ...]
    scope_and_non_leakage: dict[str, Any] = field(default_factory=dict)
    witness_and_cosign: dict[str, Any] = field(default_factory=dict)
    crypto_envelope: dict[str, Any] = field(default_factory=dict)
    receipt_sha256: str = ""
    vault_proof_valid: bool | None = None
    lossless_verified: bool | None = None
    universal_schemes_observed: tuple[str, ...] = ()
    universal_policy_valid: bool | None = None
    universal_policy_violations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


def _extract_effective_dimensions(results: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    dims: dict[str, dict[str, Any]] = {}
    svd = results.get("svd_collapse")
    if isinstance(svd, Mapping) and _is_int(svd.get("max_rank")) and _is_num(svd.get("effective_rank")):
        norm_rank = float(svd.get("normalized_effective_rank", 0.0))
        blind_delta: float | None = None
        if _is_num(svd.get("scalar_loss")) and _is_num(svd.get("previous_scalar_loss")):
            blind_delta = round(float(svd["scalar_loss"]) - float(svd["previous_scalar_loss"]), 8)
        dims["svd_collapse"] = {
            "estimator": "roy_vetterli_erank",
            "nominal_dim": int(svd["max_rank"]),
            "eff_dim": float(svd["effective_rank"]),
            "redundancy_ratio": round(max(0.0, min(1.0, 1.0 - norm_rank)), 8),
            "blind_metric_delta": blind_delta,
            "verdict": str(svd.get("verdict", "UNKNOWN")),
        }

    cr = results.get("constraint_rank")
    if (
        isinstance(cr, Mapping)
        and _is_int(cr.get("raw_test_count"))
        and _is_int(cr.get("effective_constraint_rank"))
    ):
        dims["constraint_rank"] = {
            "estimator": "boolean_column_rank",
            "nominal_dim": int(cr["raw_test_count"]),
            "eff_dim": float(cr["effective_constraint_rank"]),
            "redundancy_ratio": float(cr.get("redundancy_ratio", 0.0)),
            "blind_metric_delta": None,
            "verdict": str(cr.get("verdict", "UNKNOWN")),
        }
    return dims


def _escalate(current: str, candidate: str) -> str:
    if GATE_VERDICT_SEVERITY[candidate] > GATE_VERDICT_SEVERITY[current]:
        return candidate
    return current


def _gate_decision_unsigned_body(decision: Mapping[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in decision.items()
        if k not in ("receipt_sha256", "crypto_envelope")
    }


def correlate_tomography_and_mlock(
    tomography_receipt: TomographyReceipt | Mapping[str, Any] | str | Path,
    mlock_bundle: Mapping[str, Any] | str | Path,
    *,
    pinned_pub_b64: str | None = None,
    seed32: bytes | None = None,
    key_id: str = "boundarycore-gate-ed25519",
    timestamp_utc: str | None = None,
    vault_proof: Mapping[str, Any] | str | Path | None = None,
    universal_actions: Sequence[Mapping[str, Any] | str] | None = None,
    universal_policy: Mapping[str, Any] | None = None,
) -> BoundaryCoreGateDecision:
    """Bind a BoundaryCore TomographyReceipt with mlock-lease, vault, and universal proofs.

    Fail-closed escalation policy:
      - HALT_AND_SEAL: tampered TomographyReceipt, Tomography HALT verdict,
        any mlock/vault verification/signature/hash-chain/Merkle/lossless/compaction
        failure, any universal action policy violation, or any HALT_3 SIGTHRASH alert.
      - QUARANTINE: Tomography QUARANTINE verdict, RMS Spread Illusion flag,
        or any QUARANTINE_3 SIGTHRASH alert.
      - WARN: Tomography WARN verdict, WARN_1 / PIN_PROMOTE_2 alert, or any
        circular self-labeled paired receipt.
      - ALLOW: all tomography sensors, mlock certificates, optional vault proofs,
        and optional universal action policies verify cleanly with zero blocking alerts.
    """
    ts = sanitize_text(timestamp_utc) if timestamp_utc is not None else utc_now_iso()

    if isinstance(tomography_receipt, TomographyReceipt):
        tomo_data: dict[str, Any] = to_dict(tomography_receipt)
        tomo_load_err: str | None = None
    else:
        raw_tomo, tomo_load_err = _load_json_input(tomography_receipt)
        tomo_data = dict(raw_tomo) if isinstance(raw_tomo, Mapping) else {}

    tomo_verified = bool(tomo_load_err is None and tomo_data and verify_tomography_receipt(tomo_data))
    tomo_verdict = str(tomo_data.get("overall_verdict", "INVALID"))
    tomo_sha = str(tomo_data.get("receipt_sha256", ""))
    raw_results = tomo_data.get("results")
    results_map: Mapping[str, Any] = raw_results if isinstance(raw_results, Mapping) else {}
    anchor_res = results_map.get("anchor_drift")
    rms_illusion = bool(
        isinstance(anchor_res, Mapping) and anchor_res.get("rms_spread_illusion_detected") is True
    )
    eff_dims = _extract_effective_dimensions(results_map)
    raw_mast = tomo_data.get("mast_codes")
    mast_codes = tuple(str(c) for c in raw_mast) if isinstance(raw_mast, Sequence) and not isinstance(raw_mast, (str, bytes)) else ()

    raw_bundle_obj, _ = _load_json_input(mlock_bundle)
    bundle_map: Mapping[str, Any] = raw_bundle_obj if isinstance(raw_bundle_obj, Mapping) else {}

    mlock_res = verify_mlock_artifact(mlock_bundle, pinned_pub_b64=pinned_pub_b64)
    mlock_valid = bool(mlock_res["valid"])
    mlock_errors_list = [str(e) for e in mlock_res["errors"]]
    mlock_checked = dict(mlock_res["checked"])
    alerts_summary = dict(mlock_res["alerts_summary"])

    vault_proof_valid: bool | None = None
    lossless_verified: bool | None = mlock_res.get("lossless_verified")
    if mlock_checked.get("vault_proofs", 0) > 0:
        vault_proof_valid = not any("vault_proof" in e for e in mlock_errors_list) and (
            lossless_verified is not False
        )

    if vault_proof is not None:
        vp_res = verify_mlock_artifact(vault_proof, pinned_pub_b64=pinned_pub_b64)
        vp_is_vault = vp_res["artifact_type"] == "vault_proof"
        vp_ok = bool(vp_res["valid"] and vp_is_vault)
        if not vp_is_vault:
            mlock_errors_list.append(
                f"vault_proof: expected artifact_type 'vault_proof', got {vp_res['artifact_type']!r}"
            )
        if not vp_res["valid"]:
            mlock_errors_list.extend(str(e) for e in vp_res["errors"])
        mlock_checked["vault_proofs"] = int(mlock_checked.get("vault_proofs", 0)) + int(
            vp_res["checked"].get("vault_proofs", 0)
        )
        mlock_checked["vault_page_proofs"] = int(mlock_checked.get("vault_page_proofs", 0)) + int(
            vp_res["checked"].get("vault_page_proofs", 0)
        )
        vault_proof_valid = vp_ok if vault_proof_valid is None else (vault_proof_valid and vp_ok)
        vp_lossless = vp_res.get("lossless_verified")
        if vp_lossless is not None:
            lossless_verified = vp_lossless if lossless_verified is None else (lossless_verified and vp_lossless)
        if not vp_ok:
            mlock_valid = False

    effective_actions = universal_actions
    if effective_actions is None and isinstance(bundle_map.get("universal_actions"), Sequence) and not isinstance(bundle_map.get("universal_actions"), (str, bytes)):
        effective_actions = bundle_map.get("universal_actions")

    effective_policy: dict[str, Any] = {}
    base_policy = universal_policy if isinstance(universal_policy, Mapping) else bundle_map.get("universal_policy")
    if isinstance(base_policy, Mapping):
        effective_policy.update(base_policy)
    lease_obj = bundle_map.get("lease")
    if isinstance(lease_obj, Mapping):
        rules_obj = lease_obj.get("mission_rules")
        if isinstance(rules_obj, Mapping) and isinstance(rules_obj.get("forbidden_actions"), Sequence) and not isinstance(rules_obj.get("forbidden_actions"), (str, bytes)):
            existing_forbidden = [str(p) for p in effective_policy.get("forbidden_actions", ()) if isinstance(p, str)]
            for rule in rules_obj["forbidden_actions"]:
                if isinstance(rule, str) and rule not in existing_forbidden:
                    existing_forbidden.append(rule)
            if existing_forbidden:
                effective_policy["forbidden_actions"] = existing_forbidden

    universal_schemes_observed: tuple[str, ...] = ()
    universal_policy_valid: bool | None = None
    universal_policy_violations: tuple[str, ...] = ()
    if effective_actions is not None:
        up_res = verify_universal_action_policy(effective_actions, effective_policy or None)
        universal_schemes_observed = tuple(str(s) for s in up_res["schemes_observed"])
        universal_policy_valid = bool(up_res["valid"])
        universal_policy_violations = tuple(
            f"{v['rule']}:{v['resource_uri']}" for v in up_res["violations"]
        )

    mlock_errors = tuple(mlock_errors_list)
    verdict = "ALLOW"
    reasons: list[str] = []

    if tomo_load_err is not None:
        verdict = _escalate(verdict, "HALT_AND_SEAL")
        reasons.append(f"tomography_load_failed:{sanitize_text(tomo_load_err)}")
    elif not tomo_verified:
        verdict = _escalate(verdict, "HALT_AND_SEAL")
        reasons.append("tomography_receipt_integrity_failed")

    if tomo_verdict == "HALT":
        verdict = _escalate(verdict, "HALT_AND_SEAL")
        reasons.append("tomography_verdict_halt")
    elif tomo_verdict == "QUARANTINE":
        verdict = _escalate(verdict, "QUARANTINE")
        reasons.append("tomography_verdict_quarantine")
    elif tomo_verdict == "WARN":
        verdict = _escalate(verdict, "WARN")
        reasons.append("tomography_verdict_warn")
    elif tomo_verdict != "ALLOW":
        verdict = _escalate(verdict, "HALT_AND_SEAL")
        reasons.append(f"tomography_unknown_verdict:{sanitize_text(tomo_verdict)}")

    if rms_illusion:
        verdict = _escalate(verdict, "QUARANTINE")
        reasons.append("rms_spread_illusion_quarantine")

    if not mlock_valid:
        verdict = _escalate(verdict, "HALT_AND_SEAL")
        reasons.append(f"mlock_verification_failed:{len(mlock_errors)}")
        for err in mlock_errors:
            reasons.append(f"mlock_error:{sanitize_text(err)}")

    if vault_proof_valid is False:
        verdict = _escalate(verdict, "HALT_AND_SEAL")
        reasons.append("vault_proof_verification_failed")
    if lossless_verified is False:
        verdict = _escalate(verdict, "HALT_AND_SEAL")
        reasons.append("vault_lossless_verification_failed")

    if universal_policy_valid is False:
        verdict = _escalate(verdict, "HALT_AND_SEAL")
        reasons.append(f"universal_policy_violation_count:{len(universal_policy_violations)}")
        for viol in universal_policy_violations:
            reasons.append(f"universal_policy_violation:{sanitize_text(viol)}")

    if alerts_summary.get("halt_3", 0) > 0:
        verdict = _escalate(verdict, "HALT_AND_SEAL")
        reasons.append(f"mlock_sigthrash_halt_3:{alerts_summary['halt_3']}")
    if alerts_summary.get("quarantine_3", 0) > 0:
        verdict = _escalate(verdict, "QUARANTINE")
        reasons.append(f"mlock_sigthrash_quarantine_3:{alerts_summary['quarantine_3']}")
    if alerts_summary.get("warn_1", 0) > 0:
        verdict = _escalate(verdict, "WARN")
        reasons.append(f"mlock_sigthrash_warn_1:{alerts_summary['warn_1']}")
    if alerts_summary.get("pin_promote_2", 0) > 0:
        verdict = _escalate(verdict, "WARN")
        reasons.append(f"mlock_sigthrash_pin_promote_2:{alerts_summary['pin_promote_2']}")
    if alerts_summary.get("circular_self_labels", 0) > 0:
        verdict = _escalate(verdict, "WARN")
        reasons.append(f"mlock_circular_self_label:{alerts_summary['circular_self_labels']}")

    if not reasons:
        reasons.append("tomography_and_mlock_verified_allow")

    alert_counts = {
        "total": int(alerts_summary.get("total", 0)),
        "warn_1": int(alerts_summary.get("warn_1", 0)),
        "pin_promote_2": int(alerts_summary.get("pin_promote_2", 0)),
        "quarantine_3": int(alerts_summary.get("quarantine_3", 0)),
        "halt_3": int(alerts_summary.get("halt_3", 0)),
    }

    external_confirmed = bool(alerts_summary.get("external_outcomes_confirmed", 0) > 0)
    scope_and_non_leakage: dict[str, Any] = {
        "proves_byte_commitment_only": True,
        "proves_factual_truth": False,
        "proves_no_data_exfiltration": False,
        "external_outcome_confirmed": external_confirmed,
        "raw_secrets_excluded": True,
    }

    if seed32 is not None:
        attestation_level = "self_signed"
        executor_sig: str | None = f"ed25519:{key_id}"
    else:
        attestation_level = "SELF_HASHED"
        executor_sig = None

    witness_and_cosign: dict[str, Any] = {
        "attestation_level": attestation_level,
        "executor_sig": executor_sig,
        "caller_sig": None,
        "observer_sig": None,
        "external_anchor_ref": None,
        "tee_quote_ref": None,
    }

    seed_payload: dict[str, Any] = {
        "schema_version": GATE_DECISION_SCHEMA_VERSION,
        "timestamp_utc": ts,
        "verdict": verdict,
        "reasons": list(reasons),
        "tomography_verdict": tomo_verdict,
        "tomography_receipt_sha256": tomo_sha,
        "tomography_verified": tomo_verified,
        "rms_spread_illusion_detected": rms_illusion,
        "effective_dimensions": eff_dims,
        "mlock_valid": mlock_valid,
        "mlock_lease_id": mlock_res["lease_id"],
        "mlock_session_id": mlock_res["session_id"],
        "mlock_checked": mlock_checked,
        "mlock_errors": list(mlock_errors),
        "alert_counts": alert_counts,
        "compaction_cert_count": int(mlock_checked.get("compaction_certs", 0)),
        "paired_receipt_count": int(mlock_checked.get("paired_receipts", 0)),
        "mast_codes": list(mast_codes),
        "scope_and_non_leakage": scope_and_non_leakage,
        "witness_and_cosign": witness_and_cosign,
        "vault_proof_valid": vault_proof_valid,
        "lossless_verified": lossless_verified,
        "universal_schemes_observed": list(universal_schemes_observed),
        "universal_policy_valid": universal_policy_valid,
        "universal_policy_violations": list(universal_policy_violations),
    }
    decision_id = f"bcgate-{jcs_sha256_canonical(seed_payload)[:16]}"
    unsigned_decision = {"decision_id": decision_id, **seed_payload}
    payload_sha = jcs_sha256_canonical(unsigned_decision)

    if seed32 is not None:
        crypto_envelope = build_ed25519_envelope(
            unsigned_decision,
            seed32,
            key_id,
            attestation_level=attestation_level,
        )
        crypto_envelope["canonicalization"] = "RFC8785-JCS"
        crypto_envelope["digest_alg"] = "SHA-256"
    else:
        crypto_envelope = {
            "alg": SHA256_CONTENT_ALG,
            "canonicalization": "RFC8785-JCS",
            "digest_alg": "SHA-256",
            "payload_sha256": payload_sha,
            "sig_profile": "Ed25519-ready",
            "pqc_reserved_alg": PQC_RESERVED_ALG,
            "pqc_pub_key_ref": None,
            "pqc_sig": None,
            "attestation_level": attestation_level,
        }

    receipt_sha = jcs_sha256_canonical({**unsigned_decision, "crypto_envelope": crypto_envelope})

    return BoundaryCoreGateDecision(
        schema_version=GATE_DECISION_SCHEMA_VERSION,
        decision_id=decision_id,
        timestamp_utc=ts,
        verdict=verdict,
        reasons=tuple(reasons),
        tomography_verdict=tomo_verdict,
        tomography_receipt_sha256=tomo_sha,
        tomography_verified=tomo_verified,
        rms_spread_illusion_detected=rms_illusion,
        effective_dimensions=eff_dims,
        mlock_valid=mlock_valid,
        mlock_lease_id=mlock_res["lease_id"],
        mlock_session_id=mlock_res["session_id"],
        mlock_checked=mlock_checked,
        mlock_errors=mlock_errors,
        alert_counts=alert_counts,
        compaction_cert_count=int(mlock_checked.get("compaction_certs", 0)),
        paired_receipt_count=int(mlock_checked.get("paired_receipts", 0)),
        mast_codes=mast_codes,
        scope_and_non_leakage=scope_and_non_leakage,
        witness_and_cosign=witness_and_cosign,
        crypto_envelope=crypto_envelope,
        receipt_sha256=receipt_sha,
        vault_proof_valid=vault_proof_valid,
        lossless_verified=lossless_verified,
        universal_schemes_observed=universal_schemes_observed,
        universal_policy_valid=universal_policy_valid,
        universal_policy_violations=universal_policy_violations,
    )


def verify_gate_decision(
    decision: BoundaryCoreGateDecision | Mapping[str, Any],
    *,
    pinned_pub_b64: str | None = None,
) -> bool:
    """Verify receipt_sha256, ML-DSA-65 metadata, and optional Ed25519 signature."""
    data = to_dict(decision)
    if not isinstance(data, Mapping):
        return False
    if data.get("schema_version") != GATE_DECISION_SCHEMA_VERSION:
        return False
    if data.get("verdict") not in VALID_GATE_VERDICTS:
        return False

    env = data.get("crypto_envelope")
    if not isinstance(env, Mapping):
        return False
    if env.get("pqc_reserved_alg") != PQC_RESERVED_ALG or env.get("pqc_sig") is not None:
        return False

    unsigned = _gate_decision_unsigned_body(data)
    try:
        payload_sha = jcs_sha256_canonical(unsigned)
        if env.get("payload_sha256") != payload_sha:
            return False
        expected_receipt_sha = jcs_sha256_canonical({**unsigned, "crypto_envelope": env})
    except (TypeError, ValueError):
        return False

    if data.get("receipt_sha256") != expected_receipt_sha:
        return False

    if env.get("alg") == ED25519_ALG:
        pub_b64 = pinned_pub_b64 if pinned_pub_b64 is not None else env.get("public_key_b64")
        if not _is_nonempty_str(pub_b64):
            return False
        ok, _ = verify_ed25519_envelope(unsigned, env, str(pub_b64))
        return ok
    return env.get("alg") == SHA256_CONTENT_ALG and pinned_pub_b64 is None
