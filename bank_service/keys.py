"""The bank's key material, created on first run and kept in keys_dir.

keys_dir (git-ignored, mode 0700) holds, each file mode 0600:
  hmac.key             32 random bytes for the pseudonym (shared by both
                       profiles, so a person's pseudonym does not depend on
                       where the sigmoid runs)
and one HE key set per profile (common/he.py): the "logit" set directly in
keys_dir (where it has always been), the "poly" set in keys_dir/poly/:
  he_context.seal      CKKS context with the secret key (no Galois keys)
  public_context.seal  the matching public context for POST /contexts
                       (Galois keys, plus relinearisation keys for "poly";
                       no secret key)
  meta.json            feature count the Galois keys were made for (and the
                       profile, for "poly")
  scorer_context.json  cached context_id for this profile (written by ScorerClient)

The secret keys and the HMAC key are never sent anywhere.
"""

from __future__ import annotations

import json
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

import tenseal as ts

from common import he
from common.sigmoid_poly import SigmoidPoly

HE_CONTEXT = "he_context.seal"
PUBLIC_CONTEXT = "public_context.seal"
HMAC_KEY = "hmac.key"
META = "meta.json"
SCORER_CONTEXT = "scorer_context.json"
_HE_FILES = (HE_CONTEXT, PUBLIC_CONTEXT, META)


@dataclass
class BankKeys:
    he_context: ts.Context  # private: holds the secret key
    public_context: bytes   # what the scorer gets
    hmac_key: bytes
    keys_dir: Path          # this profile's folder
    profile: str = "logit"

    @property
    def scorer_context_path(self) -> Path:
        return self.keys_dir / SCORER_CONTEXT


def profile_dir(keys_dir: Path, profile: str) -> Path:
    he.PROFILES[profile]  # KeyError for an unknown profile
    return Path(keys_dir) if profile == "logit" else Path(keys_dir) / profile


def _write_private(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


def _private_dir(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def _load_or_create_hmac(keys_dir: Path) -> bytes:
    path = keys_dir / HMAC_KEY
    if not path.exists():
        _write_private(path, secrets.token_bytes(32))
    key = path.read_bytes()
    if len(key) != 32:
        raise RuntimeError(f"{path} must hold 32 bytes")
    return key


def load_or_create(keys_dir: Path, n_features: int, profile: str = "logit") -> BankKeys:
    keys_dir = Path(keys_dir)
    pdir = profile_dir(keys_dir, profile)
    present = [name for name in _HE_FILES if (pdir / name).exists()]
    if present and len(present) != len(_HE_FILES):
        missing = sorted(set(_HE_FILES) - set(present))
        raise RuntimeError(
            f"{pdir} is incomplete (missing {missing}); delete the folder to make new keys"
        )
    if present and not (keys_dir / HMAC_KEY).exists():
        # A pseudonym made with a new key would not match earlier ones.
        raise RuntimeError(f"{keys_dir} is incomplete (missing {HMAC_KEY}); delete the folder")
    _private_dir(keys_dir)
    hmac_key = _load_or_create_hmac(keys_dir)
    if not present:
        return _create(pdir, n_features, profile, hmac_key)

    meta = json.loads((pdir / META).read_text())
    if meta.get("profile", "logit") != profile:
        raise RuntimeError(f"keys in {pdir} are for the {meta.get('profile')} profile")
    if meta["n_features"] != n_features:
        raise RuntimeError(
            f"keys in {pdir} were made for {meta['n_features']} features, the model "
            f"now has {n_features}; delete the folder to make new keys"
        )
    return BankKeys(
        he_context=he.load_private_context((pdir / HE_CONTEXT).read_bytes()),
        public_context=(pdir / PUBLIC_CONTEXT).read_bytes(),
        hmac_key=hmac_key,
        keys_dir=pdir,
        profile=profile,
    )


def _create(pdir: Path, n_features: int, profile: str, hmac_key: bytes) -> BankKeys:
    _private_dir(pdir)
    bank_ctx, public = he.make_contexts(n_features, profile=profile)
    _write_private(pdir / HE_CONTEXT, he.serialize_private_context(bank_ctx))
    _write_private(pdir / PUBLIC_CONTEXT, public)
    # meta.json last: its presence marks a complete set. The logit set keeps
    # its original meta.json (no profile field).
    meta = {"n_features": n_features} if profile == "logit" else {"n_features": n_features, "profile": profile}
    _write_private(pdir / META, json.dumps(meta).encode())
    return BankKeys(bank_ctx, public, hmac_key, pdir, profile)


def check_pair(keys: BankKeys, n_features: int, poly: SigmoidPoly | None = None) -> None:
    """Encrypt, score with the public context and decrypt, all locally.

    Catches a public_context.seal that does not belong to he_context.seal
    before any applicant is scored. Uses unit weights, not the model's.
    """
    scorer_ctx = he.load_public_context(keys.public_context)
    if he.context_profile(scorer_ctx) != keys.profile:
        raise RuntimeError(f"public context in {keys.keys_dir} is not a {keys.profile} context")
    if keys.profile == "poly":
        poly = poly or SigmoidPoly.load()
        x = [1.0 / n_features] * n_features            # z = 1 with unit weights
        ct = he.encrypt_vector(keys.he_context, x)
        out = he.encrypted_sigmoid_poly(scorer_ctx, ct, [1.0] * n_features, 0.0, poly)
        expected, tol = poly(1.0), 1e-3
    else:
        ct = he.encrypt_vector(keys.he_context, [1.0] * n_features)
        out = he.encrypted_logit(scorer_ctx, ct, [1.0] * n_features, 0.0)
        expected, tol = float(n_features), 1e-3
    if abs(he.decrypt_logit(keys.he_context, out) - expected) > tol:
        raise RuntimeError(f"keys in {keys.keys_dir} do not match; delete the folder")
