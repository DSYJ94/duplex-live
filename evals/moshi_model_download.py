"""Plain words: fetch exact public speech-model revisions and record file hashes."""
import argparse
import hashlib
import json
import re
import sys
from fnmatch import fnmatch
from pathlib import Path


MODELS = {
    "personaplex": ("nvidia/personaplex-7b-v1", "fdaf4090a61cb315c138a1faee287ffd6c716309"),
    "rag": ("kyutai/moshika-rag-pytorch-bf16", "7135a6e3c46abb66c2cd95cb04cbfcbe8376f83d"),
    "arc": ("kyutai/ARC4_Encoder_Llama", "c11e53d1016cc586262ee883755410e2ca47ba3c"),
    "stt": ("kyutai/stt-1b-en_fr-candle", "095e38f6242006a93c2541149b181988397f5c7c"),
    "native": ("kyutai/moshiko-pytorch-bf16", "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289"),
}


def sha256(path):
    # The Slurm host uses Python3.6; optional native hash sessions run only
    # inside the modern container. Both paths hash all bytes on a first read.
    if sys.version_info < (3, 7):
        return _sha256_uncached(path)
    from evals.immutable_file_hashes import active
    session=active()
    return session.digest(path,_sha256_uncached) if session is not None else _sha256_uncached(path)


def _sha256_uncached(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", choices=sorted(MODELS), action="append", required=True)
    ap.add_argument("--allow-download", action="store_true", help="Allow missing pinned assets to be fetched")
    ap.add_argument("--arc-tokenizer-revision", help="Explicit revision of the optional gated ARC tokenizer")
    args = ap.parse_args()
    from evals.storage_policy import snapshot

    selected = {label: MODELS[label] for label in args.model}
    if args.arc_tokenizer_revision:
        if "arc" not in selected or not re.fullmatch(r"[0-9a-f]{40}", args.arc_tokenizer_revision):
            ap.error("The optional ARC tokenizer requires --model arc and an exact 40-character revision")
        selected["arc_tokenizer"] = ("meta-llama/Llama-3.2-3B-Instruct", args.arc_tokenizer_revision)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for label, (repo, revision) in selected.items():
        patterns = (["tokenizer*", "special_tokens_map.json"] if label == "arc_tokenizer"
                    else ["*.json", "*.model", "*.safetensors"])
        if label == "personaplex":
            from evals.personaplex_train import MODEL_HASHES
            patterns = list(MODEL_HASHES) + ["config.json", "voices.tgz"]

        path = snapshot(repo, revision=revision, max_workers=2,
                        allow_patterns=patterns, allow_download=args.allow_download)
        if label == "arc_tokenizer":
            if not any(asset.is_file() for asset in path.glob("tokenizer*")):
                raise RuntimeError("Requested tokenizer is incomplete in the shared cache")
        elif not any(asset.is_file() for asset in path.glob("*.safetensors")):
            raise RuntimeError("Requested model weights are incomplete in the shared cache")
        manifest[label] = {"repo": repo, "revision": revision, "path": str(path),
                           "files": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
                                     for p in path.iterdir() if p.is_file() and any(
                                         fnmatch(p.name, pattern) for pattern in patterns)}}
        if label == "personaplex":
            recorded = manifest[label]["files"]
            if any(recorded.get(name, {}).get("sha256") != digest for name, digest in MODEL_HASHES.items()):
                raise RuntimeError("Exact PersonaPlex model, codec and tokenizer hashes required")
        (args.out / "model-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps({"event": "asset_ready", "label": label, "path": str(path)}), flush=True)


if __name__ == "__main__":
    main()
