"""Prepare a private, rights-declared corpus for the fork's Flash song encoder."""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
import zipfile


RATE = 48_000
CHANNELS = 2
BYTES_PER_SAMPLE = 4
MIN_SECONDS = 2
MAX_SECONDS = 20
ENCODER_MODULE = "acemusic.backend.song_encoder"
RIGHTS = {"original", "permission", "public_domain"}
FORMATS = {
    ".wav": "wav", ".flac": "flac", ".aiff": "aiff", ".aif": "aiff",
    ".mp3": "mp3", ".m4a": "mov", ".ogg": "ogg", ".opus": "ogg",
}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\Z")
KEYS = {"id", "recording_group", "split", "audio", "caption", "lyrics",
        "source_rights", "from_s", "to_s"}
WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"{x}{i}" for x in ("COM", "LPT") for i in range(1, 10)}
TENSORS = {"latent.npy", "tokens.npy", "first.npy", "seconds.npy"}


class CorpusError(ValueError):
    """Invalid corpus state or an unsuccessful preparation operation."""


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _outside_git(path: Path) -> None:
    for parent in (path, *path.parents):
        if (parent / ".git").exists() or (parent / ".git").is_symlink():
            raise CorpusError(f"private corpus, recordings and outputs must be outside Git: {path}")


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CorpusError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise CorpusError(f"unsupported JSON number: {value}")


def _value(row, key, maxlen, *, optional=False):
    result = row.get(key, "" if optional else None)
    if not isinstance(result, str) or len(result) > maxlen or (not optional and not result.strip()):
        raise CorpusError(f"invalid {key}")
    if "\0" in result:
        raise CorpusError(f"NUL in {key}")
    return result


def _seconds(value, key):
    if type(value) not in (int, float):
        raise CorpusError(f"{key} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise CorpusError(f"{key} is too large") from exc
    if not math.isfinite(result) or not 0 <= result <= 24 * 60 * 60:
        raise CorpusError(f"{key} must be finite and within 24 hours")
    return result


def _audio_path(folder, supplied):
    if (not supplied or ":" in supplied or "\\" in supplied
            or supplied.startswith("/") or PureWindowsPath(supplied).anchor
            or any(piece in ("", ".", "..") or piece.endswith((" ", "."))
                   for piece in supplied.split("/"))):
        raise CorpusError("audio must be a safe path relative to the manifest (use '/' separators)")
    path = (folder / supplied).resolve(strict=True)
    if not path.is_relative_to(folder) or not path.is_file():
        raise CorpusError("audio path must resolve to a regular file inside the manifest directory")
    if path.suffix.lower() not in FORMATS:
        raise CorpusError("unsupported audio file extension")
    _outside_git(path)
    return path


@dataclass(frozen=True)
class Row:
    id: str
    recording_group: str
    split: str
    audio: Path
    caption: str
    lyrics: str
    source_rights: str
    from_s: float
    to_s: float
    source_sha256: str


def validate(manifest: Path) -> list[Row]:
    """Validate declarations and bind each manifest row to exact local source bytes."""
    return _read_manifest(manifest)[0]


def _read_manifest(manifest: Path):
    manifest = manifest.resolve(strict=True)
    _outside_git(manifest)
    if not manifest.is_file() or manifest.stat().st_size > 16 * 1024**2:
        raise CorpusError("manifest must be a JSONL file no larger than 16 MiB")
    raw = manifest.read_bytes()
    rows = []
    ids = set()
    groups = {}
    split_hashes = {}
    hashes = {}
    for line_num, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        if len(rows) >= 5000:
            raise CorpusError("manifest is limited to 5,000 clips")
        try:
            item = json.loads(line, object_pairs_hook=_json_object, parse_constant=_reject_constant)
            if not isinstance(item, dict) or set(item) - KEYS:
                raise CorpusError("expected a row object with documented keys only")
            clip_id = _value(item, "id", 80)
            group = _value(item, "recording_group", 120).strip()
            split = _value(item, "split", 10)
            rights = _value(item, "source_rights", 20)
            if (not NAME.fullmatch(clip_id) or clip_id.casefold() in ids
                    or clip_id.upper() in WINDOWS_RESERVED):
                raise CorpusError("invalid or duplicate id (case-insensitive)")
            if split not in {"train", "validation"} or rights not in RIGHTS:
                raise CorpusError("invalid split or missing recognized source_rights declaration")
            path = _audio_path(manifest.parent, _value(item, "audio", 4096))
            start, stop = (_seconds(item.get(key), key) for key in ("from_s", "to_s"))
            if not MIN_SECONDS <= stop - start <= MAX_SECONDS:
                raise CorpusError("clip duration must be 2 to 20 seconds")
            caption = _value(item, "caption", 4096)
            lyrics = _value(item, "lyrics", 16000, optional=True)
            if path not in hashes:
                hashes[path] = _sha(path)
            sha = hashes[path]
            group_key = group.casefold()
            if groups.get(group_key, split) != split:
                raise CorpusError("recording_group spans train and validation")
            if split_hashes.get(sha, split) != split:
                raise CorpusError("source file SHA-256 spans train and validation")
            groups[group_key] = split
            split_hashes[sha] = split
            ids.add(clip_id.casefold())
            rows.append(Row(clip_id, group, split, path, caption, lyrics, rights, start, stop, sha))
        except (ValueError, OSError) as exc:
            raise CorpusError(f"manifest line {line_num}: {exc}") from exc
    if {row.split for row in rows} != {"train", "validation"}:
        raise CorpusError("manifest needs at least one train and one validation clip")
    return rows, hashlib.sha256(raw).hexdigest()


def _run(cmd, label, *, timeout=900):
    try:
        return subprocess.run(cmd, check=True, capture_output=True, encoding="utf-8",
                              errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise CorpusError(f"{label}: exceeded {timeout} seconds") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()[-1800:]
        raise CorpusError(f"{label}: exit {exc.returncode}: {detail}") from exc


def _decode(row, audio, ffmpeg):
    _run([
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
        "-protocol_whitelist", "file", "-f", FORMATS[row.audio.suffix.lower()],
        "-i", str(row.audio), "-ss", f"{row.from_s:.9f}",
        "-t", f"{row.to_s - row.from_s:.9f}", "-map", "0:a:0", "-vn",
        "-sn", "-dn", "-ac", str(CHANNELS), "-ar", str(RATE),
        "-c:a", "pcm_f32le", "-f", "f32le", str(audio),
    ], f"{row.id}: FFmpeg decode", timeout=120)
    bytes_per_frame = CHANNELS * BYTES_PER_SAMPLE
    size = audio.stat().st_size
    expected = round((row.to_s - row.from_s) * RATE)
    if size % bytes_per_frame or abs(size // bytes_per_frame - expected) > 1:
        raise CorpusError(f"{row.id}: trimmed audio does not cover the requested frames")
    samples = array.array("f")
    if samples.itemsize != BYTES_PER_SAMPLE:
        raise CorpusError("host does not expose four-byte floating point samples")
    samples.frombytes(audio.read_bytes())
    if sys.byteorder != "little":
        samples.byteswap()
    if not all(map(math.isfinite, samples)):
        raise CorpusError(f"{row.id}: decoded non-finite PCM")
    return size // bytes_per_frame, _sha(audio)


def _profile(path, label, *, required=()):
    path = Path(path).resolve(strict=True)
    if not path.is_dir() or any(not (path / item).is_file() for item in required):
        raise CorpusError(f"{label} model folder missing files: {path}")
    return path


def _check_tensor(path):
    try:
        with zipfile.ZipFile(path) as body:
            members = body.infolist()
            if len(members) != len(TENSORS) or {i.filename for i in members} != TENSORS:
                raise CorpusError("unexpected song_encoder NPZ members")
            for item in members:
                if not 8 <= item.file_size <= 256 * 1024**2:
                    raise CorpusError("invalid song_encoder array size")
                with body.open(item) as member:
                    if member.read(6) != b"\x93NUMPY":
                        raise CorpusError("unexpected song_encoder array file format")
            corrupt = body.testzip()
            if corrupt:
                raise CorpusError(f"corrupt song_encoder member: {corrupt}")
    except zipfile.BadZipFile as exc:
        raise CorpusError("invalid song_encoder NPZ container") from exc


def prepare(manifest: Path, out: Path, *, encoder, decoder, lm,
            python=sys.executable, ffmpeg="ffmpeg") -> dict:
    """Run the exact CPU song encoder and publish one complete private snapshot."""
    rows, manifest_sha = _read_manifest(manifest)
    source_manifest = manifest.resolve(strict=True)
    out = out.absolute()
    if out.exists() or out.is_symlink():
        raise CorpusError(f"refusing to overwrite immutable output: {out}")
    parent = out.parent.resolve(strict=True)
    out = parent / out.name
    _outside_git(out)
    # Don't publish temporary PCM/caption files or include local model paths in the index.
    encoder = _profile(encoder, "encoder", required=(
        "ms2/ms2_latent_encoder.safetensors",
        "tokenizer/flash-audiotok-lm-lora.safetensors",
        "tokenizer/flash-audiotok-lm-projector.safetensors",
    ))
    decoder = _profile(decoder, "decoder")
    lm = _profile(lm, "language")
    ffmpeg_version = _run([ffmpeg, "-version"], "FFmpeg version", timeout=15).stdout.splitlines()[0]
    index = {
        "schema": 1,
        "manifest_sha256": manifest_sha,
        "rights": "owner-declared; not independently authenticated",
        "encoding": {"module": ENCODER_MODULE, "backend": "pytorch", "device": "cpu",
                     "sample_rate": RATE, "channels": CHANNELS, "pcm": "f32le",
                     "ffmpeg_version": ffmpeg_version,
                     "encoder_weights": {
                         name: _sha(encoder / name) for name in (
                             "ms2/ms2_latent_encoder.safetensors",
                             "tokenizer/flash-audiotok-lm-lora.safetensors",
                             "tokenizer/flash-audiotok-lm-projector.safetensors",
                         )
                     }},
        "entries": [],
    }
    with tempfile.TemporaryDirectory(prefix=".flash-corpus-", dir=parent) as pending:
        pending = Path(pending)
        target = pending / "ready"
        tensor_dir = target / "tensors"
        tensor_dir.mkdir(parents=True)
        for row in rows:
            try:
                if _sha(row.audio) != row.source_sha256:
                    raise CorpusError("source changed since manifest validation")
                audio = pending / "audio.f32"
                prompt = pending / "text.json"
                rel_tensor = f"tensors/{row.id}.npz"
                tensor = target / rel_tensor
                frames, pcm_sha = _decode(row, audio, ffmpeg)
                if _sha(row.audio) != row.source_sha256:
                    raise CorpusError("source changed during decode")
                prompt.write_text(json.dumps({"caption": row.caption, "lyrics": row.lyrics},
                                             ensure_ascii=False), encoding="utf-8")
                _run([
                    python, "-m", ENCODER_MODULE, "--backend", "pytorch", "--device", "cpu",
                    "--audio", str(audio), "--encoder", str(encoder), "--decoder", str(decoder),
                    "--lm", str(lm), "--text", str(prompt), "--out", str(tensor),
                ], f"{row.id}: CPU song_encoder")
                _check_tensor(tensor)
                index["entries"].append({
                    "id": row.id, "split": row.split, "caption": row.caption, "lyrics": row.lyrics,
                    "tensor": rel_tensor, "tensor_sha256": _sha(tensor),
                    "source_sha256": row.source_sha256, "recording_group": row.recording_group,
                    "source_rights": row.source_rights, "from_s": row.from_s, "to_s": row.to_s,
                    "pcm_sha256": pcm_sha, "pcm_frames": frames,
                })
                audio.unlink()
                prompt.unlink()
            except (OSError, ValueError) as exc:
                raise CorpusError(f"prepare {row.id}: {exc}") from exc
        if _sha(source_manifest) != manifest_sha:
            raise CorpusError("manifest changed during preparation")
        (target / "dataset.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if out.exists() or out.is_symlink():
            raise CorpusError(f"output appeared during preparation: {out}")
        target.rename(out)
    return index


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    check = commands.add_parser("validate")
    check.add_argument("manifest", type=Path)
    prep = commands.add_parser("prepare")
    prep.add_argument("manifest", type=Path)
    prep.add_argument("out", type=Path)
    for name in ("encoder", "decoder", "lm"):
        prep.add_argument(f"--{name}", type=Path, required=True)
    prep.add_argument("--python", default=sys.executable,
                      help="Python interpreter with the pinned fork installed")
    prep.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args(argv)
    try:
        if args.mode == "validate":
            rows = validate(args.manifest)
        else:
            rows = prepare(args.manifest, args.out, encoder=args.encoder, decoder=args.decoder,
                           lm=args.lm, python=args.python, ffmpeg=args.ffmpeg)["entries"]
        print(f"{args.mode}: {len(rows)} rights-declared clips")
        return 0
    except (OSError, ValueError) as exc:
        print(f"corpus: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
