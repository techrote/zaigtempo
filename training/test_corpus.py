"""Corpus tests create synthetic isolated clicks, no music or real model weights."""
import array
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave
import zipfile

from training import corpus


def click_file(path, amplitude, size=16000 * 3):
    # A silent mono bed with isolated foley clicks, not a beat or tune.
    samples = array.array("h", [0]) * size
    for pos in (311, 16691, 28498):
        if pos < size:
            samples[pos] = amplitude
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(samples.tobytes())


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="flash-corpus-fixture-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / "clips.jsonl"
        click_file(self.root / "a.wav", 2000)
        click_file(self.root / "b.wav", 4000)
        common = dict(caption="Isolated synthetic foley transients", source_rights="original",
                      from_s=0.1, to_s=2.4)
        self.entries = [
            dict(common, id="cueA", recording_group="Room A", split="train", audio="a.wav"),
            dict(common, id="cueB", recording_group="Room B", split="validation", audio="b.wav",
                 lyrics=""),
        ]
        self._write(self.entries)
        self.models = {}
        for name in ("encoder", "decoder", "lm"):
            self.models[name] = self.root / name
            self.models[name].mkdir()
        for item in ("ms2/ms2_latent_encoder.safetensors",
                     "tokenizer/flash-audiotok-lm-lora.safetensors",
                     "tokenizer/flash-audiotok-lm-projector.safetensors"):
            dummy = self.models["encoder"] / item
            dummy.parent.mkdir(exist_ok=True)
            dummy.write_bytes(b"mock encoder fixture")

    def _write(self, rows):
        self.manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_validation_binds_source_bytes(self):
        a, b = corpus.validate(self.manifest)
        self.assertEqual(a.source_sha256, hashlib.sha256((self.root / "a.wav").read_bytes()).hexdigest())
        self.assertNotEqual(a.source_sha256, b.source_sha256)
        self.assertEqual(a.lyrics, "")

    def test_validate_public_cli(self):
        command = [sys.executable, "-B", str(Path(corpus.__file__).resolve()),
                   "validate", str(self.manifest)]
        p = subprocess.run(command, check=True, capture_output=True, text=True)
        self.assertIn("validate: 2 rights-declared clips", p.stdout)
        self._write([self.entries[0]])
        p = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("train and one validation", p.stderr)

    def test_group_leak_is_case_insensitive(self):
        self.entries[1]["recording_group"] = "room A"
        self._write(self.entries)
        with self.assertRaisesRegex(corpus.CorpusError, "recording_group"):
            corpus.validate(self.manifest)

    def test_duplicate_bytes_leak_even_with_distinct_groups(self):
        shutil.copyfile(self.root / "a.wav", self.root / "b.wav")
        with self.assertRaisesRegex(corpus.CorpusError, "SHA-256 spans"):
            corpus.validate(self.manifest)

    def test_invalid_bounds_rights_ids_and_paths(self):
        cases = [
            ({"from_s": -1}, "from_s"), ({"to_s": 1.5}, "clip duration"),
            ({"to_s": "3"}, "finite number"), ({"source_rights": "unknown"}, "source_rights"),
            ({"audio": "../outer.wav"}, "relative"), ({"audio": "C:foo.wav"}, "relative"),
            ({"audio": "/tmp/a.wav"}, "relative"), ({"id": "CUEA"}, "duplicate id"),
            ({"id": "../clip"}, "invalid"), ({"id": "nul"}, "invalid"), ({"audio": "a.wav:stream"}, "relative"),
        ]
        for variation, error in cases:
            with self.subTest(variation=variation):
                self._write([self.entries[0], {**self.entries[1], **variation}])
                with self.assertRaisesRegex(corpus.CorpusError, error):
                    corpus.validate(self.manifest)

    def test_symlink_escape_rejected_when_supported(self):
        with tempfile.TemporaryDirectory() as outer:
            escaped = Path(outer, "external.wav")
            click_file(escaped, 1000)
            try:
                (self.root / "link.wav").symlink_to(escaped)
            except OSError as exc:
                self.skipTest(f"host does not allow symlinks: {exc}")
            self.entries[1]["audio"] = "link.wav"
            self._write(self.entries)
            with self.assertRaisesRegex(corpus.CorpusError, "inside the manifest"):
                corpus.validate(self.manifest)

    def test_repository_is_not_an_allowed_corpus_location(self):
        (self.root / ".git").mkdir()
        with self.assertRaisesRegex(corpus.CorpusError, "outside Git"):
            corpus.validate(self.manifest)

    def test_duplicate_keys_and_one_split_rejected(self):
        self._write([self.entries[0]])
        with self.assertRaisesRegex(corpus.CorpusError, "train and one validation"):
            corpus.validate(self.manifest)
        self.manifest.write_text('{"id":"x","id":"y"}\n', encoding="utf-8")
        with self.assertRaisesRegex(corpus.CorpusError, "duplicate JSON key"):
            corpus.validate(self.manifest)

    @staticmethod
    def _fake_encoder(path):
        header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (1,), }"
        header += b" " * ((-len(header)-11) % 64) + b"\n"
        payload = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + struct.pack("<f", 0.0)
        with zipfile.ZipFile(path, "w") as archive:
            for name in ("latent.npy", "tokens.npy", "first.npy", "seconds.npy"):
                archive.writestr(name, payload)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_real_pcm_decode_with_mocked_native_encoder_and_immutable_publish(self):
        out = self.root / "private-results"
        native_run = corpus._run
        seen = []

        def run(command, label, **kwargs):
            if command[1:3] != ["-m", corpus.ENCODER_MODULE]:
                return native_run(command, label, **kwargs)
            options = dict(zip(command[3::2], command[4::2]))
            self.assertEqual(options["--backend"], "pytorch")
            self.assertEqual(options["--device"], "cpu")
            self.assertEqual(Path(options["--audio"]).stat().st_size, 110400 * 8)
            with Path(options["--audio"]).open("rb") as held:
                samples = list(struct.iter_unpack("<ff", held.read()))
            self.assertTrue(any(abs(x) > 0 for x, _ in samples))
            self.assertTrue(all(left == right for left, right in samples))
            text = json.loads(Path(options["--text"]).read_text(encoding="utf-8"))
            self.assertEqual(text, {"caption": "Isolated synthetic foley transients", "lyrics": ""})
            self._fake_encoder(Path(options["--out"]))
            seen.append(options)

        with patch.object(corpus, "_run", side_effect=run):
            index = corpus.prepare(self.manifest, out, **self.models)
        self.assertEqual(len(seen), 2)
        self.assertEqual(index, json.loads((out / "dataset.json").read_text(encoding="utf-8")))
        for row in index["entries"]:
            path = out / row["tensor"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row["tensor_sha256"])
            self.assertEqual(row["pcm_frames"], 110400)
        self.assertEqual({p.name for p in out.iterdir()}, {"tensors", "dataset.json"})
        with self.assertRaisesRegex(corpus.CorpusError, "immutable output"):
            corpus.prepare(self.manifest, out, **self.models)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_short_source_fails_without_publishing_or_calling_encoder(self):
        self.entries[1]["from_s"] = 2
        self.entries[1]["to_s"] = 4
        self._write([self.entries[1], self.entries[0]])
        out = self.root / "private-results"
        with self.assertRaisesRegex(corpus.CorpusError, "does not cover"):
            corpus.prepare(self.manifest, out, **self.models)
        self.assertFalse(out.exists())
        self.assertFalse(list(self.root.glob(".flash-corpus-*")))


if __name__ == "__main__":
    unittest.main()
