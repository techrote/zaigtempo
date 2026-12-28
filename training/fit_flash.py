"""Experimental Zaigtempo adapter fit for the native Flash DiT, not ACE-Step."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import re
import sys


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream, "sha256").hexdigest()


def load_index(path: Path):
    root = path.resolve().parent
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or obj.get("schema") != 1 or not isinstance(obj.get("entries"), list):
        raise ValueError("Expected prepared corpus dataset.json schema 1")
    rows, ids, groups, sources, tensors = [], set(), {}, {}, {}
    for row in obj["entries"]:
        if not isinstance(row, dict):
            raise ValueError("Invalid corpus row")
        name, group, part = (row.get(key) for key in ("id", "recording_group", "split"))
        if not isinstance(name, str) or not name or name in ids or not isinstance(group, str) or not group:
            raise ValueError("Missing recording group or duplicate example ID")
        if part not in ("train", "validation"):
            raise ValueError("Split must be train or validation")
        if not isinstance(row.get("caption"), str) or not row["caption"].strip():
            raise ValueError("Missing caption")
        if not isinstance(row.get("lyrics", ""), str):
            raise ValueError("Lyrics must be text")
        src, expected = row.get("source_sha256"), row.get("tensor_sha256")
        for fingerprint in (src, expected):
            if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
                raise ValueError("Missing corpus provenance or tensor checksum")
        for key, bucket in ((group, groups), (src, sources), (expected, tensors)):
            if bucket.setdefault(key, part) != part:
                raise ValueError("Recording or tensor leaks across train/validation")
        ref = Path(row["tensor"])
        target = (root / ref).resolve(strict=True)
        if ref.is_absolute() or not target.is_relative_to(root) or target.suffix.lower() != ".npz":
            raise ValueError("Tensor must be a relative .npz inside the prepared corpus")
        if target.stat().st_size > 8 * 1024 * 1024 or digest(target) != expected:
            raise ValueError("Prepared tensor integrity check failed")
        rows.append(dict(row, tensor_path=target))
        ids.add(name)
    if {row["split"] for row in rows} != {"train", "validation"}:
        raise ValueError("Need at least one train and one validation recording")
    return rows


def read_tensor(path, limit, vocab):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        latent, codes = data["latent"], data["tokens"]
        if (latent.ndim != 2 or latent.shape[1:] != (128,) or codes.ndim != 1
                or len(latent) != len(codes) or not len(latent) or len(latent) > limit
                or not np.issubdtype(latent.dtype, np.floating) or not np.isfinite(latent).all()
                or not np.issubdtype(codes.dtype, np.integer) or np.any(codes < 0) or np.any(codes >= vocab)):
            raise ValueError("Expected finite Flash native 25 Hz [frames,128] latents and same-length local music IDs")
        return latent.astype("float32", copy=False), codes.astype("int64", copy=False)


def attach_lora(core, rank, alpha, last_blocks):
    import torch
    from torch import nn

    class Adapter(nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.base = linear
            kwargs = dict(device=linear.weight.device, dtype=torch.float32)
            self.a = nn.Linear(linear.in_features, rank, bias=False, **kwargs)
            self.b = nn.Linear(rank, linear.out_features, bias=False, **kwargs)
            nn.init.zeros_(self.b.weight)

        def forward(self, x):
            result = self.base(x)
            return result + (self.b(self.a(x.float())) * (alpha / rank)).to(result.dtype)

    core.requires_grad_(False)
    targets = []
    layers = core.transformer.layers
    for index in range(max(0, len(layers) - last_blocks), len(layers)):
        parent = layers[index].mlp
        for child in ("up_proj", "down_proj"):
            original = getattr(parent, child)
            if not isinstance(original, nn.Linear):
                raise ValueError("Expected the full-precision Flash backbone, not quantized C++ weights")
            adapter = Adapter(original)
            setattr(parent, child, adapter)
            targets.append((f"layers.{index}.mlp.{child}", adapter))
    if not targets:
        raise ValueError("No compatible Flash DiT projections")
    return targets


def flow_loss(core, clean, noise, time, silence, codes, prompt, lyric):
    import torch
    true_frames = clean.shape[0]
    tail = true_frames % 2
    total = true_frames + tail
    source = silence.repeat(math.ceil(total / len(silence)), 1)[:total].float()
    mask = torch.arange(total, device=clean.device) < true_frames
    if tail:
        clean = torch.cat((clean, source[-1:]))
        noise = torch.cat((noise, source[-1:]))
        codes = torch.cat((codes, codes[-1:]))
    raw_t = time.reshape(1)
    mixed = torch.where(mask[:, None], torch.lerp(clean, noise, raw_t), source)
    prediction = core(mixed, source, mask.long(), codes, raw_t, prompt, lyric).float()
    return torch.nn.functional.mse_loss(prediction[:true_frames], (noise - clean)[:true_frames])


def export_adapter(path, targets, alpha, facts):
    from safetensors.torch import save_file
    tensors = {}
    for name, adapter in targets:
        tensors[f"{name}.lora_A.weight"] = adapter.a.weight.detach().float().cpu().contiguous()
        tensors[f"{name}.lora_B.weight"] = adapter.b.weight.detach().float().cpu().contiguous()
    temp = path.with_suffix(".staging.safetensors")
    save_file(tensors, str(temp), metadata={"alpha": str(alpha), "zaigtempo_model": "flash-dit", **facts})
    os.replace(temp, path)


def fit(args):
    import random
    import torch
    from acemusic.backend.pytorch.dit import AceMusicFlashDiT
    from acemusic.lm.conditions import Condition
    from acemusic.lora import ENV, DIT_ENV

    rows = load_index(args.index)
    if args.steps < 1 or args.rank < 1 or args.alpha <= 0 or args.last_blocks < 1 or args.max_frames < 1:
        raise ValueError("Positive steps, rank, alpha, blocks and frame limit required")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.alpha):
        raise ValueError("Positive finite learning rate and alpha required")
    if not re.fullmatch(r"[0-9a-f]{64}", args.weights_sha256):
        raise ValueError("Provide the full verified BF16 DiT archive SHA-256")
    checkpoint = args.dit_dir / "weights.safetensors"
    if digest(checkpoint) != args.weights_sha256:
        raise ValueError("DiT weights do not match the selected fingerprint")
    if args.out.exists():
        raise ValueError("Training output folder already exists; use a new private directory")
    if ENV in os.environ or DIT_ENV in os.environ:
        raise ValueError("Start the trainer with upstream adapter environment variables unset")
    os.environ.pop("ACEMUSIC_COMPILE", None)
    torch.manual_seed(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    # Use the fork's native Flash text towers, silence latent and full DiT. No source tensor is updated.
    runtime = AceMusicFlashDiT(args.dit_dir, device)
    core = runtime.model
    targets = attach_lora(core, args.rank, args.alpha, args.last_blocks)
    params = [p for p in core.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    vocab = core.embeddings.ace_music_token_embed.num_embeddings
    for row in rows:
        read_tensor(row["tensor_path"], args.max_frames, vocab)
    args.out.mkdir(parents=True, exist_ok=False)

    def loss_for(row, generator):
        latent, ids = read_tensor(row["tensor_path"], args.max_frames, vocab)
        condition = Condition(row["caption"], row.get("lyrics") or "", len(ids) / 25.0, caption_source="given")
        with torch.no_grad():
            (prompt, lyric), _ = runtime._conditions(asdict(condition))
        # Outside inference_mode: cached frozen text embeddings must be normal tensors for backward.
        prompt, lyric = prompt.detach().clone(), lyric.detach().clone()
        clean = torch.from_numpy(latent.copy()).to(device)
        codes = torch.from_numpy(ids.copy()).to(device)
        noise = torch.randn(clean.shape, generator=generator, device=device)
        time = torch.rand(1, generator=generator, device=device).clamp_(0.001, 0.999)
        return flow_loss(core, clean, noise, time, runtime.silence, codes, prompt, lyric)

    train = [r for r in rows if r["split"] == "train"]
    validation = [r for r in rows if r["split"] == "validation"]
    rand, gen = random.Random(args.seed), torch.Generator(device=device).manual_seed(args.seed)

    def val():
        compare = torch.Generator(device=device).manual_seed(args.seed + 1)
        with torch.no_grad():
            return sum(float(loss_for(r, compare)) for r in validation) / len(validation)

    before = val()
    with (args.out / "metrics.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, args.steps + 1):
            row = rand.choice(train)
            opt.zero_grad(set_to_none=True)
            loss = loss_for(row, gen)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite flow objective")
            loss.backward()
            if step == 1 and not any(p.grad is not None and p.grad.abs().max().item() > 0 for p in params):
                raise RuntimeError("No gradient reached the Flash adapters")
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            log.write(json.dumps({"step": step, "id": row["id"], "flow_mse": float(loss.detach())}) + "\n")
            log.flush()
    after = val()
    if not all(math.isfinite(x) for x in (before, after)):
        raise ValueError("Non-finite validation objective")
    facts = {"base_sha256": args.weights_sha256, "data_sha256": digest(args.index)}
    export_adapter(args.out / "flash_dit_lora.safetensors", targets, args.alpha, facts)
    receipt = {**facts, "steps": args.steps, "device": args.device, "validation_before": before,
               "validation_after": after, "train": len(train), "validation": len(validation),
               "adapter_modules": [name for name, _ in targets], "seed": args.seed,
               "objective": "experimental matched linear rectified flow; v = noise - clean"}
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    check = actions.add_parser("check")
    check.add_argument("index", type=Path)
    train = actions.add_parser("fit")
    train.add_argument("index", type=Path)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--dit-dir", type=Path, required=True)
    train.add_argument("--weights-sha256", required=True)
    train.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    train.add_argument("--threads", type=int, default=6)
    train.add_argument("--steps", type=int, default=8)
    train.add_argument("--rank", type=int, default=4)
    train.add_argument("--alpha", type=float, default=8)
    train.add_argument("--last-blocks", type=int, default=2)
    train.add_argument("--max-frames", type=int, default=512)
    train.add_argument("--lr", type=float, default=0.0001)
    train.add_argument("--seed", type=int, default=771)
    args = p.parse_args()
    if args.action == "check":
        rows = load_index(args.index)
        print(json.dumps({split: sum(row["split"] == split for row in rows) for split in ("train", "validation")}))
    else:
        fit(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Zaigtempo Flash training: {exc}") from exc
