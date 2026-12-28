# Zaigtempo / Flash DiT adapter training

This is an experimental, local fitter for **ACE Music V1 Flash**, not ACE Studio and not ACE-Step. The official app loads adapters; its v0.4.0 release does not ship this trainer. The project fork contains the newer official Flash recording-to-latent/token encoder. This pipeline uses that encoder and fits a small DiT LoRA (sound and timbre); it does not train the looped arrangement/language model. The objective follows the released inference convention (interpolate from clean latent to noise and predict noise minus clean). It is not a claim to reproduce the vendor’s unpublished full training recipe.

## Windows setup and files

- The separate DevRig Flash application can use the official CPU C++ path for inference. A CPU PyTorch environment is used for the encoder and fitter. The GTX 1650 SUPER has 4 GiB; do not assume GPU training fits.
- Use Python 3.12+ and vendor-supported PyTorch for the selected OS/device. From the repository root, use a private virtual environment. The default CPU command below does not install a CUDA stack. Do not install the optional GPU kernels merely to run these CPU commands.

```powershell
python -m venv .zaig-venv
$py = (Resolve-Path .\.zaig-venv\Scripts\python.exe).Path
& $py -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -e .
ffmpeg -version
```

- Install the official **full-precision** Flash model components separately, outside the checkout: the fork’s matching Flash audio encoder kit (MS2 latent encoder, LM audio-tokenizer LoRA and projector), full BF16 Flash LM directory (for the tokenizer), the audio decoder directory, and the **full** DiT directory containing its tokenizer, configuration and unquantized `weights.safetensors`. Portable C++ quantized inference weights are not a substitute. The CLI-only v0.4.0 application install does not imply these components are present. See the fork’s [cover documentation](../docs/COVER.md), [setup guide](../docs/INSTALL.md), and [official model repository](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash). Verify the selected checkpoint against its official published checksum or pinned file revision.
- Code publishes separately from the corpus. Keep all recordings, captions tied to those recordings, manifests, caches, model weights and adapters outside Git. Only supply original, public-domain, or explicitly cleared material for the task. Do not copy the Zaaggenz reference archive into a training corpus.

## From recordings to a native adapter

Author a private JSON Lines manifest with separate recording groups for training and validation. Different segments or exports of the same composition belong to the same group. Example rows (these paths are examples, not supplied audio):

```jsonl
{"id":"a","recording_group":"original-session-a","split":"train","audio":"audio/session-a.wav","caption":"Original industrial percussion study, clipped low transient, sparse rhythm","lyrics":"","source_rights":"original","from_s":0,"to_s":8}
{"id":"b","recording_group":"original-session-b","split":"validation","audio":"audio/session-b.wav","caption":"Original overdriven percussion study, shorter tail, deliberate gaps","lyrics":"","source_rights":"original","from_s":0,"to_s":8}
```

```powershell
& $py -m training.corpus validate $manifest
& $py -m training.corpus prepare $manifest $privatePrepared --encoder $encoder --decoder $decoder --lm $lm --python $py
& $py -m training.fit_flash check (Join-Path $privatePrepared 'dataset.json')
$sha = (Get-FileHash (Join-Path $dit 'weights.safetensors') -Algorithm SHA256).Hash.ToLowerInvariant()
& $py -m training.fit_flash fit (Join-Path $privatePrepared 'dataset.json') --dit-dir $dit --weights-sha256 $sha --out $newPrivateRun --device cpu --steps 8
```

Defaults: rank 4, alpha 8, the last two backbone blocks’ MLP projections, one sample per optimizer step, and short clips. Start with 4–8 seconds and only a couple of recordings for a real hardware smoke test. Then train on deliberate variation, with untouched recording families in validation. Keep a fixed-seed, same-prompt base/adapter A/B; judge whether density and low-end envelope transfer without recognizable source material. Lower validation flow loss alone doesn’t prove that.

Output: `flash_dit_lora.safetensors`, per-step `metrics.jsonl`, and `receipt.json` with base/dataset hashes and fixed-noise holdout loss. Load the DiT adapter (not the LM slot) at moderate strength in a matching PyTorch or MLX Flash inference runtime; the release documents `acemusic service start --dit-lora PATH --dit-lora-scale 0.75`. Check that your installed audio backend accepts it. The C++ CPU install is an inference bring-up, not validation of adapted playback. Never upload an adapter or its recordings by default. Review the [official weights license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE) before public or commercial use.

## Verification boundaries

```powershell
& $py -B -m unittest discover -s training -p 'test_*.py' -v
```

The local tests use synthesized non-musical clicks for FFmpeg preprocessing and a mock for the heavy encoder. The fitter test uses the upstream FlowText2Music forward with a tiny test backbone and exercises real backward/update, safetensors export and the official Flash DiT adapter loader. Passing these checks does not establish full-weight encoding, full-weight fit throughput on DevRig, convergence, or adapted audio playback.

A separate DevRig end-to-end CPU smoke used the full pinned Flash weights, not the toy backbone: two distinct 2-second synthetic foley clips encoded to native latents/tokens, one real optimizer step on two final-block projections, a held-out loss measurement, and a 262,784-byte adapter accepted by the stock loader with both exact full-checkpoint tensor shapes. This proves the pipeline runs on this CPU. It does not establish useful genre transfer, sustained training speed, or audible adapter behavior.
