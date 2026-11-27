![Chatterbox Multilingual](./Chatterbox-Multilingual.png)

# Chatterbox Nepali (नेपाली)

Open-source **Nepali (Devanagari) text-to-speech** with zero-shot voice cloning, built on Resemble AI's [Chatterbox](https://github.com/resemble-ai/chatterbox).

This repository is a fork of `resemble-ai/chatterbox`. It keeps the whole upstream model family and adds a Nepali fine-tune, the fixes Devanagari needs, and an OpenAI-compatible speech server so apps can use it.

> [!NOTE]
> Resemble AI retired Chatterbox in August 2026 and no longer maintains it. The upstream code stays public under the MIT license. This fork carries on the Nepali work on top of it and pulls in upstream changes where they help.

**🎧 Listen:** [a long paragraph](samples/rainbow_paragraph_achyut.wav) (cloned from a 10 s reference clip) · [a greeting](samples/greeting_default_voice.wav) · short replies: [नमस्ते।](samples/short_namaste.wav), [ठीक छ।](samples/short_thik_chha.wav). More in [samples/](samples/).

---

## The base project: Chatterbox

Chatterbox is a family of open-source TTS models:

| Model | Size | Languages | Notes |
|---|---|---|---|
| **Chatterbox-Multilingual** (v2, v3) | 500M | 23 | Zero-shot voice cloning across languages. **The Nepali fine-tune is built on v2.** |
| Chatterbox-Turbo | 350M | English | Low latency, paralinguistic tags (`[laugh]`, `[cough]`). |
| Chatterbox-Nano | 110M | English | Turbo architecture, runs ~3× realtime on 8 CPU cores. |
| Chatterbox (original) | 500M | English | CFG and exaggeration controls. |

How it works: a Llama-style transformer (**T3**) turns text tokens into speech tokens, conditioned on a voice embedding from a short reference clip. **S3Gen** then turns the speech tokens into a 24 kHz waveform. Every output carries Resemble AI's imperceptible [PerTh watermark](https://github.com/resemble-ai/perth).

All upstream models and examples still work here: see `example_tts.py`, `example_tts_turbo.py`, `example_tts_nano.py` and `example_vc.py`. Upstream's model cards, demos and evaluations are in the [upstream README](https://github.com/resemble-ai/chatterbox#readme).

## What this fork adds

- **Nepali language support** (`language_id="ne"`): a `[ne]` tokenizer tag, a vocabulary grown to 2455 tokens, and weight loading that tolerates the size change.
- **A Nepali fine-tune** of Multilingual v2, published on Hugging Face as [`officialuser/chatterbox-nepali`](https://huggingface.co/officialuser/chatterbox-nepali).
- **A training script** (`src/chatterbox/train_nepali.py`) with a corrected next-token (causal-shift) loss and Apple Silicon (MPS) support.
- **Devanagari stability fixes** in the alignment analyzer:
  - Short sentences no longer babble. The end-of-text checks scale with the text length, and speech stops soon after the last word; one or two words used to run on for 3–7 s. One-word inputs no longer crash.
  - EOS is only suppressed for the first half of the text. Devanagari attention lags behind, and suppressing EOS later locked generation into babbling.
  - Generation is forced to stop on runaway repetition of a single speech token.
- **A crash fix.** Speech tokens outside the vocoder's vocabulary (≥ 6561) are dropped. Before this, a random CUDA device-side assert could poison the process until a restart.
- **The alignment analyzer kept and made opt-in.** Upstream removed it for v3; here it stays on for v2 and the Nepali fine-tune, and is off for v3. Its attention hooks are now removed after every call, so a long-running server no longer piles them up.
- **An OpenAI-compatible speech server** (`openai_tts_server.py`): `POST /v1/audio/speech`, voices by name, sentence chunking for long text, and an optional API key.
- **A Nepali number normalizer** (`nepali_numbers.py`) that speaks digits, times, money and percentages as Nepali words (`रु. २५०` → दुई सय पचास रुपैयाँ).
- **Folders:** `voices/` holds reference clips to clone (only the shared Achyut clip is committed); `samples/` holds example outputs.
- **Tools:** a Gradio UI (`gradio_nepali.py`), a CLI (`test_nepali.py`) and a checkpoint converter (`convert_checkpoint.py`).

---

## Quick start

```bash
git clone https://github.com/manoj010/chatterbox-np.git
cd chatterbox-np
conda create -n chatterbox_ne python=3.11 -y
conda activate chatterbox_ne
pip install -e .

# Nepali weights (only the epoch-20 checkpoint is published)
curl -L --fail -o t3_nepali_epoch_20.pt \
  https://huggingface.co/officialuser/chatterbox-nepali/resolve/main/t3_nepali_epoch_20.pt
python convert_checkpoint.py t3_nepali_epoch_20.pt     # -> t3_mtl_nepali_final.safetensors
```

The ~3 GB base model downloads from Hugging Face on first run. For a CUDA build of torch, GPU timings and more detail, see **[docs/SETUP.md](docs/SETUP.md)**.

### Speak from the command line

```bash
python test_nepali.py \
  --checkpoint t3_mtl_nepali_final.safetensors \
  --ref_audio voices/achyut_ref_10s.wav \
  --text "तपाईंको नयाँ नेपाली एआई तयार छ।" \
  --output out.wav
```

`--checkpoint` also accepts a raw `.pt`. On an M2 Max, a ~45-word paragraph takes about 115 s. On an RTX 4050 laptop GPU, a short sentence takes 14–20 s.

### Web UI

```bash
python gradio_nepali.py          # http://127.0.0.1:7860
```

### Speech server for apps

```bash
python openai_tts_server.py --port 8880
curl http://127.0.0.1:8880/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"input": "नमस्ते", "voice": "default", "response_format": "mp3"}' -o out.mp3
```

Any OpenAI TTS client works with `base_url="http://127.0.0.1:8880/v1"`. Add voices by dropping a clean 5–10 s WAV into `voices/`. Endpoints, formats and options are in [docs/SETUP.md](docs/SETUP.md#3-the-openai-compatible-speech-server).

### From Python

```python
import torch, torchaudio as ta
from safetensors.torch import load_file
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

model = ChatterboxMultilingualTTS.from_pretrained("cuda")      # base v2 + analyzer
state = load_file("t3_mtl_nepali_final.safetensors")
model.t3.load_state_dict({k.replace("patched_model.", "").replace("model.", ""): v
                          for k, v in state.items()}, strict=False)

wav = model.generate("नमस्ते, म तपाईंलाई कसरी सहयोग गर्न सक्छु?", language_id="ne",
                     audio_prompt_path="voices/achyut_ref_10s.wav")
ta.save("out.wav", wav, model.sr)
```

---

## Training

The published checkpoint is fine for testing. For natural prosody in your own voice, train for **50 to 100 epochs** on your own dataset.

**Dataset layout:**

```text
data/nepali/
├── metadata.csv
└── wavs/
    ├── voice_01.wav
    └── ...
```

`metadata.csv` is pipe-separated, has no header, and uses `filename|[ne]text`:

```csv
voice_01|[ne]नमस्ते संसार यो मेरो आवाज हो
voice_02|[ne]नेपाली भाषा धेरै मीठो छ
```

Audio should be mono WAV (24 or 48 kHz), 2–10 s per clip.

**Resume from the published checkpoint:**

```bash
python src/chatterbox/train_nepali.py \
  --manifest data/nepali/metadata.csv \
  --device mps \
  --batch_size 4 --accum_steps 4 \
  --epochs 50 --save_every 5 \
  --resume_t3_weights t3_nepali_epoch_20.pt
```

Use `--device cuda` on NVIDIA. At the final epoch the script writes `t3_mtl_nepali_final.safetensors`, which every tool here loads by default.

---

## Limits

- **Nepali only** with the fine-tune. English text is read with a Nepali accent, or badly.
- **TTS only.** No speech-to-text.
- **Weights load with `strict=False`.** A mismatched checkpoint loads silently and sounds bad, so check the load log.
- Weights and voice WAVs are gitignored. Back them up yourself.

## Keeping up with upstream

```bash
git remote add upstream https://github.com/resemble-ai/chatterbox.git
git fetch upstream && git merge upstream/master
```

## Credits and license

- Chatterbox architecture and base models: **Resemble AI** ([resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox)), which builds on CosyVoice, HiFT-GAN, Llama 3, S3Tokenizer and Real-Time-Voice-Cloning.
- Nepali fine-tune and Devanagari fixes: **officialuser** ([officialuser/chatterbox-nepali](https://github.com/officialuser/chatterbox-nepali)).
- Reference audio `voices/achyut_ref_10s.wav`: **Achyut Ghimire (Bulbul)**.
- Speech server, number normalizer, stability fixes and upstream merge: this fork.

MIT License (see [LICENSE](LICENSE)). Generated audio is watermarked. Don't use this to impersonate people or deceive anyone.

```bibtex
@misc{chatterboxtts2025,
  author       = {{Resemble AI}},
  title        = {{Chatterbox-TTS}},
  year         = {2025},
  howpublished = {\url{https://github.com/resemble-ai/chatterbox}}
}
```
