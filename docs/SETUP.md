# Setup, weights and the speech server

This guide covers installing Chatterbox Nepali, getting the fine-tuned weights, running on a GPU, and using the OpenAI-compatible speech server (`openai_tts_server.py`).

For what the project is, see the main [README](../README.md).

---

## 1. Install

Python 3.10 or 3.11 is recommended.

```bash
git clone https://github.com/manoj010/chatterbox-np.git
cd chatterbox-np

conda create -n chatterbox_ne python=3.11 -y
conda activate chatterbox_ne
pip install -e .
pip install fastapi uvicorn soundfile     # for the speech server
```

The package installs as **editable**, so code edits take effect on the next run without a reinstall.

### NVIDIA GPU

`pip install -e .` can pull a **CPU-only** torch build. On NVIDIA, swap in the CUDA build without touching other packages:

```bash
pip install --force-reinstall --no-deps torch==2.6.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # must print True
```

pip may warn that `torchrun.exe` / `torchfrtrace.exe` aren't on PATH. That's cosmetic; ignore it.

### Tested with

| Package | Version |
|---|---|
| Python | 3.11.18 |
| torch / torchaudio | 2.6.0+cu124 |
| gradio | 6.8.0 |
| fastapi / uvicorn | 0.163.2 / 0.54.0 |

The device is picked automatically in this order: **MPS (Apple Silicon) → CUDA → CPU**.

| Where | Time per short sentence |
|---|---|
| CPU (laptop) | ~55 s |
| RTX 4050 Laptop (6 GB) | ~14–20 s |
| M2 Max | ~115 s per ~45-word paragraph |

The model uses about **3.7 GB of VRAM** while loaded.

---

## 2. Weights

### 2.1 Base model (automatic, ~3 GB)

On first run, `ChatterboxMultilingualTTS.from_pretrained()` downloads the base model from Hugging Face (`ResembleAI/chatterbox`) into the Hugging Face cache (`~/.cache/huggingface/hub/models--ResembleAI--chatterbox/`, or `%USERPROFILE%\.cache\huggingface\hub\…` on Windows):

| File | Purpose |
|---|---|
| `t3_mtl23ls_v2.safetensors` | Base multilingual T3 (text → speech tokens). The Nepali weights load over this. |
| `s3gen.pt` | Speech tokens → waveform. |
| `ve.pt` | Voice encoder (for cloning). |
| `conds.pt` | The built-in **default** voice. |
| `grapheme_mtl_merged_expanded_v1.json`, `Cangjie5_TC.json` | Tokenizer data. |

Set `HF_TOKEN` to silence the warning about unauthenticated downloads.

### 2.2 Nepali fine-tune

Only the epoch-20 training checkpoint is published. Download it and convert it to the `.safetensors` file the scripts load:

```bash
curl -L --fail -o t3_nepali_epoch_20.pt \
  https://huggingface.co/officialuser/chatterbox-nepali/resolve/main/t3_nepali_epoch_20.pt
python convert_checkpoint.py t3_nepali_epoch_20.pt      # -> t3_mtl_nepali_final.safetensors
```

The output is about twice the size of the `.pt` (4.2 GB vs 2.1 GB), because the tensors are re-saved at full precision. You can delete the `.pt` afterwards.

If you train further (see the README's training section), training writes `t3_mtl_nepali_final.safetensors` itself at the final epoch.

> Weights (`*.pt`, `*.safetensors`) and audio (`*.wav`) are gitignored. Back them up yourself.

---

## 3. The OpenAI-compatible speech server

`openai_tts_server.py` is a small FastAPI app that serves the Nepali model through **OpenAI's TTS API** (`POST /v1/audio/speech`). Any client that lets you set an OpenAI base URL can use it.

```bash
conda activate chatterbox_ne
python openai_tts_server.py --port 8880       # wait for "Ready: http://127.0.0.1:8880/v1"
```

On Windows, set `PYTHONIOENCODING=utf-8` so Nepali text prints cleanly in the console log.

The server doesn't need ffmpeg: `soundfile` (libsndfile 1.2+) writes MP3, Ogg/Opus, WAV and FLAC itself.

To stop it, press `Ctrl+C` in its terminal. If it runs in the background, stop whatever listens on the port:

```powershell
Get-NetTCPConnection -LocalPort 8880 -State Listen | ForEach-Object { Stop-Process -Id $_.OwningProcess }
```

```bash
kill $(lsof -t -i :8880)        # Linux / macOS
```

### Endpoints

| Method & path | What it does |
|---|---|
| `GET /` | Browser test page: type text, pick a voice, press **Speak**. |
| `GET /health` | `{"ok": true, "device": "cuda", "sample_rate": 24000}` |
| `GET /v1/models` | `[{"id": "chatterbox-nepali"}]` |
| `GET /v1/audio/voices` | `{"voices": ["default", "achyut_ref_10s", ...]}` |
| `POST /v1/audio/speech` | Text in, audio out. |
| `GET /docs` | Interactive OpenAPI docs. |

Request body (same fields as OpenAI's):

```json
{
  "input": "नमस्ते, म तपाईंलाई कसरी सहयोग गर्न सक्छु?",
  "model": "chatterbox-nepali",
  "voice": "default",
  "response_format": "mp3"
}
```

- `response_format`: `mp3`, `opus` / `ogg` (Ogg Opus), `wav`, `flac` or `pcm`. Anything else returns **400**.
- `input`: at most **4000 characters**. Longer input returns **400**.
- `speed` and `instructions` are accepted for compatibility but **ignored**.
- If generation fails, the server returns **500** with `{"error": {"message": ...}}` and keeps running.

### What the server adds on top of the model

1. **Loads the model once** at start-up.
2. **Voices by name.** `default` is the built-in voice. Any other name is cloned from `voices/<name>.wav` and cached after first use. Unknown names (including OpenAI's `alloy`, `coral`…) fall back to `default`. To add a voice, drop a clean, mono, 5–10 s WAV into `voices/`; no restart is needed.
3. **Splits long text** at sentence ends (`। ॥ . ! ?` and newlines) into pieces of up to 220 characters, speaks each, and joins them with 0.18 s of silence. Chatterbox babbles or cuts off on long input, and each piece is capped at 1000 speech tokens (about 40 s of audio).
4. **Reads numbers as Nepali words** (`nepali_numbers.py`):

   | Written | Spoken |
   |---|---|
   | `रु. २५०`, `Rs 250`, `NPR 250` | दुई सय पचास रुपैयाँ |
   | `9:30` / `21:00` | नौ बजेर तीस मिनेट / नौ बजे |
   | `१,२५०` / `1,00,000` | एक हजार दुई सय पचास / एक लाख |
   | `२.५` | दुई दशमलव पाँच |
   | `१५%` | पन्ध्र प्रतिशत |
   | `९८४१२३४५६७` (7+ digits, no commas) | digit by digit (phone numbers) |

   Run `python nepali_numbers.py` to see sample conversions.
5. **One request at a time.** A lock keeps requests from overwriting each other's voice conditioning; concurrent requests queue.
6. **Optional API key.** With `--api-key`, every `/v1/*` call needs `Authorization: Bearer <key>`.
7. **Fixed generation settings:** `language_id="ne"`, exaggeration 0.5, temperature 0.8, top_p 0.95, repetition_penalty 1.2.

### Options

| Flag | Env var | Default |
|---|---|---|
| `--host` | `CHATTERBOX_HOST` | `127.0.0.1` |
| `--port` | `CHATTERBOX_PORT` | `8880` |
| `--checkpoint` | `CHATTERBOX_CKPT` | `t3_mtl_nepali_final.safetensors` (`.pt` also works) |
| `--api-key` | `CHATTERBOX_API_KEY` | none |

If the checkpoint is missing, the server warns and runs on the **base** multilingual weights, which speak Nepali badly. Look for `Loading fine-tuned weights from …` in the start-up log.

### Calling it

```bash
curl http://127.0.0.1:8880/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"input": "नमस्ते", "voice": "default", "response_format": "mp3"}' -o out.mp3
```

PowerShell (send the body as UTF-8 bytes so Devanagari survives):

```powershell
$body = @{ input = "नमस्ते"; voice = "default"; response_format = "mp3" } | ConvertTo-Json
Invoke-WebRequest http://127.0.0.1:8880/v1/audio/speech -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body ([Text.Encoding]::UTF8.GetBytes($body)) -OutFile out.mp3
```

OpenAI Python SDK:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8880/v1", api_key="unused")
client.audio.speech.create(model="chatterbox-nepali", voice="default",
                           input="नमस्ते").write_to_file("out.mp3")
```

From a Docker container on the same machine, use `http://host.docker.internal:8880/v1`.

### Exposing it

The default bind is `127.0.0.1` (this machine only). To serve other machines:

1. Run it on a host with a GPU (4 GB+ VRAM).
2. Start it with `--host 0.0.0.0 --api-key <long-random-key>`.
3. Put HTTPS (a reverse proxy or tunnel) in front, and expose only `/v1/*`.

---

## 4. Gradio UI vs the server

| | `gradio_nepali.py` | `openai_tts_server.py` |
|---|---|---|
| **For** | A person trying voices in a browser | Apps and scripts |
| **Port** | 7860 | 8880 |
| **Model loading** | On each page load | Once, at start-up |
| **Voice** | Upload or record a clip each time | By name, cached |
| **Long text** | Sent in one go | Split at sentences |
| **Digits / money / times** | Read as-is | Converted to Nepali words |
| **Settings** | Sliders + seed | Fixed |

Both load the same weights, so on a 6 GB GPU run only one at a time.

---

## 5. Known limits

- **Nepali only.** `language_id` is fixed to `ne`; English text is read with a Nepali accent, or badly.
- **Speaks only.** No speech-to-text.
- **Slow, one request at a time.** Keep inputs short where latency matters.
- **Weights load with `strict=False`.** A wrong checkpoint loads silently and sounds bad instead of raising. Check the start-up log.
- Reference clips work best clean, mono and 5–10 s long, with no music or background noise.
