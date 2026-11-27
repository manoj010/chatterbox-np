"""
OpenAI-compatible speech server for Chatterbox Nepali.

Serves POST /v1/audio/speech (the same request OpenAI's TTS API takes), so any
app that speaks OpenAI's API (e.g. a "Self-hosted" voice model) can use the
fine-tuned Nepali model. The model is loaded once at start-up, not per session
like gradio_nepali.py.

    conda activate chatterbox_ne
    python openai_tts_server.py --port 8880            # http://127.0.0.1:8880/v1

    curl http://127.0.0.1:8880/v1/audio/speech -H "Content-Type: application/json" \
      -d '{"input": "नमस्ते", "voice": "default", "response_format": "mp3"}' -o out.mp3

Voices: "default" is Chatterbox's built-in voice. Any other name is a reference
WAV to clone, looked up as voices/<name>.wav, then samples/<name>.wav
(e.g. "achyut_ref_10s"). GET /v1/audio/voices lists them.

Options (flags or environment):
    --host / CHATTERBOX_HOST         default 127.0.0.1
    --port / CHATTERBOX_PORT         default 8880
    --checkpoint / CHATTERBOX_CKPT   default t3_mtl_nepali_final.safetensors
    --api-key / CHATTERBOX_API_KEY   if set, requests need "Authorization: Bearer <key>"
"""
import argparse
import io
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from nepali_numbers import normalize as normalize_nepali

ROOT = Path(__file__).resolve().parent
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
MAX_INPUT_CHARS = 4000
CHUNK_CHARS = 220          # Chatterbox stays clean on short pieces; long text babbles or cuts off.
GAP_SECONDS = 0.18         # silence between pieces

FORMATS = {
    # response_format: (soundfile format, subtype, mime)
    "mp3": ("MP3", None, "audio/mpeg"),
    "opus": ("OGG", "OPUS", "audio/ogg"),
    "ogg": ("OGG", "OPUS", "audio/ogg"),
    "wav": ("WAV", "PCM_16", "audio/wav"),
    "flac": ("FLAC", "PCM_16", "audio/flac"),
    "pcm": ("RAW", "PCM_16", "audio/pcm"),
}

model = None
api_key = None
port = 8880
lock = threading.Lock()     # generate() swaps the model's voice conditioning: one request at a time
voice_conds = {}            # voice name -> prepared Conditionals
default_conds = None


def load_model(checkpoint: str):
    global model, default_conds
    print(f"Loading Chatterbox Nepali on {DEVICE}...")
    wrapper = ChatterboxMultilingualTTS.from_pretrained(DEVICE)
    ckpt = Path(checkpoint)
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt
    if ckpt.exists():
        print(f"Loading fine-tuned weights from {ckpt}")
        if ckpt.suffix == ".safetensors":
            from safetensors.torch import load_file
            state = load_file(str(ckpt), device="cpu")
        else:
            state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        cleaned = {k.replace("patched_model.", "").replace("model.", ""): v for k, v in state.items()}
        wrapper.t3.load_state_dict(cleaned, strict=False)
    else:
        print(f"WARNING: {ckpt} not found, using the base multilingual weights.")
    wrapper.t3.to(DEVICE).eval()
    model = wrapper
    default_conds = model.conds


def voice_files() -> dict:
    found = {}
    for folder in (ROOT / "samples", ROOT / "voices"):   # voices/ wins on a name clash
        if folder.is_dir():
            for f in folder.glob("*.wav"):
                found[f.stem] = f
    return found


def conds_for(voice: str):
    """Conditioning for a voice: the built-in one, or a reference WAV (prepared once, then cached)."""
    name = (voice or "default").strip()
    files = voice_files()
    if name not in files:
        # OpenAI voice names ("alloy", "coral"...) and anything unknown get the built-in voice.
        return default_conds
    if name not in voice_conds:
        model.prepare_conditionals(str(files[name]), exaggeration=0.5)
        voice_conds[name] = model.conds
    return voice_conds[name]


def split_text(text: str) -> list:
    """Sentences (Devanagari danda । included), packed into pieces of up to CHUNK_CHARS."""
    sentences = [s.strip() for s in re.split(r"(?<=[।॥.!?])\s+|\n+", text) if s.strip()]
    pieces, current = [], ""
    for s in sentences:
        while len(s) > CHUNK_CHARS:                       # one very long sentence: cut at a space
            cut = s.rfind(" ", 0, CHUNK_CHARS)
            cut = cut if cut > 0 else CHUNK_CHARS
            if current:
                pieces.append(current)
                current = ""
            pieces.append(s[:cut].strip())
            s = s[cut:].strip()
        if current and len(current) + 1 + len(s) > CHUNK_CHARS:
            pieces.append(current)
            current = s
        else:
            current = f"{current} {s}".strip()
    if current:
        pieces.append(current)
    return pieces


def synthesize(text: str, voice: str) -> np.ndarray:
    # Digits become Nepali words first (२५० -> दुई सय पचास, 9:30 -> नौ बजेर तीस मिनेट):
    # the model reads digits poorly.
    text = normalize_nepali(text)
    with lock, torch.inference_mode():
        model.conds = conds_for(voice)
        gap = np.zeros(int(model.sr * GAP_SECONDS), dtype=np.float32)
        parts = []
        for piece in split_text(text):
            wav = model.generate(text=piece, language_id="ne", exaggeration=0.5,
                                 temperature=0.8, top_p=0.95, repetition_penalty=1.2)
            parts.extend([wav.squeeze(0).cpu().numpy().astype(np.float32), gap])
        return np.concatenate(parts[:-1]) if parts else np.zeros(0, dtype=np.float32)


def encode(audio: np.ndarray, fmt: str) -> bytes:
    container, subtype, _ = FORMATS[fmt]
    buf = io.BytesIO()
    sf.write(buf, audio, model.sr, format=container, subtype=subtype)
    return buf.getvalue()


class SpeechRequest(BaseModel):
    input: str = Field(..., min_length=1)
    model: str = "chatterbox-nepali"
    voice: str = "default"
    response_format: str = "mp3"
    speed: float = 1.0          # accepted for compatibility, not used
    instructions: str | None = None


app = FastAPI(title="Chatterbox Nepali — OpenAI-compatible TTS")


def check_key(authorization: str | None):
    if api_key and authorization != f"Bearer {api_key}":
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


@app.get("/", response_class=HTMLResponse)
def home():
    """A small page to check the server in a browser and hear a sample."""
    voice_options = "".join(f"<option>{v}</option>" for v in ["default", *sorted(voice_files())])
    return f"""<!doctype html><meta charset="utf-8"><title>Chatterbox Nepali TTS</title>
<body style="font-family:system-ui;max-width:640px;margin:40px auto;padding:0 16px">
<h2>Chatterbox Nepali — speech server</h2>
<p>Running on <b>{DEVICE}</b>. This is an API for apps (OpenAI-compatible): base URL
<code>http://127.0.0.1:{{port}}/v1</code> (from a Docker container on this machine use <code>http://host.docker.internal:{{port}}/v1</code>).</p>
<p><a href="/health">/health</a> · <a href="/v1/audio/voices">/v1/audio/voices</a> · <a href="/docs">/docs</a></p>
<textarea id="t" rows="3" style="width:100%">नमस्ते, म तपाईंलाई कसरी सहयोग गर्न सक्छु?</textarea>
<p><select id="v">{voice_options}</select> <button id="b">Speak</button> <span id="s"></span></p>
<audio id="a" controls style="width:100%"></audio>
<script>
document.getElementById('b').onclick = async () => {{
  const s = document.getElementById('s'); s.textContent = 'Generating…'; const t0 = Date.now();
  const r = await fetch('/v1/audio/speech', {{method: 'POST', headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{input: document.getElementById('t').value, voice: document.getElementById('v').value, response_format: 'mp3'}})}});
  if (!r.ok) {{ s.textContent = 'Error ' + r.status + ': ' + await r.text(); return; }}
  const a = document.getElementById('a'); a.src = URL.createObjectURL(await r.blob()); a.play();
  s.textContent = 'Done in ' + ((Date.now() - t0) / 1000).toFixed(1) + 's';
}};
</script></body>""".replace("{port}", str(port))


@app.get("/health")
def health():
    return {"ok": model is not None, "device": DEVICE, "sample_rate": getattr(model, "sr", None)}


@app.get("/v1/models")
def models(authorization: str | None = Header(None)):
    check_key(authorization)
    return {"object": "list", "data": [{"id": "chatterbox-nepali", "object": "model", "owned_by": "local"}]}


@app.get("/v1/audio/voices")
def voices(authorization: str | None = Header(None)):
    check_key(authorization)
    return {"voices": ["default", *sorted(voice_files())]}


@app.post("/v1/audio/speech")
def speech(req: SpeechRequest, authorization: str | None = Header(None)):
    check_key(authorization)
    fmt = req.response_format.lower()
    if fmt not in FORMATS:
        raise HTTPException(status_code=400, detail=f"response_format must be one of {', '.join(FORMATS)}.")
    text = req.input.strip()
    if len(text) > MAX_INPUT_CHARS:
        raise HTTPException(status_code=400, detail=f"input is longer than {MAX_INPUT_CHARS} characters.")

    started = time.time()
    try:
        audio = synthesize(text, req.voice)
        body = encode(audio, fmt)
    except Exception as e:  # report, don't crash the server
        print(f"Generation failed: {e}")
        return JSONResponse({"error": {"message": f"Generation failed: {e}"}}, status_code=500)

    seconds = len(audio) / model.sr if model.sr else 0
    print(f"{len(text)} chars -> {seconds:.1f}s of audio ({fmt}, voice={req.voice}) in {time.time() - started:.1f}s")
    return Response(content=body, media_type=FORMATS[fmt][2])


def main():
    global api_key, port
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=os.getenv("CHATTERBOX_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.getenv("CHATTERBOX_PORT", "8880")))
    p.add_argument("--checkpoint", default=os.getenv("CHATTERBOX_CKPT", "t3_mtl_nepali_final.safetensors"))
    p.add_argument("--api-key", default=os.getenv("CHATTERBOX_API_KEY"))
    args = p.parse_args()
    api_key = args.api_key or None
    port = args.port
    load_model(args.checkpoint)
    print(f"Ready: http://{args.host}:{args.port}/v1  (POST /audio/speech)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
