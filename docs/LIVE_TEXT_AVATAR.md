# Text-driven live avatar web application

This integration adds a browser UI and a single-session text API around Avatar Mini.
It reuses the existing model loader, NVFP4 cache, backbone requests and causal LightVAE
decoder. It does not change model architecture, checkpoints, quantization or kernels.

## Architecture

- Browser: text input, conversation log, audio playback and MJPEG video.
- FastAPI: one active session, one in-flight turn, history and WebSocket events.
- LLM: OpenAI-compatible `/v1/chat/completions`.
- TTS: configurable HTTP endpoint returning WAV bytes or JSON with `audio_url` /
  `audio_base64`.
- Vidu adapter: emits JPEG frames after each causal LightVAE decode chunk.
- WebSocket carries text/status/progress; multipart MJPEG carries video; WAV carries audio.

A message is a turn inside the current session. Microphone, ARS, ASR, VAD and speech
recognition are not used.

## Environment

Use the same Python environment that already runs this repository's Torch/CUDA/Vidu
inference. Do not replace its Torch, CUDA, model weights or quantization cache.

Required: `VIDU_S3_ROOT`, `VIDU_MODEL_ROOT`, `VIDU_QUANT_CACHE`, `AVATAR_IMAGE`,
`LLM_MODEL`, `TTS_URL`. Defaults for workspace/model/cache follow the existing
`vidu-s3-workspace` layout. Optional: `LLM_BASE_URL` (default
`http://127.0.0.1:8000/v1`), `LLM_API_KEY`, `TTS_API_KEY`, `TTS_VOICE`,
`LLM_SYSTEM_PROMPT`, `AVATAR_RESOLUTION=384`, `AVATAR_QUANT_BACKEND=nvfp4`,
`AVATAR_PROMPT`.

The TTS endpoint receives JSON `{text, voice, format, sample_rate}`; it returns WAV
bytes or JSON containing `audio_url` / `audio_base64`.

## Run

```bash
export VIDU_S3_ROOT=/path/to/vidu-s3-workspace/Vidu-S3
export VIDU_MODEL_ROOT=/path/to/vidu-s3-workspace/models
export VIDU_QUANT_CACHE=/path/to/vidu-s3-workspace/quant_cache
export AVATAR_IMAGE=/path/to/portrait.png
export LLM_BASE_URL=http://127.0.0.1:8000/v1
export LLM_MODEL=your-model
export TTS_URL=http://127.0.0.1:9000/tts
bash apps/web/run.sh
```

Open `http://<server>:8080`.

## API

- `POST /api/session`: create the only active session (409 if occupied).
- `POST /api/session/{id}/message`: submit text; creates a turn, not a session.
- `WS /api/session/{id}/ws`: text, status, audio-ready, progress, completion and error.
- `GET /api/session/{id}/stream.mjpg`: incremental JPEG frames.
- `GET /api/session/{id}/audio`: synthesized WAV.
- `DELETE /api/session/{id}`: stop worker and close session.
- `GET /api/health`: health check.

## Streaming path and current constraints

The batch CLI remains unchanged. `stream_avatar.py` is an independent adapter that
calls the existing Python pipeline functions, then feeds each generated backbone
latent chunk immediately into the causal LightVAE decoder. Each decoded chunk is
converted to RGB JPEG frames as soon as it is ready; later chunks continue generating
while the browser receives earlier frames.

The first implementation targets the single-GPU low-latency path: 384 NVFP4, no
Refiner. It initializes the LightVAE alongside the backbone; validate peak VRAM on the
deployment GPU before production. The worker currently reloads model objects each
turn. TTS audio duration is rounded to the Vidu half-second grid; deployments should
align TTS duration and video duration exactly and define trimming/padding policy.
Secure the API behind authentication and HTTPS before exposing it publicly.
