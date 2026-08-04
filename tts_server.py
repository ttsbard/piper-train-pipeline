#!/usr/bin/env python3
"""Tiny local HTTP server for the cloned Piper voice."""

from __future__ import annotations

import argparse
import io
import json
import logging
import wave
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from piper import PiperVoice


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "ru_RU-irina-medium-cloned.onnx"
CONFIG = ROOT / "ru_RU-irina-medium-cloned.onnx.json"
MAX_TEXT_LENGTH = 2_000


def synthesize_wav(voice: PiperVoice, text: str) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    return output.getvalue()


class Handler(BaseHTTPRequestHandler):
    voice: PiperVoice

    def do_GET(self) -> None:  # noqa: N802
        if self.path != "/":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        page = """<!doctype html>
<html lang="ru">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Irina TTS</title>
<style>
 body{font:16px system-ui,sans-serif;max-width:720px;margin:40px auto;padding:0 16px}
 textarea{width:100%;box-sizing:border-box;font:inherit;padding:12px}
 button{font:inherit;padding:10px 18px;margin-top:10px;cursor:pointer}
 #status{margin-left:12px;color:#666}
</style>
<h1>Озвучка текста</h1>
<form id="form"><textarea id="text" rows="5" autofocus
 placeholder="Введите текст…"></textarea><br><button>Воспроизвести</button>
<span id="status"></span></form>
<script>
const form=document.querySelector('#form'), text=document.querySelector('#text');
const status=document.querySelector('#status');
form.addEventListener('submit', async e => {
  e.preventDefault(); const value=text.value.trim(); if(!value)return;
  status.textContent='Генерация…';
  try {
    const r=await fetch('/synthesize',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:value})});
    if(!r.ok) throw new Error(await r.text());
    const audio=new Audio(URL.createObjectURL(await r.blob()));
    audio.onended=()=>URL.revokeObjectURL(audio.src); await audio.play(); status.textContent='';
  } catch(err) { status.textContent='Ошибка: '+err.message; }
});
</script>
"""
        body = page.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/synthesize":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 64_000:
                raise ValueError("request is too large")
            payload = json.loads(self.rfile.read(length))
            text = payload.get("text") if isinstance(payload, dict) else None
            if not isinstance(text, str) or not text.strip():
                raise ValueError("JSON must contain non-empty string field 'text'")
            text = text.strip()
            if len(text) > MAX_TEXT_LENGTH:
                raise ValueError(f"text is limited to {MAX_TEXT_LENGTH} characters")
            audio = synthesize_wav(self.voice, text)
        except (ValueError, json.JSONDecodeError) as exc:
            self.send_error(HTTPStatus.BAD_REQUEST, str(exc))
            return
        except Exception:
            logging.exception("TTS synthesis failed")
            self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, "synthesis failed")
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(audio)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(audio)

    def log_message(self, fmt: str, *args: object) -> None:
        logging.info("%s - %s", self.address_string(), fmt % args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8020)
    args = parser.parse_args()

    if not MODEL.is_file():
        raise SystemExit(f"Model not found: {MODEL}")
    if not CONFIG.is_file():
        raise SystemExit(f"Model config not found: {CONFIG}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.info("Loading %s", MODEL.name)
    Handler.voice = PiperVoice.load(MODEL, CONFIG)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    logging.info("Listening on http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
