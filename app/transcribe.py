#!/usr/bin/env python3
"""Real-time microphone transcription using Mistral's Voxtral API."""

import asyncio
import os
import signal
import sys
import re
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from mistralai import Mistral
from mistralai.models import (
    AudioFormat,
    RealtimeTranscriptionError,
    TranscriptionStreamTextDelta,
)

SAMPLE_RATE = 16000
CHUNK_DURATION_MS = 100
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)
ENV_FILE = Path(__file__).parent.parent / ".env"
CHUNK_OUT = 20
PAUSE_S = 0.2
DEBUG = "--debug" in sys.argv
SUBS = {
    "느그반": ["느그만"],
    "느그반은": ["느그바는"],
    "우리반": ["우리 반"],
    "옆반": ["옆 반"],
    "쵸로키": ["초록키", "초록기", "초록이", "초록히", "쵸로퀸"],
    "데스해머": ["데세모", "대세마", "대세머", "대세모", "데세이머", "데세머", "데스에머", "데세먼"],
    "데스해머의": ["데스쌤의"],
    "데스해머는": ["데세먼은"],
    "비소야": ["미소야"],
    "비소": ["피소"],
    "이덕수": ["이덕스"],
    "할아바이": ["알아봐이", "할아버지", "할아버이"],
    "혜지는": ["혜진은"],
    "독고혜지": ["돋보야지", "독고해야지", "돋보해야지", "웃고해야지", "독거혜지", "독거해지"],
    "독고": ["도코", "덕호", "돋구", "독구", "독호"],
    "혜지": ["해지", "혜진", "예지", "예지"],
    "닌닌": ["닉인", "닌린", "닌님", "닌니", "닌 닌"],
    "닌닌은": ["닌니는", "닌 닌은", "닌 닌 은"],
    "세용": ["세영", "새용", "세웅"],
    "짱짱세용": ["짱짱세요"],
    "미미짱짱세용": [
        "미미 짱짱 세용",
        "미미 짱짱새용",
        "님이 짱짱세용",
        "님이 짱짱 세용",
    ],
    "빌런수첩": ["빌런 수첩"],
    "단답": ["단담"],
    "단답벌레": ["단답 벌레", "단다벌레"],
    "벌레": ["불래"],
    "수셈이": ["수세미"],
    "비즈니스킴": ["비즈니스 김", "비즈니스 킴"],
    "혜지랑": ["혜진이랑"],
}
FLAT_SUBS = {v: k for k, vs in SUBS.items() for v in vs}
SUB_KEYS = sorted(FLAT_SUBS, key=len, reverse=True)
MAX_KEY_LEN = max(map(len, FLAT_SUBS)) if FLAT_SUBS else 0
SUB_RE = re.compile("|".join(map(re.escape, SUB_KEYS))) if SUB_KEYS else re.compile("$^")


async def test_api_key(api_key: str) -> bool:
    """Test API key by connecting to the realtime transcription endpoint."""
    client = Mistral(api_key=api_key)
    audio_format = AudioFormat(encoding="pcm_s16le", sample_rate=SAMPLE_RATE)

    async def empty_audio() -> AsyncIterator[bytes]:
        yield b"\x00" * 3200  # Single silent frame
        return

    try:
        async for event in client.audio.realtime.transcribe_stream(
            audio_stream=empty_audio(),
            model="voxtral-mini-transcribe-realtime-2602",
            audio_format=audio_format,
        ):
            pass
        return True
    except Exception:
        return False


def prompt_for_api_key() -> str:
    """Prompt user for their Mistral API key."""
    print("Get your API key at: https://console.mistral.ai/")
    return input("Enter your Mistral API key: ").strip()


async def iter_microphone(sample_rate: int) -> AsyncIterator[bytes]:
    """Yield PCM chunks from microphone using sounddevice."""
    loop = asyncio.get_event_loop()
    queue: asyncio.Queue[bytes | None] = asyncio.Queue()

    def audio_callback(indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            print(f"Audio status: {status}", file=sys.stderr)
        pcm_bytes = (indata * 32767).astype(np.int16).tobytes()
        loop.call_soon_threadsafe(queue.put_nowait, pcm_bytes)

    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype=np.float32,
        blocksize=CHUNK_SAMPLES,
        callback=audio_callback,
    ):
        while True:
            chunk = await queue.get()
            if chunk is None:
                break
            yield chunk


def format_subs(text: str) -> str:
    def repl(m: re.Match[str]) -> str:
        s = m.group(0)
        t = FLAT_SUBS[s]
        return f"({s}){t}" if DEBUG else t

    return SUB_RE.sub(repl, text)


async def main() -> None:
    load_dotenv()

    api_key = os.environ.get("MISTRAL_API_KEY")
    if not api_key:
        api_key = prompt_for_api_key()
        if not api_key:
            print("Error: No API key provided", file=sys.stderr)
            sys.exit(1)

        print("Testing API key...", file=sys.stderr)
        if not await test_api_key(api_key):
            print("Error: Invalid API key", file=sys.stderr)
            sys.exit(1)

        ENV_FILE.write_text(f"MISTRAL_API_KEY={api_key}\n")
        print(f"Looks good. I stored it in .env\n", file=sys.stderr)

    client = Mistral(api_key=api_key)
    audio_format = AudioFormat(encoding="pcm_s16le", sample_rate=SAMPLE_RATE)

    print("Listening... (Ctrl+C to stop)", file=sys.stderr)

    queue: asyncio.Queue[str | None] = asyncio.Queue()

    try:
        async def stream_deltas() -> None:
            try:
                async for event in client.audio.realtime.transcribe_stream(
                    audio_stream=iter_microphone(SAMPLE_RATE),
                    model="voxtral-mini-transcribe-realtime-2602",
                    audio_format=audio_format,
                ):
                    if isinstance(event, TranscriptionStreamTextDelta):
                        await queue.put(event.text)
                    elif isinstance(event, RealtimeTranscriptionError):
                        print(f"\nError: {event}", file=sys.stderr)
            except asyncio.CancelledError:
                pass
            finally:
                await queue.put(None)

        async def consume() -> None:
            buffer = ""
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=PAUSE_S)
                except asyncio.TimeoutError:
                    if buffer:
                        print(format_subs(buffer), end="", flush=True)
                        buffer = ""
                    continue
                if item is None:
                    if buffer:
                        print(format_subs(buffer), end="", flush=True)
                    break
                buffer += item
                if len(buffer) > MAX_KEY_LEN + CHUNK_OUT:
                    out, buffer = buffer[:-MAX_KEY_LEN], buffer[-MAX_KEY_LEN:]
                    print(format_subs(out), end="", flush=True)

        task = asyncio.create_task(stream_deltas())
        try:
            await consume()
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
    except asyncio.CancelledError:
        pass


def signal_handler(sig, frame) -> None:
    print("\nStopping...", file=sys.stderr)
    sys.exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)
    asyncio.run(main())
