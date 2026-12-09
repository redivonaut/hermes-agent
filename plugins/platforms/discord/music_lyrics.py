from __future__ import annotations

"""Pure synced-lyrics parsers for the Discord music player.

LRC (LRCLIB syncedLyrics) and WebVTT caption parsing plus the synced
window lookup -- dependency-free (re/bisect only), split out of
music_player.py to keep that file under the line cap. music_player
imports the pieces it needs; tests import this module directly.
"""

import re
from bisect import bisect_right
from typing import Optional

def _parse_vtt_text(text: str) -> str:
    """Plain lines from a WebVTT subtitle body (rolling auto-captions merged)."""
    out: list[str] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line == "WEBVTT" or "-->" in line:
            continue
        if line.startswith(("Kind:", "Language:")):
            continue  # YouTube auto-caption header cues
        line = re.sub(r"<[^>]+>", "", line).strip()
        if not line:
            continue
        if out and line == out[-1]:
            continue
        if out and line.startswith(out[-1]) and len(out[-1]) >= 4:
            out[-1] = line
            continue
        out.append(line)
    return "\n".join(out)


def _strip_synced_timestamps(text: str) -> str:
    """Strip LRC/VTT timing tags from synced lyrics, keeping the words."""
    cleaned = re.sub(r"\[[^\]]*\]", "", text or "")
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    lines = [" ".join(line.split()) for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line)


_LRC_TIMESTAMP = re.compile(r"\[(\d+):(\d{1,2})(?:[.:](\d{1,3}))?\]")
_VTT_TIMING = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.:](\d{3})\s*-->")


def parse_synced_lyrics(text: str) -> list[tuple[float, str]]:
    """Timed (seconds, line) pairs from LRCLIB syncedLyrics (LRC format).

    A line may carry several timestamps (repeated passages); empty bodies
    are instrumental breaks and render as ♪."""
    out: list[tuple[float, str]] = []
    for raw in (text or "").splitlines():
        stamps = list(_LRC_TIMESTAMP.finditer(raw))
        if not stamps:
            continue
        body = re.sub(r"<[^>]+>", "", _LRC_TIMESTAMP.sub("", raw))
        body = " ".join(body.split()) or "♪"
        for stamp in stamps:
            fraction = stamp.group(3) or ""
            at = int(stamp.group(1)) * 60 + int(stamp.group(2))
            if fraction:
                at += int(fraction) / (10 ** len(fraction))
            out.append((float(at), body))
    out.sort(key=lambda item: item[0])
    deduped: list[tuple[float, str]] = []
    for item in out:
        if deduped and deduped[-1] == item:
            continue
        deduped.append(item)
    return deduped


def parse_vtt_timed(text: str) -> list[tuple[float, str]]:
    """Timed (seconds, line) pairs from a WebVTT caption body.

    Rolling auto-captions repeat the previous cue's words inside the next
    cue; a cue that extends the previous line replaces it in place so the
    synced window shows the full current phrase, not fragments."""
    out: list[tuple[float, str]] = []
    pending_at: Optional[float] = None
    pending: list[str] = []

    def flush() -> None:
        nonlocal pending_at, pending
        body = re.sub(r"<[^>]+>", "", " ".join(" ".join(pending).split())).strip()
        at, pending, pending_at = pending_at, [], None
        if at is None or not body or (out and body == out[-1][1]):
            return
        if out and body.startswith(out[-1][1]) and len(out[-1][1]) >= 4:
            out[-1] = (out[-1][0], body)
            return
        out.append((at, body))

    for raw in (text or "").splitlines():
        line = raw.strip()
        match = _VTT_TIMING.search(line) if "-->" in line else None
        if match:
            flush()
            pending_at = (int(match.group(1) or 0) * 3600 + int(match.group(2)) * 60
                          + int(match.group(3)) + int(match.group(4)) / 1000.0)
        elif not line or line == "WEBVTT" or line.startswith(("Kind:", "Language:")):
            flush()
        elif pending_at is not None:
            pending.append(line)
    flush()
    return out[:400]


def synced_lyric_window(lines: list[tuple[float, str]], position: float, *,
                        before: int = 2, after: int = 4) -> list[tuple[str, bool]]:
    """(text, is_current) window around the lyric line active at position."""
    return _synced_window(lines, [at for at, _ in lines], position,
                          before=before, after=after)


def _synced_window(lines: list[tuple[float, str]], times: list[float], position: float, *,
                   before: int = 2, after: int = 4) -> list[tuple[str, bool]]:
    """synced_lyric_window with precomputed timestamps (the player's cache)."""
    if not lines:
        return []
    index = bisect_right(times, float(position or 0.0)) - 1
    if index < 0:
        return [(text, False) for _, text in lines[: before + after + 1]]
    start = max(0, index - before)
    return [(text, offset == index)
            for offset, (_, text) in enumerate(lines[start: index + after + 1], start)]
