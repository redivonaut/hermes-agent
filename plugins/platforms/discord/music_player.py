from __future__ import annotations

"""Per-guild music playback for the Discord adapter.

Owns everything between a music link/search and the adapter's ``VoiceMixer``
music child: link validation, yt-dlp stream resolution (in a worker thread),
the ffmpeg producer decoding to 48 kHz stereo PCM, and the queue/supervisor
that advances tracks. The adapter is duck-typed (``_voice_mixers`` dict plus
the voice-timeout hooks) so this module stays importable without a live
gateway. YouTube, SoundCloud, Bandcamp, Spotify (track/episode mapped to the
top YouTube match; album/playlist entries likewise), and direct media-file
links are accepted, plus search queries (resolved to YouTube matches) — no
local files from chat. When constructed with ``state_path``, the queue,
volume, loop mode, autoplay/preset settings, and listening stats persist to
that JSON file so they survive gateway restarts. An optional ``cache_dir``
enables the download cache: played tracks are fetched in the background and
replayed from disk (with measured, linear loudnorm applied), and the next
track's stream is prefetched during the current one to close the gap between
tracks.
"""

import asyncio
import contextlib
import hashlib
import ipaddress
import json
import logging
import random
import re
import shutil
import subprocess
import time
import urllib.request
from bisect import bisect_right
from pathlib import Path
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Optional
from urllib.parse import parse_qs, quote, urlencode, urlparse

logger = logging.getLogger(__name__)

MAX_QUEUE = 50
MAX_PLAYLIST_TRACKS = 25
_YOUTUBE_HOSTS = {
    "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
    "youtu.be", "youtube-nocookie.com", "www.youtube-nocookie.com",
}
LOOP_MODES = ("off", "track", "queue")
_LOOP_ALIASES = {
    "off": "off", "none": "off", "false": "off", "0": "off",
    "track": "track", "single": "track", "one": "track", "1": "track",
    "queue": "queue", "all": "queue", "2": "queue",
}
# Normalize YouTube's wildly varying loudness to one target (-16 LUFS, -1.5 dBTP).
LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"
# Audio presets: filter chains applied after (or, for night mode, before) the
# loudness normalization. "off" is the plain loudnorm chain above.
AUDIO_PRESETS = {
    "off": LOUDNORM_FILTER,
    "bass": LOUDNORM_FILTER + ",bass=g=10:f=80:w=0.5,treble=g=-3:f=9000",
    "night": "dynaudnorm=f=250:g=15:p=0.9:m=20:s=1.0,loudnorm=I=-20:TP=-2.0:LRA=8",
    "vocal": (LOUDNORM_FILTER
              + ",equalizer=f=300:width_type=o:width=1.2:g=-3"
              + ",equalizer=f=2500:width_type=o:width=1.5:g=4"
              + ",equalizer=f=6000:width_type=o:width=2:g=2"),
    # Gentler normalization for fidelity: wide loudness range, more headroom.
    "studio": "loudnorm=I=-16:TP=-2.0:LRA=18",
}
_PRESET_ALIASES = {
    "normal": "off", "default": "off", "none": "off", "flat": "off",
    "boost": "bass", "bassboost": "bass", "bass-boost": "bass",
    "quiet": "night", "nightmode": "night", "night-mode": "night",
    "voice": "vocal", "speech": "vocal",
    "hifi": "studio", "hi-fi": "studio", "reference": "studio", "ref": "studio",
}
AUTOPLAY_BATCH = 5
AUTOPLAY_MAX_FAILURES = 2
_PROGRESS_TICK_SECONDS = 20.0
CACHE_MAX_BYTES = 300 * 1024 * 1024
CACHE_MAX_FILES = 150
CACHE_MAX_TRACK_SECONDS = 3600
_STREAM_CACHE_MAX = 8
_SOUNDCLOUD_HOSTS = {"soundcloud.com", "www.soundcloud.com",
                     "m.soundcloud.com", "on.soundcloud.com"}
_SPOTIFY_HOSTS = {"open.spotify.com"}
_MEDIA_SUFFIXES = {".mp3", ".m4a", ".ogg", ".oga", ".wav", ".flac", ".aac",
                   ".opus", ".webm", ".mp4", ".m4v", ".mov", ".mkv"}


class MusicPlaybackError(Exception):
    """Expected playback failure; ``code`` is a stable token the gateway maps to a reply."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Track:
    title: str
    url: str
    duration: Optional[float] = None
    requested_by: Optional[str] = None
    uploader: Optional[str] = None
    source: Optional[str] = None
    autoplay: bool = False
    thumbnail: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {"title": self.title, "url": self.url, "duration": self.duration,
                "requested_by": self.requested_by, "uploader": self.uploader,
                "source": self.source, "autoplay": self.autoplay,
                "thumbnail": self.thumbnail}

    @classmethod
    def from_state(cls, data: Any):
        """Rebuild a track from a persisted dict; None when unusable."""
        if not isinstance(data, dict):
            return None
        url = data.get("url")
        if not isinstance(url, str) or not url.strip():
            return None
        duration = data.get("duration")
        return cls(
            title=str(data.get("title") or "Unknown title"),
            url=url.strip(),
            duration=float(duration) if isinstance(duration, (int, float)) else None,
            requested_by=str(data["requested_by"]) if data.get("requested_by") else None,
            uploader=str(data["uploader"]) if data.get("uploader") else None,
            source=str(data["source"]) if data.get("source") else None,
            autoplay=bool(data.get("autoplay")),
            thumbnail=str(data["thumbnail"]) if data.get("thumbnail") else None,
        )


def _youtube_video_id(host: str, path: str, query: dict[str, list[str]]) -> str:
    if host == "youtu.be":
        return path.strip("/").split("/")[0]
    if path.startswith("/watch"):
        return query.get("v", [""])[0]
    if path.startswith(("/shorts/", "/live/", "/embed/", "/clip/")):
        parts = path.split("/")
        return parts[2] if len(parts) > 2 else ""
    return ""


def _blocked_media_host(host: str) -> bool:
    """Loopback/link-local/unspecified hosts (incl. the cloud metadata
    address) are never legitimate music sources; RFC1918 LAN hosts stay
    allowed so self-hosted files on the home network still play."""
    if host in ("localhost",) or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast


def normalize_media_url(raw: str) -> tuple[str, bool]:
    """Validate a user-supplied link; return ``(normalized_url, is_playlist)``.

    Supported: YouTube (a watch URL carrying ``list=`` still reduces to the
    single video), SoundCloud tracks/sets, Bandcamp track/album pages,
    Spotify track/episode/album/playlist (mapped to YouTube matches at
    extraction time), and direct media-file URLs. Raises
    :class:`MusicPlaybackError` (``unsupported_url`` / ``bad_url``).
    """
    text = (raw or "").strip().strip("<>").split()[0] if (raw or "").strip() else ""
    if not text:
        raise MusicPlaybackError("bad_url")
    if "://" not in text:
        text = "https://" + text
    parsed = urlparse(text)
    if parsed.scheme not in ("http", "https"):
        raise MusicPlaybackError("bad_url")
    if parsed.username or parsed.password:
        raise MusicPlaybackError("bad_url")
    host = (parsed.hostname or "").lower()
    if not host:
        raise MusicPlaybackError("bad_url")
    if _blocked_media_host(host):
        raise MusicPlaybackError("unsupported_url")
    path = parsed.path or ""
    query = parse_qs(parsed.query)
    if host in _YOUTUBE_HOSTS:
        video_id = _youtube_video_id(host, path, query)
        if video_id:
            return f"https://www.youtube.com/watch?v={quote(video_id, safe='-_')}", False
        playlist_id = query.get("list", [""])[0]
        if playlist_id or path.startswith("/playlist"):
            if not playlist_id:
                raise MusicPlaybackError("bad_url")
            return f"https://www.youtube.com/playlist?list={quote(playlist_id, safe='-_')}", True
        raise MusicPlaybackError("bad_url")
    if host in _SPOTIFY_HOSTS:
        parts = [p for p in path.split("/") if p]
        if parts and parts[0].startswith("intl-"):
            parts = parts[1:]
        if len(parts) >= 2 and parts[0] in ("track", "episode"):
            return f"https://open.spotify.com/{parts[0]}/{parts[1]}", False
        if len(parts) >= 2 and parts[0] in ("album", "playlist"):
            return f"https://open.spotify.com/{parts[0]}/{parts[1]}", True
        raise MusicPlaybackError("bad_url")
    if not path.strip("/"):
        raise MusicPlaybackError("unsupported_url")
    lowered = path.lower()
    if host in _SOUNDCLOUD_HOSTS:
        return f"https://{host}{path}", "/sets/" in lowered
    if host == "bandcamp.com" or host.endswith(".bandcamp.com"):
        return f"https://{host}{path}", "/album/" in lowered
    if any(lowered.endswith(ext) for ext in _MEDIA_SUFFIXES):
        rebuilt = f"{parsed.scheme}://{parsed.netloc}{path}"
        if parsed.query:
            rebuilt += f"?{parsed.query}"
        return rebuilt, False
    raise MusicPlaybackError("unsupported_url")


def normalize_youtube_url(raw: str) -> tuple[str, bool]:
    """Back-compat alias: validates any supported music link (see
    :func:`normalize_media_url`)."""
    return normalize_media_url(raw)


def _import_ytdlp():
    try:
        import yt_dlp
        return yt_dlp
    except ImportError:
        pass
    try:
        from pm import ensure_import
        ensure_import("discord")
        import yt_dlp
        return yt_dlp
    except Exception as e:
        raise MusicPlaybackError("yt_dlp_missing") from e


def _yt_opts(**extra: Any) -> dict[str, Any]:
    # Prefer the highest-bitrate Opus audio (YouTube's best); fall back to any
    # best-audio/best stream for SoundCloud/Bandcamp/direct sources.
    opts: dict[str, Any] = {"format": "bestaudio[acodec=opus]/bestaudio/best",
                            "quiet": True, "no_warnings": True,
                            "noplaylist": True, "socket_timeout": 15}
    opts.update(extra)
    return opts


def _info_thumbnail(info: dict[str, Any], url: str) -> Optional[str]:
    """Best thumbnail URL from yt-dlp info, with a YouTube i.ytimg fallback
    derived from the video id (flat playlist/search entries often omit the
    fields, but the pattern is stable)."""
    candidates: list[Any] = [info.get("thumbnail"), info.get("artwork_url")]
    thumbs = info.get("thumbnails")
    if isinstance(thumbs, list):
        scored = [(t.get("width") or 0, t.get("url")) for t in thumbs
                  if isinstance(t, dict) and t.get("url")]
        candidates.extend(url_ for _w, url_ in sorted(scored, reverse=True))
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.startswith(("http://", "https://")):
            return candidate
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host in _YOUTUBE_HOSTS:
        video_id = _youtube_video_id(host, parsed.path or "", parse_qs(parsed.query))
        if video_id:
            return f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"
    return None


def _track_from_info(info: dict[str, Any], fallback_url: str) -> Track:
    duration = info.get("duration")
    uploader = info.get("uploader") or info.get("creator") or info.get("artist")
    url = str(info.get("webpage_url") or fallback_url)
    return Track(
        title=str(info.get("title") or "Unknown title"),
        url=url,
        duration=float(duration) if isinstance(duration, (int, float)) else None,
        uploader=str(uploader) if uploader else None,
        source=str(info.get("extractor_key") or info.get("extractor") or "") or None,
        thumbnail=_info_thumbnail(info, url),
    )


def _entry_webpage(entry: dict[str, Any]) -> Optional[str]:
    """Playable page URL for a flat playlist/search entry (any source)."""
    webpage = entry.get("webpage_url")
    if webpage:
        return str(webpage)
    url = entry.get("url")
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        return url
    if entry.get("id"):
        return f"https://www.youtube.com/watch?v={entry['id']}"
    return None


def _is_spotify_url(url: str) -> bool:
    return (urlparse(url).hostname or "").lower() in _SPOTIFY_HOSTS


def _fetch_text(url: str, *, timeout: float = 20) -> str:
    request = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def _spotify_oembed(url: str) -> dict[str, Any]:
    """Spotify oEmbed metadata (title/author) for a track/episode URL."""
    raw = _fetch_text(f"https://open.spotify.com/oembed?url={quote(url, safe='')}")
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def _spotify_track_query(url: str) -> str:
    data = _spotify_oembed(url)
    title = str(data.get("title") or "").strip()
    author = str(data.get("author_name") or "").strip()
    return f"{author} {title}".strip()


def _parse_spotify_embed_tracks(html: str) -> list[tuple[str, str]]:
    """(artist, title) pairs from a Spotify embed page's ``__NEXT_DATA__``.

    The embed JSON carries a ``trackList`` whose entries expose ``title``
    and ``subtitle`` (the artist). Tolerant walker: any nested trackList
    counts, duplicates dropped in first-seen order.
    """
    match = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(1))
    except ValueError:
        return []
    pairs: list[tuple[str, str]] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            tracklist = node.get("trackList")
            if isinstance(tracklist, list):
                for item in tracklist:
                    if not isinstance(item, dict):
                        continue
                    title = str(item.get("title") or item.get("name") or "").strip()
                    artist = str(item.get("subtitle") or "").strip()
                    if not artist and isinstance(item.get("artists"), list):
                        first = item["artists"][0] if item["artists"] else {}
                        if isinstance(first, dict):
                            artist = str(first.get("name") or "").strip()
                    pair = (artist, title)
                    if title and pair not in pairs:
                        pairs.append(pair)
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for value in node:
                _walk(value)

    _walk(data)
    return pairs


def _spotify_embed_tracks(url: str) -> list[tuple[str, str]]:
    parts = [p for p in urlparse(url).path.split("/") if p]
    if len(parts) < 2:
        return []
    kind, item_id = parts[-2], parts[-1]
    html = _fetch_text(f"https://open.spotify.com/embed/{kind}/{item_id}")
    return _parse_spotify_embed_tracks(html)


def _clean_search_title(title: str) -> str:
    """Strip release-video noise ('(Official Music Video)' etc.) for searches."""
    cleaned = re.sub(
        r"[\(\[][^\)\]]*\b(official|music video|m/v|mv|audio|lyric|visualizer|hd|4k|remastered|vevo)\b[^\)\]]*[\)\]]",
        "", title or "", flags=re.IGNORECASE)
    return " ".join(cleaned.split()).strip(" -|") or (title or "").strip()


def extract_single_track(url: str) -> Track:
    """Resolve one track's metadata (runs in a worker thread; no download).

    Spotify track/episode URLs cannot be extracted by yt-dlp (DRM), so they
    map through oEmbed metadata to the top YouTube search match."""
    if _is_spotify_url(url):
        try:
            query = _spotify_track_query(url)
        except Exception as e:
            raise MusicPlaybackError("extract_failed") from e
        if not query:
            raise MusicPlaybackError("extract_failed")
        matches = search_tracks(query, limit=1)
        if not matches:
            raise MusicPlaybackError("no_results")
        return matches[0]
    ytdlp = _import_ytdlp()
    try:
        with ytdlp.YoutubeDL(_yt_opts()) as ydl:
            info = ydl.extract_info(url, download=False)
    except MusicPlaybackError:
        raise
    except Exception as e:
        raise MusicPlaybackError("extract_failed") from e
    if not isinstance(info, dict) or "title" not in info and not info.get("webpage_url"):
        raise MusicPlaybackError("extract_failed")
    return _track_from_info(info, url)


def extract_playlist_tracks(url: str, *, limit: int = MAX_PLAYLIST_TRACKS) -> list[Track]:
    """Expand a playlist/set/album link to its first ``limit`` tracks (flat
    extraction). Spotify album/playlist links map each embed-listed track to
    its top YouTube match."""
    if _is_spotify_url(url):
        try:
            pairs = _spotify_embed_tracks(url)
        except Exception as e:
            raise MusicPlaybackError("extract_failed") from e
        tracks: list[Track] = []
        failures = 0
        for artist, title in pairs[:limit]:
            try:
                matches = search_tracks(f"{artist} {title}".strip(), limit=1)
            except MusicPlaybackError:
                matches = []
            if matches:
                tracks.append(matches[0])
            else:
                failures += 1
                if failures >= 3 and not tracks:
                    break
        if not tracks:
            raise MusicPlaybackError("extract_failed")
        return tracks
    ytdlp = _import_ytdlp()
    try:
        with ytdlp.YoutubeDL(_yt_opts(noplaylist=False, extract_flat=True)) as ydl:
            info = ydl.extract_info(url, download=False)
    except MusicPlaybackError:
        raise
    except Exception as e:
        raise MusicPlaybackError("extract_failed") from e
    tracks = []
    for entry in (info or {}).get("entries") or []:
        if not isinstance(entry, dict):
            continue
        webpage = _entry_webpage(entry)
        if not webpage:
            continue
        tracks.append(_track_from_info(entry, webpage))
        if len(tracks) >= limit:
            break
    if not tracks:
        raise MusicPlaybackError("extract_failed")
    return tracks


def search_tracks(query: str, *, limit: int = 5) -> list[Track]:
    """Resolve a free-text search to the top ``limit`` YouTube matches (flat
    extraction, no download). Returns [] when nothing matches."""
    text = " ".join((query or "").split()).strip()
    if not text:
        return []
    ytdlp = _import_ytdlp()
    try:
        with ytdlp.YoutubeDL(_yt_opts(noplaylist=False, extract_flat=True)) as ydl:
            info = ydl.extract_info(f"ytsearch{max(1, int(limit))}:{text}", download=False)
    except MusicPlaybackError:
        raise
    except Exception as e:
        raise MusicPlaybackError("extract_failed") from e
    tracks: list[Track] = []
    for entry in (info or {}).get("entries") or []:
        if not isinstance(entry, dict):
            continue
        webpage = _entry_webpage(entry)
        if not webpage:
            continue
        tracks.append(_track_from_info(entry, webpage))
        if len(tracks) >= max(1, int(limit)):
            break
    return tracks


def related_tracks(seed: Track, exclude_urls: Any = None, *, limit: int = AUTOPLAY_BATCH) -> list[Track]:
    """Radio/autoplay candidates seeded by ``seed`` (runs in a worker thread).

    YouTube seeds ride the video's own RD mix playlist; anything else (and
    mix failures) falls back to a YouTube search for similar tracks. Results
    exclude ``exclude_urls``/the seed, drop implausibly short/long entries,
    and are flagged ``autoplay=True``."""
    exclude = set(exclude_urls or ())
    exclude.add(seed.url)
    candidates: list[Track] = []
    parsed = urlparse(seed.url)
    host = (parsed.hostname or "").lower()
    if host in _YOUTUBE_HOSTS:
        video_id = _youtube_video_id(host, parsed.path or "", parse_qs(parsed.query))
        if video_id:
            try:
                candidates = extract_playlist_tracks(
                    f"https://www.youtube.com/watch?v={video_id}&list=RD{video_id}",
                    limit=25)
            except MusicPlaybackError:
                candidates = []
    if not candidates:
        query = " ".join(part for part in (
            _clean_search_title(seed.title), seed.uploader or "", "radio") if part).strip()
        try:
            candidates = search_tracks(query, limit=max(limit * 2, 10))
        except MusicPlaybackError:
            candidates = []
    out: list[Track] = []
    seen: set[str] = set()
    for track in candidates:
        if track.url in exclude or track.url in seen:
            continue
        if track.duration is not None and (track.duration < 20 or track.duration > 7200):
            continue
        seen.add(track.url)
        out.append(replace(track, autoplay=True))
        if len(out) >= limit:
            break
    return out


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
    if not lines:
        return []
    index = bisect_right([at for at, _ in lines], float(position or 0.0)) - 1
    if index < 0:
        return [(text, False) for _, text in lines[: before + after + 1]]
    start = max(0, index - before)
    return [(text, offset == index)
            for offset, (_, text) in enumerate(lines[start: index + after + 1], start)]


def _split_artist_title(track: Track) -> tuple[Optional[str], str]:
    title = _clean_search_title(track.title)
    if " - " in title:
        artist, song = title.split(" - ", 1)
        return artist.strip() or None, song.strip()
    uploader = (track.uploader or "").strip()
    if uploader and "vevo" not in uploader.lower():
        return uploader, title
    return None, title


def _first_vtt_text(track: Track) -> Optional[str]:
    """Raw WebVTT body of the first English subtitle/caption track."""
    ytdlp = _import_ytdlp()
    with ytdlp.YoutubeDL(_yt_opts()) as ydl:
        info = ydl.extract_info(track.url, download=False)
    if not isinstance(info, dict):
        return None
    for key in ("subtitles", "automatic_captions"):
        formats_by_lang = info.get(key) or {}
        langs = sorted(formats_by_lang, key=lambda lang: (not lang.lower().startswith("en"), lang))
        for lang in langs:
            entries = formats_by_lang.get(lang) or []
            vtt = next((e for e in entries if isinstance(e, dict)
                        and e.get("ext") == "vtt" and e.get("url")), None)
            if vtt:
                return _fetch_text(str(vtt["url"]))
    return None


def _fetch_youtube_subtitles(track: Track) -> Optional[str]:
    """First English subtitle/caption track for ``track`` as plain text."""
    vtt = _first_vtt_text(track)
    return _parse_vtt_text(vtt) if vtt else None


def _fetch_youtube_subtitle_lines(track: Track) -> list[tuple[float, str]]:
    """Timed caption lines for ``track`` (panel synced-lyrics fallback)."""
    vtt = _first_vtt_text(track)
    return parse_vtt_timed(vtt) if vtt else []


def _fetch_lrclib_payload(track: Track) -> Optional[dict[str, Any]]:
    """Raw LRCLIB response (plainLyrics + syncedLyrics) for artist/title."""
    artist, title = _split_artist_title(track)
    params = {"track_name": title}
    if artist:
        params["artist_name"] = artist
    url = f"https://lrclib.net/api/get?{urlencode(params)}"
    request = urllib.request.Request(
        url, headers={"User-Agent": "HermesMusic/1.0 (private Discord music bot)"})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            data = json.loads(response.read().decode("utf-8", "replace"))
    except Exception:  # health: allow BLE001 -- lyrics are best-effort; absence is a normal result
        logger.debug("music LRCLIB lookup failed (guild track=%s)", track.url[:80])
        return None
    return data if isinstance(data, dict) else None


def _fetch_lrclib_lyrics(track: Track) -> Optional[str]:
    """LRCLIB plain/synced lyrics for the track's artist/title, if listed."""
    data = _fetch_lrclib_payload(track)
    if not isinstance(data, dict):
        return None
    plain = str(data.get("plainLyrics") or "").strip()
    if plain:
        return plain
    synced = str(data.get("syncedLyrics") or "").strip()
    return _strip_synced_timestamps(synced) or None


def fetch_lyrics(track: Track) -> Optional[str]:
    """Lyrics for ``track``: subtitles/captions first, then LRCLIB. Worker-thread."""
    for fetcher in (_fetch_youtube_subtitles, _fetch_lrclib_lyrics):
        try:
            text = fetcher(track)
        except Exception:  # health: allow BLE001 -- one bad source must not block the fallback
            logger.debug("music lyrics source failed", exc_info=True)
            text = None
        if text and text.strip():
            return text.strip()
    return None


def fetch_timed_lyrics(track: Track) -> list[tuple[float, str]]:
    """Timed lyric lines for ``track``: LRCLIB synced lyrics first
    (purpose-built karaoke lines), then timed captions. Worker-thread."""
    try:
        data = _fetch_lrclib_payload(track)
        synced = (parse_synced_lyrics(str(data.get("syncedLyrics") or ""))
                  if isinstance(data, dict) else [])
    except Exception:  # health: allow BLE001 -- timed lyrics are best-effort; caption fallback follows
        logger.debug("music timed LRCLIB lookup failed", exc_info=True)
        synced = []
    if synced:
        return synced
    try:
        return _fetch_youtube_subtitle_lines(track)
    except Exception:  # health: allow BLE001 -- timed lyrics are best-effort; absence just means no sync window
        logger.debug("music timed caption lookup failed", exc_info=True)
        return []


def cache_key_for_url(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:40]


def _cache_audio_files(cache_dir: Path) -> list[Path]:
    out: list[Path] = []
    for path in cache_dir.iterdir():
        stem = path.name.rsplit(".", 1)[0]
        if (path.is_file() and len(stem) == 40 and not path.name.endswith(".loudnorm.json")
                and all(c in "0123456789abcdef" for c in stem)):
            out.append(path)
    return out


def find_cached_track(cache_dir: Any, url: str) -> Optional[Path]:
    """Cached audio file for ``url`` under ``cache_dir``, when present."""
    if not cache_dir:
        return None
    directory = Path(cache_dir)
    if not directory.is_dir():
        return None
    key = cache_key_for_url(url)
    matches = [p for p in _cache_audio_files(directory) if p.name.startswith(key + ".")]
    if not matches:
        return None
    return max(matches, key=lambda p: p.stat().st_mtime)


def _measured_sidecar(audio_path: Path) -> Path:
    return Path(str(audio_path) + ".loudnorm.json")


def load_measured_loudnorm(audio_path: Path) -> Optional[dict[str, Any]]:
    try:
        data = json.loads(_measured_sidecar(audio_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def measure_loudnorm(audio_path: Path) -> Optional[dict[str, Any]]:
    """One ffmpeg loudnorm analysis pass over a cached file (worker thread)."""
    ffmpeg = _ffmpeg_executable()
    proc = subprocess.run(
        [ffmpeg, "-i", str(audio_path), "-vn", "-af",
         LOUDNORM_FILTER + ":print_format=json", "-f", "null", "-"],
        capture_output=True, text=True, timeout=180, check=False)
    match = re.search(r"\{.*?\"input_i\".*?\}", proc.stderr or "", re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _prune_cache(cache_dir: Path) -> None:
    """Evict oldest cached files (and their loudnorm sidecars) past the caps."""
    try:
        files = sorted(_cache_audio_files(cache_dir),
                       key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return
    total = 0
    for index, path in enumerate(files):
        try:
            total += path.stat().st_size
        except OSError:
            continue
        if index < CACHE_MAX_FILES and total <= CACHE_MAX_BYTES:
            continue
        with contextlib.suppress(OSError):
            path.unlink()
        with contextlib.suppress(OSError):
            _measured_sidecar(path).unlink()


def download_to_cache(url: str, cache_dir: Any) -> Optional[Path]:
    """Download ``url``'s best audio into the cache (worker thread), measure
    its loudness for linear replay, prune old entries. None on any failure."""
    if not cache_dir:
        return None
    directory = Path(cache_dir)
    existing = find_cached_track(directory, url)
    if existing is not None:
        return existing
    try:
        directory.mkdir(parents=True, exist_ok=True)
        key = cache_key_for_url(url)
        incoming = directory / f"incoming-{key}"
        if incoming.exists():
            shutil.rmtree(incoming, ignore_errors=True)
        incoming.mkdir(parents=True, exist_ok=True)
        ytdlp = _import_ytdlp()
        opts = _yt_opts(outtmpl=str(incoming / "audio.%(ext)s"))
        with ytdlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if isinstance(info, dict) and isinstance(info.get("entries"), list) and info["entries"]:
                info = info["entries"][0]
            prepared = Path(ydl.prepare_filename(info)) if isinstance(info, dict) else None
        if prepared is None or not prepared.is_file():
            shutil.rmtree(incoming, ignore_errors=True)
            return None
        final = directory / f"{key}{prepared.suffix}"
        shutil.move(str(prepared), str(final))
        shutil.rmtree(incoming, ignore_errors=True)
    except Exception:  # health: allow BLE001 -- cache download is background polish; streaming already covers this play
        logger.debug("music cache download failed", exc_info=True)
        return None
    try:
        measured = measure_loudnorm(final)
        if measured:
            _measured_sidecar(final).write_text(
                json.dumps(measured), encoding="utf-8")
    except Exception:  # health: allow BLE001 -- measured loudnorm is an enhancement; plain loudnorm still applies
        logger.debug("music cache loudnorm measure failed", exc_info=True)
    _prune_cache(directory)
    return final


def resolve_stream_url(url: str) -> str:
    """Resolve a fresh direct audio stream URL for ffmpeg (runs in a worker thread)."""
    ytdlp = _import_ytdlp()
    try:
        with ytdlp.YoutubeDL(_yt_opts()) as ydl:
            info = ydl.extract_info(url, download=False)
    except MusicPlaybackError:
        raise
    except Exception as e:
        raise MusicPlaybackError("extract_failed") from e
    stream = (info or {}).get("url")
    if not stream:
        raise MusicPlaybackError("extract_failed")
    return str(stream)


def _ffmpeg_executable() -> str:
    try:
        from .ffmpeg_utils import resolve_ffmpeg_executable
    except ImportError:
        from ffmpeg_utils import resolve_ffmpeg_executable
    return resolve_ffmpeg_executable()


def normalize_audio_preset(name: Any) -> Optional[str]:
    """Canonical preset name for a user token ('boost', 'quiet', …), or None."""
    if name is None:
        return None
    token = str(name).strip().lower()
    if token in AUDIO_PRESETS:
        return token
    return _PRESET_ALIASES.get(token)


def audio_filter_chain(preset: str = "off", measured: Optional[dict[str, Any]] = None) -> str:
    """ffmpeg ``-af`` chain for a preset. A measured loudnorm analysis (from
    the download cache) upgrades the plain preset to linear, gain-only
    normalization — no dynamic pumping — for the default preset."""
    canonical = normalize_audio_preset(preset) or "off"
    if canonical == "off" and measured:
        needed = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
        if all(measured.get(k) not in (None, "") for k in needed):
            return ("loudnorm=I=-16:TP=-1.5:LRA=11"
                    f":measured_I={measured['input_i']}"
                    f":measured_TP={measured['input_tp']}"
                    f":measured_LRA={measured['input_lra']}"
                    f":measured_thresh={measured['input_thresh']}"
                    f":offset={measured['target_offset']}:linear=true")
    return AUDIO_PRESETS[canonical]


def build_ffmpeg_argv(ffmpeg: str, stream_url: str, *,
                      start_offset: float = 0.0, preset: str = "off",
                      measured: Optional[dict[str, Any]] = None) -> list[str]:
    """Producer argv: decode ``stream_url`` to 48 kHz stereo PCM on stdout,
    loudness-normalized so quiet and mastered-loud uploads sit at one level.
    ``start_offset`` (seconds) fast-seeks before input — the seek mechanism:
    the supervisor restarts the producer at the target position. Reconnect
    flags apply only to remote inputs (cached local files reject them)."""
    argv = [ffmpeg, "-loglevel", "error"]
    if stream_url.startswith(("http://", "https://")):
        argv += ["-reconnect", "1", "-reconnect_streamed", "1",
                 "-reconnect_delay_max", "5"]
    if start_offset and float(start_offset) > 0:
        argv += ["-ss", f"{float(start_offset):.3f}"]
    argv += ["-i", stream_url, "-vn", "-af", audio_filter_chain(preset, measured),
             "-f", "s16le", "-ar", "48000", "-ac", "2", "pipe:1"]
    return argv


class MusicPlayer:
    """Queue + supervisor for one guild; feeds the guild mixer's music child."""

    def __init__(self, adapter: Any, guild_id: int, *, volume: float = 0.9,
                 state_path: Optional[Any] = None, cache_dir: Optional[Any] = None):
        self._adapter = adapter
        self.guild_id = int(guild_id)
        self._queue: deque[Track] = deque()
        self.current: Optional[Track] = None
        self.paused = False
        self.volume = max(0.0, min(1.0, float(volume)))
        self._proc: Optional[subprocess.Popen] = None
        self._supervisor: Optional[asyncio.Task] = None
        self._advance: Optional[asyncio.Event] = None
        self._lock = asyncio.Lock()
        self._stop_requested = False
        self._skip_requested = False
        self._last_error_code: Optional[str] = None
        self.loop_mode = "off"
        self._last_skipped: Optional[dict[str, Any]] = None
        # Control-improvements state (Tier 3): playback history for
        # back/undo-skip, the position clock (base position + when that base
        # was set; frozen while paused), pending seek/back requests the
        # supervisor loop consumes, and the sleep timer.
        self._history: list[Track] = []
        self._last_user_skipped: Optional[Track] = None
        self._back_requested = False
        self._seek_target: Optional[float] = None
        self._position_base = 0.0
        self._position_since: Optional[float] = None
        self._sleep_deadline: Optional[float] = None
        self._sleep_after_track = False
        # Autoplay/radio + audio preset (persisted), listening stats
        # (persisted), background prefetch/download-cache bookkeeping.
        self.autoplay_enabled = False
        self.block_duplicates = False
        self.audio_preset = "off"
        self._stats_total = 0
        self._stats_by_url: dict[str, dict[str, Any]] = {}
        self._stats_by_requester: dict[str, int] = {}
        self._stats_recent: list[dict[str, Any]] = []
        self._recent_urls: deque[str] = deque(maxlen=100)
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._stream_cache: dict[str, str] = {}
        self._background_tasks: set[asyncio.Task] = set()
        self._prefetch_urls: set[str] = set()
        self._cache_inflight: set[str] = set()
        self._autoplay_pending: list[Track] = []
        self._autoplay_task: Optional[asyncio.Task] = None
        self._autoplay_failures = 0
        # Synced-lyrics panel mode (persisted): timed lines per track URL
        # (empty list = lookup attempted, none available), in-flight loads,
        # and the poll loop's last-notified line index/throttle.
        self.lyrics_sync_enabled = False
        self._timed_lyrics: dict[str, list[tuple[float, str]]] = {}
        self._lyrics_loads: set[str] = set()
        self._last_lyric_index = -2
        self._last_lyric_notify = 0.0
        self._last_progress_notify = 0.0
        self._state_path = Path(state_path) if state_path else None
        if self._state_path is not None:
            self._load_state()

    # -- persistence ---------------------------------------------------------

    def _load_state(self) -> None:
        """Restore queue/volume/loop from ``state_path`` when present.

        A track that was current at save time goes back to the head of the
        queue (nothing is playing until someone resumes/plays), so playback
        order survives a restart without auto-starting audio.
        """
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        queue: deque[Track] = deque()
        current = Track.from_state(data.get("current"))
        if current is not None:
            queue.append(current)
        for item in data.get("queue") or []:
            track = Track.from_state(item)
            if track is not None and len(queue) < MAX_QUEUE:
                queue.append(track)
        self._queue = queue
        volume = data.get("volume")
        if isinstance(volume, (int, float)):
            self.volume = max(0.0, min(1.0, float(volume)))
        if data.get("loop_mode") in LOOP_MODES:
            self.loop_mode = str(data["loop_mode"])
        self.autoplay_enabled = bool(data.get("autoplay_enabled"))
        self.lyrics_sync_enabled = bool(data.get("lyrics_sync_enabled"))
        self.block_duplicates = bool(data.get("block_duplicates"))
        preset = normalize_audio_preset(data.get("audio_preset"))
        if preset:
            self.audio_preset = preset
        stats = data.get("stats")
        if isinstance(stats, dict):
            total = stats.get("total_plays")
            if isinstance(total, int) and total >= 0:
                self._stats_total = total
            for url, entry in (stats.get("by_url") or {}).items():
                if isinstance(url, str) and isinstance(entry, dict):
                    count = entry.get("count")
                    self._stats_by_url[url] = {
                        "title": str(entry.get("title") or "Unknown title"),
                        "url": url,
                        "count": int(count) if isinstance(count, int) and count > 0 else 1}
            for user_id, count in (stats.get("by_requester") or {}).items():
                if isinstance(count, int) and count > 0:
                    self._stats_by_requester[str(user_id)] = count
            for item in stats.get("recent") or []:
                track = Track.from_state(item)
                if track is not None and len(self._stats_recent) < 25:
                    self._stats_recent.append(track.to_dict())

    def _stats_state(self) -> dict[str, Any]:
        return {"total_plays": self._stats_total,
                "by_url": self._stats_by_url,
                "by_requester": self._stats_by_requester,
                "recent": self._stats_recent[:25]}

    def _persist(self) -> None:
        """Atomically snapshot queue/volume/settings/stats (best-effort)."""
        if self._state_path is None:
            return
        data = {"version": 2, "guild_id": self.guild_id,
                "current": self.current.to_dict() if self.current else None,
                "queue": [t.to_dict() for t in self._queue],
                "volume": self.volume, "loop_mode": self.loop_mode,
                "autoplay_enabled": self.autoplay_enabled,
                "lyrics_sync_enabled": self.lyrics_sync_enabled,
                "block_duplicates": self.block_duplicates,
                "audio_preset": self.audio_preset,
                "stats": self._stats_state()}
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            tmp.replace(self._state_path)
        except (OSError, ValueError):
            logger.debug("music state persist failed (guild=%s)", self.guild_id)

    # -- adapter seams -----------------------------------------------------

    def _mixer(self):
        mixers = getattr(self._adapter, "_voice_mixers", None) or {}
        return mixers.get(self.guild_id)

    def _adapter_hook(self, name: str) -> None:
        fn = getattr(self._adapter, name, None)
        if callable(fn):
            try:
                fn(self.guild_id)
            except Exception:  # health: allow BLE001 -- best-effort timeout hook must never kill the playback supervisor
                logger.debug("music %s hook failed (guild=%s)", name, self.guild_id)

    def _notify_state_change(self, event: str, track: Optional[Track] = None, *,
                             error_code: Optional[str] = None) -> None:
        """Tell the adapter the queue/playback state changed (panel refresh,
        skipped-track notices live there). Best-effort: never kill playback.
        Every mutation funnels through here, so persistence hooks in first."""
        self._persist()
        self._schedule_background_work()
        fn = getattr(self._adapter, "_on_music_state_change", None)
        if not callable(fn):
            return
        try:
            fn(self.guild_id, event, track.to_dict() if track else None, error_code)
        except Exception:  # health: allow BLE001 -- state-change hook is cosmetic; supervisor continues
            logger.debug("music state-change hook failed (guild=%s)", self.guild_id)

    # -- background prefetch / cache / radio ---------------------------------

    def _spawn_background(self, coro) -> Optional[asyncio.Task]:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        task = loop.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    def _schedule_background_work(self) -> None:
        """Kick off next-track stream prefetch (or an early radio fetch when
        the queue is empty) whenever state changes under a playing track."""
        if self.current is None or self._stop_requested:
            return
        if self._queue:
            next_url = self._queue[0].url
            if next_url not in self._stream_cache and next_url not in self._prefetch_urls:
                if find_cached_track(self._cache_dir, next_url) is None:
                    self._prefetch_urls.add(next_url)
                    self._spawn_background(self._prefetch_stream(next_url))
        elif (self.autoplay_enabled and not self._autoplay_pending
              and (self._autoplay_task is None or self._autoplay_task.done())):
            seed = self.current
            self._autoplay_task = self._spawn_background(self._fetch_autoplay_batch(seed))

    async def _prefetch_stream(self, url: str) -> None:
        try:
            stream = await asyncio.to_thread(resolve_stream_url, url)
            self._stream_cache[url] = stream
            while len(self._stream_cache) > _STREAM_CACHE_MAX:
                self._stream_cache.pop(next(iter(self._stream_cache)))
        except Exception:  # health: allow BLE001 -- prefetch is best-effort; play-time resolution records failures
            logger.debug("music stream prefetch failed (guild=%s)", self.guild_id)
        finally:
            self._prefetch_urls.discard(url)

    def _autoplay_excludes(self) -> set[str]:
        urls = set(self._recent_urls)
        urls.update(t.url for t in self._history)
        urls.update(t.url for t in self._queue)
        if self.current is not None:
            urls.add(self.current.url)
        return urls

    async def _fetch_autoplay_batch(self, seed: Track) -> list[Track]:
        """Background radio fetch; result stashes in ``_autoplay_pending``."""
        try:
            tracks = await asyncio.to_thread(
                related_tracks, seed, self._autoplay_excludes())
        except Exception:  # health: allow BLE001 -- radio fetch failure just means no refill
            logger.debug("music autoplay fetch failed (guild=%s)", self.guild_id)
            tracks = []
        if tracks:
            self._autoplay_failures = 0
            self._autoplay_pending = [replace(t, autoplay=True) for t in tracks]
        else:
            self._autoplay_failures += 1
        return tracks

    async def _next_autoplay_batch(self, seed: Optional[Track]) -> list[Track]:
        """Radio batch for a drained queue: pending background fetch first,
        an in-flight one second, a fresh fetch last (bounded failures)."""
        if self._autoplay_pending:
            batch, self._autoplay_pending = self._autoplay_pending, []
            return batch
        if self._autoplay_task is not None and not self._autoplay_task.done():
            batch = await self._autoplay_task
            if batch:
                self._autoplay_pending = []
                return list(batch)
            return []
        if seed is None or self._autoplay_failures >= AUTOPLAY_MAX_FAILURES:
            return []
        return await self._fetch_autoplay_batch(seed)

    def _cancel_background(self) -> None:
        for task in list(self._background_tasks):
            task.cancel()
        self._background_tasks.clear()
        self._autoplay_task = None
        self._autoplay_pending = []
        self._prefetch_urls.clear()
        self._cache_inflight.clear()

    def _schedule_cache_download(self, track: Track) -> None:
        if self._cache_dir is None:
            return
        if track.duration is not None and track.duration > CACHE_MAX_TRACK_SECONDS:
            return
        if track.url in self._cache_inflight:
            return
        if find_cached_track(self._cache_dir, track.url) is not None:
            return
        self._cache_inflight.add(track.url)
        self._spawn_background(self._download_for_cache(track))

    async def _download_for_cache(self, track: Track) -> None:
        try:
            await asyncio.to_thread(download_to_cache, track.url, self._cache_dir)
        except Exception:  # health: allow BLE001 -- cache warming is best-effort polish
            logger.debug("music cache warm failed (guild=%s)", self.guild_id)
        finally:
            self._cache_inflight.discard(track.url)

    def _record_play(self, track: Track) -> None:
        """Listening stats for a track start (total/top/recent/requesters)."""
        self._stats_total += 1
        entry = self._stats_by_url.get(track.url)
        if entry is None:
            self._stats_by_url[track.url] = {
                "title": track.title, "url": track.url, "count": 1}
        else:
            entry["count"] += 1
            entry["title"] = track.title
        if track.requested_by:
            key = str(track.requested_by)
            self._stats_by_requester[key] = self._stats_by_requester.get(key, 0) + 1
        recent = [r for r in self._stats_recent if r.get("url") != track.url]
        recent.insert(0, track.to_dict())
        self._stats_recent = recent[:25]

    # -- queue operations --------------------------------------------------

    async def enqueue(self, raw_url: str, *, requested_by: Optional[str] = None,
                      at_front: bool = False) -> dict[str, Any]:
        """Queue a link (or its playlist). ``at_front`` plays it next: the new
        tracks jump ahead of everything already queued (the current track
        still finishes). When idle, ``at_front`` just plays immediately."""
        normalized, is_playlist = normalize_media_url(raw_url)
        inserted_front = False
        async with self._lock:
            queued = len(self._queue) + (1 if self.current else 0)
            if queued >= MAX_QUEUE:
                raise MusicPlaybackError("queue_full")
            if is_playlist:
                tracks = await asyncio.to_thread(extract_playlist_tracks, normalized)
                tracks = [replace(t, requested_by=requested_by)
                          for t in tracks[: MAX_QUEUE - queued]]
                if not tracks:
                    raise MusicPlaybackError("queue_full")
            else:
                track = await asyncio.to_thread(extract_single_track, normalized)
                tracks = [replace(track, requested_by=requested_by)]
            if self.block_duplicates:
                existing = {t.url for t in self._queue}
                if self.current is not None:
                    existing.add(self.current.url)
                deduped: list[Track] = []
                seen: set[str] = set()
                for track in tracks:
                    if track.url in existing or track.url in seen:
                        continue
                    seen.add(track.url)
                    deduped.append(track)
                if not deduped:
                    raise MusicPlaybackError("duplicate_track")
                tracks = deduped
            was_idle = self.current is None and (
                self._supervisor is None or self._supervisor.done())
            pre_queue_empty = self.current is None and not self._queue
            inserted_front = bool(at_front and not pre_queue_empty)
            if inserted_front:
                for track in reversed(tracks):
                    self._queue.appendleft(track)
            else:
                self._queue.extend(tracks)
            if was_idle:
                self._stop_requested = False
                self._last_skipped = None
                self._last_user_skipped = None
                self._autoplay_failures = 0
                self._supervisor = asyncio.ensure_future(self._run())
        # A manual enqueue supersedes any prefetched radio batch (it was
        # seeded from the previous track); radio re-seeds on the next start.
        # The in-flight fetch is left running (the supervisor may be awaiting
        # it); its batch simply lands behind the manual queue or is dropped
        # as duplicates at refill time.
        self._autoplay_pending = []
        self._notify_state_change("queue_changed", tracks[0])
        # "playing" only when this enqueue is what the supervisor pops first:
        # an empty idle queue, or an at_front insert into an idle restored queue.
        if was_idle and (pre_queue_empty or inserted_front):
            status, position = "playing", 0
        elif inserted_front:
            status, position = "queued", 1
        else:
            status = "queued"
            position = len(self._queue) - len(tracks) + 1
        return {"ok": True, "status": status, "added": len(tracks),
                "title": tracks[0].title, "track": tracks[0].to_dict(),
                "position": position, "queue_depth": len(self._queue)}

    async def skip(self) -> dict[str, Any]:
        if self.current is None:
            raise MusicPlaybackError("nothing_playing")
        title = self.current.title
        self._skip_requested = True
        self._signal_advance()
        self._terminate_proc()
        return {"ok": True, "title": title}

    def pause(self) -> dict[str, Any]:
        if self.current is None:
            raise MusicPlaybackError("nothing_playing")
        if self.paused:
            return {"ok": True, "already": True, "title": self.current.title}
        mixer = self._mixer()
        if mixer is None:
            raise MusicPlaybackError("no_mixer")
        # Freeze the position clock so progress/elapsed don't run while paused.
        self._position_base = self._position_now()
        self._position_since = None
        self.paused = True
        mixer.set_music_paused(True)
        self._notify_state_change("paused", self.current)
        return {"ok": True, "title": self.current.title}

    def resume(self) -> dict[str, Any]:
        if self.current is None:
            # Restored queue (e.g. after a gateway restart) with nothing
            # loaded yet: resume starts the supervisor at the queue head.
            if self._queue and (self._supervisor is None or self._supervisor.done()):
                if self._mixer() is None:
                    raise MusicPlaybackError("no_mixer")
                self._stop_requested = False
                self._supervisor = asyncio.ensure_future(self._run())
                self._notify_state_change("queue_changed", self._queue[0])
                return {"ok": True, "title": self._queue[0].title}
            raise MusicPlaybackError("nothing_playing")
        if not self.paused:
            return {"ok": True, "already": True, "title": self.current.title}
        mixer = self._mixer()
        if mixer is None:
            raise MusicPlaybackError("no_mixer")
        self.paused = False
        self._position_since = time.monotonic()
        mixer.set_music_paused(False)
        self._notify_state_change("resumed", self.current)
        return {"ok": True, "title": self.current.title}

    # -- position / seek -----------------------------------------------------

    def _position_now(self, now: Optional[float] = None) -> float:
        """Playback position of the current track in seconds (0 when idle).

        The base is frozen on pause, so wall-clock time spent paused (or a
        producer buffered ahead of the mixer) doesn't inflate progress.
        """
        if self.current is None:
            return 0.0
        pos = self._position_base
        if self._position_since is not None and not self.paused:
            pos += (time.monotonic() if now is None else now) - self._position_since
        if pos < 0:
            pos = 0.0
        if self.current.duration is not None:
            pos = min(pos, float(self.current.duration))
        return float(pos)

    @staticmethod
    def _valid_seconds(value: Any) -> Optional[float]:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if number != number or number in (float("inf"), float("-inf")):
            return None
        return number

    def seek_to(self, position: float) -> dict[str, Any]:
        """Jump to an absolute position: the supervisor restarts the ffmpeg
        producer with ``-ss`` at the target (clamped to the track)."""
        if self.current is None:
            raise MusicPlaybackError("nothing_playing")
        target = self._valid_seconds(position)
        if target is None or target < 0:
            raise MusicPlaybackError("bad_seek")
        if self.current.duration is not None:
            target = min(target, float(self.current.duration))
        self._seek_target = target
        self._position_base = target
        self._position_since = None if self.paused else time.monotonic()
        self._signal_advance()
        self._terminate_proc()
        self._notify_state_change("queue_changed", self.current)
        return {"ok": True, "title": self.current.title, "position_seconds": target}

    def seek_by(self, delta: float) -> dict[str, Any]:
        """Seek relative to the current position (clamped at both ends)."""
        if self.current is None:
            raise MusicPlaybackError("nothing_playing")
        change = self._valid_seconds(delta)
        if change is None:
            raise MusicPlaybackError("bad_seek")
        return self.seek_to(max(0.0, self._position_now() + change))

    def restart(self) -> dict[str, Any]:
        """Restart the current track from the beginning."""
        result = self.seek_to(0.0)
        result["restarted"] = True
        return result

    # -- history: back / undo skip ------------------------------------------

    def _record_history(self, track: Track) -> None:
        self._history.append(track)
        del self._history[:-20]

    def _start_from_idle(self) -> bool:
        """Start the supervisor on a non-empty queue when it isn't running."""
        if not self._queue or (self._supervisor is not None and not self._supervisor.done()):
            return False
        if self._mixer() is None:
            return False
        self._stop_requested = False
        self._supervisor = asyncio.ensure_future(self._run())
        return True

    def back(self) -> dict[str, Any]:
        """Play the previous track: the current one goes back to the queue
        head (so skipping forward again returns to it). With no history,
        restart the current track instead."""
        if self._history:
            target = self._history.pop()
            self._last_user_skipped = None
            if self.current is not None:
                # Target ahead of the interrupted current track: the
                # supervisor pops the target next, current resumes after it.
                self._queue.appendleft(self.current)
                self._queue.appendleft(target)
                self._back_requested = True
                self._signal_advance()
                self._terminate_proc()
                self._notify_state_change("queue_changed", target)
                return {"ok": True, "title": target.title, "restarted": False}
            self._queue.appendleft(target)
            if not self._start_from_idle():
                raise MusicPlaybackError("no_mixer")
            self._notify_state_change("queue_changed", target)
            return {"ok": True, "title": target.title, "restarted": False}
        if self.current is not None:
            return self.restart()
        raise MusicPlaybackError("no_previous")

    def undo_skip(self) -> dict[str, Any]:
        """Undo the most recent user skip while its replacement is still the
        current track: the skipped track plays again and the replacement
        returns to the head of the queue."""
        target = self._last_user_skipped
        if target is None or not self._history or self._history[-1] != target:
            raise MusicPlaybackError("nothing_to_undo")
        self._history.pop()
        self._last_user_skipped = None
        if self.current is not None:
            self._queue.appendleft(self.current)
            self._queue.appendleft(target)
            self._back_requested = True
            self._signal_advance()
            self._terminate_proc()
            self._notify_state_change("queue_changed", target)
            return {"ok": True, "title": target.title}
        self._queue.appendleft(target)
        if not self._start_from_idle():
            raise MusicPlaybackError("no_mixer")
        self._notify_state_change("queue_changed", target)
        return {"ok": True, "title": target.title}

    # -- synced lyrics (panel) ------------------------------------------------

    def set_lyrics_sync(self, enabled: bool) -> dict[str, Any]:
        """Toggle the panel synced-lyrics window; kick off the timed-lyrics
        load for the current track when turning on."""
        self.lyrics_sync_enabled = bool(enabled)
        self._persist()
        if self.lyrics_sync_enabled and self.current is not None:
            self._schedule_timed_lyrics(self.current)
        self._notify_state_change("queue_changed", self.current)
        return {"ok": True, "lyrics_sync_enabled": self.lyrics_sync_enabled}

    def set_block_duplicates(self, enabled: bool) -> dict[str, Any]:
        """Toggle duplicate blocking for enqueue (persisted): when on, a URL
        already playing or queued (or repeated inside one playlist) is
        refused instead of queued again."""
        self.block_duplicates = bool(enabled)
        self._persist()
        self._notify_state_change("queue_changed", self.current)
        return {"ok": True, "block_duplicates": self.block_duplicates}

    def recommend_urls(self, limit: int = 5) -> list[str]:
        """Most-played URLs not heard this session and not already queued.

        Ranked by lifetime plays, ties broken by recency in the
        most-recent-first stats list."""
        excluded = set(self._recent_urls)
        if self.current is not None:
            excluded.add(self.current.url)
        excluded.update(t.url for t in self._queue)
        recency = {str(item.get("url")): index
                   for index, item in enumerate(self._stats_recent)}
        ranked = sorted(
            self._stats_by_url.items(),
            key=lambda item: (-int(item[1].get("count") or 0),
                              recency.get(item[0], len(recency) + 1)))
        return [url for url, _entry in ranked if url not in excluded][: max(0, limit)]

    def _schedule_timed_lyrics(self, track: Track) -> None:
        if track.url in self._timed_lyrics or track.url in self._lyrics_loads:
            return
        self._lyrics_loads.add(track.url)
        if self._spawn_background(self._load_timed_lyrics(track)) is None:
            self._lyrics_loads.discard(track.url)

    async def _load_timed_lyrics(self, track: Track) -> None:
        try:
            lines = await asyncio.to_thread(fetch_timed_lyrics, track)
        except Exception:  # health: allow BLE001 -- synced lyrics are polish; playback continues without them
            logger.debug("music timed lyrics load failed (guild=%s)", self.guild_id, exc_info=True)
            lines = []
        finally:
            self._lyrics_loads.discard(track.url)
        self._store_timed_lyrics(track.url, lines)
        if self.current is track:
            self._last_lyric_index = -2
            self._notify_state_change("lyrics_ready", track)

    def _store_timed_lyrics(self, url: str, lines: list[tuple[float, str]]) -> None:
        if url not in self._timed_lyrics and len(self._timed_lyrics) >= 8:
            self._timed_lyrics.pop(next(iter(self._timed_lyrics)))
        self._timed_lyrics[url] = list(lines or [])

    async def ensure_timed_lyrics(self) -> bool:
        """Load (awaited) the current track's timed lines; True when synced
        lyrics exist. Used by the /music lyrics plain-text fallback choice."""
        if self.current is None:
            return False
        cached = self._timed_lyrics.get(self.current.url)
        if cached is not None:
            return bool(cached)
        lines = await asyncio.to_thread(fetch_timed_lyrics, self.current)
        self._store_timed_lyrics(self.current.url, lines)
        return bool(lines)

    def _lyrics_snapshot(self, position: float) -> dict[str, Any]:
        """Synced-lyrics panel state for the current track at ``position``."""
        state = "off"
        window: list[dict[str, Any]] = []
        if self.lyrics_sync_enabled:
            if self.current is None:
                state = "unavailable"
            elif self.current.url in self._lyrics_loads:
                state = "pending"
            else:
                lines = self._timed_lyrics.get(self.current.url) or []
                window = [{"text": text, "current": is_current}
                          for text, is_current in synced_lyric_window(lines, position)]
                state = "synced" if window else "unavailable"
        return {"lyrics_sync_enabled": self.lyrics_sync_enabled,
                "lyrics_state": state, "lyrics_window": window}

    def _panel_event(self, event: str, track: Track) -> None:
        """Direct adapter hook for high-frequency cosmetic refreshes (lyric
        lines, progress ticks): skips the persist/prefetch side effects of
        _notify_state_change, which a per-line/per-tick call must not incur."""
        fn = getattr(self._adapter, "_on_music_state_change", None)
        if not callable(fn):
            return
        try:
            fn(self.guild_id, event, track.to_dict(), None)
        except Exception:  # health: allow BLE001 -- panel refresh is cosmetic; supervisor continues
            logger.debug("music panel event hook failed (guild=%s)", self.guild_id)

    def _maybe_notify_progress_tick(self, track: Track) -> None:
        """Periodic panel refresh so the tuner needle/elapsed keep moving
        between track events (throttled well under Discord edit limits)."""
        if self.paused:
            return
        now = time.monotonic()
        if now - self._last_progress_notify < _PROGRESS_TICK_SECONDS:
            return
        self._last_progress_notify = now
        self._panel_event("progress_tick", track)

    def _maybe_notify_lyric_line(self, track: Track) -> None:
        """Panel-refresh hook when the active lyric line changes (throttled).

        Calls the adapter hook directly instead of _notify_state_change:
        a line tick must not rewrite the state file or kick prefetch work."""
        if not self.lyrics_sync_enabled:
            return
        lines = self._timed_lyrics.get(track.url)
        if not lines:
            return
        index = bisect_right([at for at, _ in lines], self._position_now()) - 1
        now = time.monotonic()
        if index == self._last_lyric_index or now - self._last_lyric_notify < 1.5:
            return
        self._last_lyric_index = index
        self._last_lyric_notify = now
        self._panel_event("lyrics_line", track)

    # -- sleep timer ----------------------------------------------------------

    def _clear_sleep(self) -> None:
        self._sleep_deadline = None
        self._sleep_after_track = False

    def _sleep_due(self) -> bool:
        return (self._sleep_deadline is not None
                and time.monotonic() >= self._sleep_deadline)

    def _require_playback_for_sleep(self) -> None:
        if self.current is None and not self._queue:
            raise MusicPlaybackError("nothing_playing")

    def set_sleep_minutes(self, minutes: float) -> dict[str, Any]:
        """Stop playback (and clear the queue) after ``minutes`` minutes."""
        value = self._valid_seconds(minutes)
        if value is None or value <= 0 or value > 480:
            raise MusicPlaybackError("bad_sleep")
        self._require_playback_for_sleep()
        self._sleep_deadline = time.monotonic() + value * 60.0
        self._sleep_after_track = False
        self._notify_state_change("queue_changed", self.current)
        return {"ok": True, "sleep_remaining_seconds": value * 60.0,
                "sleep_after_track": False}

    def set_sleep_after_track(self) -> dict[str, Any]:
        """Stop instead of advancing when the current track ends."""
        self._require_playback_for_sleep()
        self._sleep_deadline = None
        self._sleep_after_track = True
        self._notify_state_change("queue_changed", self.current)
        return {"ok": True, "sleep_remaining_seconds": None, "sleep_after_track": True}

    def clear_sleep_timer(self) -> dict[str, Any]:
        self._clear_sleep()
        self._notify_state_change("queue_changed", self.current)
        return {"ok": True, "sleep_remaining_seconds": None, "sleep_after_track": False}

    async def stop(self) -> dict[str, Any]:
        async with self._lock:
            cleared = len(self._queue) + (1 if self.current else 0)
            self._queue.clear()
            self._stop_requested = True
            self._skip_requested = True
            self._last_skipped = None
            self._last_user_skipped = None
            self._history.clear()
            self._back_requested = False
            self._seek_target = None
            self._clear_sleep()
            self._position_base = 0.0
            self._position_since = None
        self._cancel_background()
        self._signal_advance()
        self._terminate_proc()
        task = self._supervisor
        if task is not None and task is not asyncio.current_task():
            await asyncio.gather(task, return_exceptions=True)
        self._stop_requested = False
        self.paused = False
        self._notify_state_change("queue_changed", None)
        return {"ok": True, "cleared": cleared}

    async def close(self) -> None:
        """Stop playback and release the mixer slot (voice disconnect path)."""
        try:
            await self.stop()
        finally:
            mixer = self._mixer()
            if mixer is not None:
                mixer.clear_music()

    def set_volume(self, volume: float) -> dict[str, Any]:
        self.volume = max(0.0, min(1.0, float(volume)))
        mixer = self._mixer()
        if mixer is not None:
            mixer.set_music_gain(self.volume)
        self._notify_state_change("queue_changed", self.current)
        return {"ok": True, "volume": self.volume}

    def set_loop(self, mode: Optional[str] = None) -> dict[str, Any]:
        """Cycle (no arg: off -> track -> queue -> off) or set the loop mode.

        Loop only applies to tracks that end naturally: a user skip or a
        load failure always advances, so a broken track can't spin forever.
        """
        if mode is None:
            nxt = LOOP_MODES.index(self.loop_mode) + 1 if self.loop_mode in LOOP_MODES else 0
            self.loop_mode = LOOP_MODES[nxt % len(LOOP_MODES)]
        else:
            normalized = _LOOP_ALIASES.get(str(mode).strip().lower())
            if normalized is None:
                raise MusicPlaybackError("bad_loop_mode")
            self.loop_mode = normalized
        self._notify_state_change("queue_changed", self.current)
        return {"ok": True, "loop_mode": self.loop_mode,
                "title": self.current.title if self.current else None}

    def set_autoplay(self, enabled: Optional[bool] = None) -> dict[str, Any]:
        """Radio mode: when the queue drains, related tracks keep playing.
        No argument toggles. Enabling while idle (with history) starts the
        supervisor so radio begins from the last played track."""
        if enabled is None:
            self.autoplay_enabled = not self.autoplay_enabled
        else:
            self.autoplay_enabled = bool(enabled)
        if self.autoplay_enabled:
            self._autoplay_failures = 0
            if (self.current is None and not self._queue and self._history
                    and (self._supervisor is None or self._supervisor.done())
                    and self._mixer() is not None):
                self._stop_requested = False
                self._supervisor = asyncio.ensure_future(self._run())
        else:
            self._autoplay_pending = []
            if self._autoplay_task is not None and not self._autoplay_task.done():
                self._autoplay_task.cancel()
            self._autoplay_task = None
        self._notify_state_change("queue_changed", self.current)
        return {"ok": True, "autoplay_enabled": self.autoplay_enabled}

    def set_audio_preset(self, preset: Optional[str] = None) -> dict[str, Any]:
        """Set the ffmpeg audio preset (off/bass/night/vocal/studio). No argument
        cycles to the next preset. A playing track restarts its producer at
        the current position so the new chain applies immediately."""
        if preset is None:
            keys = list(AUDIO_PRESETS)
            current = self.audio_preset if self.audio_preset in keys else "off"
            canonical = keys[(keys.index(current) + 1) % len(keys)]
        else:
            canonical = normalize_audio_preset(preset)
            if canonical is None:
                raise MusicPlaybackError("bad_preset")
        changed = canonical != self.audio_preset
        self.audio_preset = canonical
        if changed and self.current is not None:
            self.seek_to(self._position_now())
        else:
            self._notify_state_change("queue_changed", self.current)
        return {"ok": True, "audio_preset": self.audio_preset,
                "title": self.current.title if self.current else None}

    def shuffle(self) -> dict[str, Any]:
        """Shuffle the queued tracks (the current track keeps playing)."""
        tracks = list(self._queue)
        random.shuffle(tracks)
        self._queue.clear()
        self._queue.extend(tracks)
        self._notify_state_change("queue_changed", self.current)
        return {"ok": True, "count": len(self._queue)}

    def remove(self, position: int) -> dict[str, Any]:
        """Remove the 1-based queued track at ``position`` (current excluded)."""
        try:
            pos = int(position)
        except (TypeError, ValueError):
            raise MusicPlaybackError("invalid_position") from None
        if pos < 1 or pos > len(self._queue):
            raise MusicPlaybackError("invalid_position")
        track = self._queue[pos - 1]
        del self._queue[pos - 1]
        self._notify_state_change("queue_changed", self.current)
        return {"ok": True, "title": track.title, "position": pos,
                "track": track.to_dict()}

    def move(self, from_position: int, to_position: int) -> dict[str, Any]:
        """Move the 1-based queued track at ``from_position`` to ``to_position``
        (current track excluded, like :meth:`remove`)."""
        try:
            src = int(from_position)
            dst = int(to_position)
        except (TypeError, ValueError):
            raise MusicPlaybackError("invalid_position") from None
        if not (1 <= src <= len(self._queue)) or not (1 <= dst <= len(self._queue)):
            raise MusicPlaybackError("invalid_position")
        track = self._queue[src - 1]
        del self._queue[src - 1]
        self._queue.insert(dst - 1, track)
        self._notify_state_change("queue_changed", self.current)
        return {"ok": True, "title": track.title, "from_position": src,
                "to_position": dst, "track": track.to_dict()}

    def clear_queue(self) -> dict[str, Any]:
        """Clear queued tracks only; the current track keeps playing."""
        cleared = len(self._queue)
        self._queue.clear()
        self._notify_state_change("queue_changed", self.current)
        return {"ok": True, "cleared": cleared}

    def snapshot(self) -> dict[str, Any]:
        position = self._position_now()
        remaining: Optional[float] = None
        if self.current is not None and self.current.duration is not None:
            remaining = max(0.0, float(self.current.duration) - position)
        # Queue ETA is only meaningful when every remaining duration is known.
        queue_remaining: Optional[float] = remaining
        if queue_remaining is not None or self.current is None:
            durations = [t.duration for t in self._queue]
            if all(d is not None for d in durations):
                queue_remaining = (queue_remaining or 0.0) + sum(
                    float(d) for d in durations if d is not None)
            else:
                queue_remaining = None
        sleep_remaining: Optional[float] = None
        if self._sleep_deadline is not None:
            sleep_remaining = max(0.0, self._sleep_deadline - time.monotonic())
        top_tracks = sorted(self._stats_by_url.values(),
                            key=lambda e: e.get("count", 0), reverse=True)[:10]
        return {"current": self.current.to_dict() if self.current else None,
                "paused": self.paused, "volume": self.volume,
                "queue": [t.to_dict() for t in self._queue],
                "loop_mode": self.loop_mode,
                "autoplay_enabled": self.autoplay_enabled,
                "block_duplicates": self.block_duplicates,
                "audio_preset": self.audio_preset,
                "stats": {"total_plays": self._stats_total,
                          "top_tracks": [dict(e) for e in top_tracks],
                          "by_requester": [
                              {"requested_by": uid, "count": count}
                              for uid, count in sorted(
                                  self._stats_by_requester.items(),
                                  key=lambda kv: kv[1], reverse=True)[:10]],
                          "recent": [dict(r) for r in self._stats_recent]},
                "last_skipped": dict(self._last_skipped) if self._last_skipped else None,
                "last_error_code": self._last_error_code,
                "position_seconds": position,
                "remaining_seconds": remaining,
                "queue_remaining_seconds": queue_remaining,
                "sleep_remaining_seconds": sleep_remaining,
                "sleep_after_track": self._sleep_after_track,
                **self._lyrics_snapshot(position)}

    # -- supervisor ---------------------------------------------------------

    def _signal_advance(self) -> None:
        if self._advance is not None:
            self._advance.set()

    def _terminate_proc(self) -> None:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except (OSError, ValueError):
                logger.debug("music ffmpeg terminate failed (guild=%s)", self.guild_id)

    def _record_skipped(self, track: Track, code: str) -> None:
        """Remember a track that couldn't start so the panel/chat can say so
        instead of the queue silently shortening."""
        self._last_error_code = code
        self._last_skipped = {"title": track.title, "url": track.url,
                              "duration": track.duration,
                              "requested_by": track.requested_by, "error_code": code}
        logger.debug("music track skipped code=%s (guild=%s)", code, self.guild_id)

    async def _refill_from_autoplay(self, seed: Optional[Track]) -> bool:
        """When the queue drains under autoplay, append the next radio batch
        (behind anything the user queued meanwhile, skipping duplicates).
        Returns True when the queue is non-empty afterwards."""
        if not self.autoplay_enabled:
            return False
        if seed is None and not self._autoplay_pending and not (
                self._autoplay_task is not None and not self._autoplay_task.done()):
            return False
        batch = await self._next_autoplay_batch(seed)
        first_fresh: Optional[Track] = None
        async with self._lock:
            if not self._stop_requested and batch:
                existing = {t.url for t in self._queue}
                if self.current is not None:
                    existing.add(self.current.url)
                fresh = [t for t in batch if t.url not in existing]
                self._queue.extend(fresh)
                first_fresh = fresh[0] if fresh else None
            has_queue = bool(self._queue)
        if first_fresh is not None:
            self._notify_state_change("queue_changed", first_fresh)
        return has_queue

    async def _run(self) -> None:
        cancelled = False
        # Radio seed for an idle-started supervisor (autoplay enabled with
        # history but nothing queued); updated after every track outcome.
        last_played: Optional[Track] = (
            self._history[-1] if self.autoplay_enabled and self._history else None)
        try:
            while True:
                async with self._lock:
                    stop_now = self._stop_requested
                    has_queue = bool(self._queue)
                if stop_now:
                    break
                if not has_queue:
                    # Drained: refill from radio when enabled, else finish.
                    if not await self._refill_from_autoplay(last_played):
                        break
                    continue
                async with self._lock:
                    if self._stop_requested or not self._queue:
                        break
                    self.current = self._queue.popleft()
                    self._skip_requested = False
                    self._back_requested = False
                    self._seek_target = None
                    self._position_base = 0.0
                    self._position_since = None
                    self._last_lyric_index = -2
                    self._advance = asyncio.Event()
                track = self.current
                outcome = await self._play_current()
                async with self._lock:
                    if outcome == "sleep":
                        # Sleep timer fired: drop everything and stop here.
                        self._queue.clear()
                        self._clear_sleep()
                        self._stop_requested = True
                    elif outcome == "ended" and track is not None \
                            and not self._stop_requested and not self._skip_requested:
                        # Loop only on a natural end: skips and load failures
                        # always advance, whatever the loop mode.
                        if self._sleep_after_track:
                            self._queue.clear()
                            self._clear_sleep()
                            self._stop_requested = True
                        else:
                            if self.loop_mode == "track":
                                self._queue.appendleft(track)
                            elif self.loop_mode == "queue":
                                self._queue.append(track)
                                self._record_history(track)
                            else:
                                self._record_history(track)
                            # A natural end closes the undo-skip window.
                            self._last_user_skipped = None
                    elif outcome == "skipped" and track is not None \
                            and self._skip_requested and not self._back_requested \
                            and not self._stop_requested:
                        self._record_history(track)
                        self._last_user_skipped = track
                    # "back": the current track is already back at the queue
                    # head and the history target is next — nothing to record.
                    if track is not None:
                        last_played = track
                        self._recent_urls.append(track.url)
                    self.current = None
                if outcome == "error":
                    self._notify_state_change(
                        "track_skipped", track, error_code=self._last_error_code)
                else:
                    self._notify_state_change("track_ended", track)
        except asyncio.CancelledError:
            cancelled = True
            self._terminate_proc()
            mixer = self._mixer()
            if mixer is not None:
                mixer.clear_music()
            raise
        finally:
            self.current = None
            self._proc = None
            self._advance = None
            self._supervisor = None
            self._seek_target = None
            self._position_base = 0.0
            self._position_since = None
            # The sleep timer only governs live playback; a drained queue
            # (or a stop) leaves nothing for it to stop.
            self._clear_sleep()
            self._cancel_background()
            if not self._queue:
                self.paused = False
            if not cancelled:
                self._notify_state_change("queue_changed", None)

    async def _play_current(self) -> str:
        """Play ``self.current``; return "ended", "skipped", "back", "sleep",
        or "error". Runs as producer segments: a seek/restart request ends
        the current segment and starts a fresh producer at the new offset
        without leaving the track."""
        track = self.current
        assert track is not None
        offset = self._position_base or 0.0
        first_segment = True
        while True:
            cached_file = find_cached_track(self._cache_dir, track.url)
            measured: Optional[dict[str, Any]] = None
            if cached_file is not None:
                stream_url = str(cached_file)
                measured = load_measured_loudnorm(cached_file)
            elif track.url in self._stream_cache:
                stream_url = self._stream_cache[track.url]
            else:
                try:
                    stream_url = await asyncio.to_thread(resolve_stream_url, track.url)
                except MusicPlaybackError as e:
                    self._record_skipped(track, e.code)
                    return "error"
                # Remember it so seek/preset restarts of this track don't pay
                # a fresh yt-dlp extraction before the producer can spawn.
                self._stream_cache[track.url] = stream_url
                while len(self._stream_cache) > _STREAM_CACHE_MAX:
                    self._stream_cache.pop(next(iter(self._stream_cache)))
            mixer = self._mixer()
            if mixer is None:
                self._record_skipped(track, "no_mixer")
                return "error"
            try:
                ffmpeg = _ffmpeg_executable()
                proc = await asyncio.to_thread(
                    subprocess.Popen,
                    build_ffmpeg_argv(ffmpeg, stream_url, start_offset=offset,
                                      preset=self.audio_preset, measured=measured),
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                )
            except (OSError, MusicPlaybackError) as e:
                logger.debug("music ffmpeg start failed (guild=%s): %s", self.guild_id, type(e).__name__)
                self._record_skipped(track, "ffmpeg_missing")
                return "error"
            assert proc.stdout is not None
            self._proc = proc
            self._last_error_code = None
            mixer.set_music(proc.stdout)
            mixer.set_music_gain(self.volume)
            mixer.set_music_paused(self.paused)
            self._position_base = offset
            self._position_since = None if self.paused else time.monotonic()
            self._adapter_hook("_cancel_voice_timeout")
            if first_segment:
                self._record_play(track)
                self._last_lyric_index = -2
                if self.lyrics_sync_enabled:
                    self._schedule_timed_lyrics(track)
                self._notify_state_change("track_started", track)
                if cached_file is None:
                    self._schedule_cache_download(track)
                first_segment = False
            last_reset = time.monotonic()
            outcome = "ended"
            try:
                advance = self._advance
                while advance is None or not advance.is_set():
                    if self._sleep_due():
                        outcome = "sleep"
                        break
                    if not mixer.music_active:
                        break
                    now = time.monotonic()
                    if now - last_reset > 60:
                        self._adapter_hook("_reset_voice_timeout")
                        last_reset = now
                    self._maybe_notify_lyric_line(track)
                    self._maybe_notify_progress_tick(track)
                    await asyncio.sleep(0.25)
                if outcome != "sleep":
                    if self._seek_target is not None:
                        outcome = "seek"
                    elif self._back_requested:
                        outcome = "back"
                    elif self._skip_requested or (advance is not None and advance.is_set()):
                        outcome = "skipped"
            finally:
                mixer.clear_music()
                await self._wait_proc(proc)
                if self._proc is proc:
                    self._proc = None
            if outcome != "seek":
                return outcome
            offset = self._seek_target or 0.0
            self._seek_target = None
            if self._advance is not None:
                self._advance.clear()

    @staticmethod
    async def _wait_proc(proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
        except (OSError, ValueError):
            pass
        try:
            await asyncio.to_thread(proc.wait, 5)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except (OSError, ValueError):
                pass
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                await asyncio.to_thread(proc.wait, 5)
