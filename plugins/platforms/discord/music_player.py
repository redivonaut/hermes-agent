from __future__ import annotations

"""Per-guild YouTube playback for the Discord adapter.

Owns everything between a YouTube link and the adapter's ``VoiceMixer`` music
child: link validation, yt-dlp stream resolution (in a worker thread), the
ffmpeg producer decoding to 48 kHz stereo PCM, and the queue/supervisor that
advances tracks. The adapter is duck-typed (``_voice_mixers`` dict plus the
voice-timeout hooks) so this module stays importable without a live gateway.
Only YouTube URLs are accepted — no local files, no search queries.
"""

import asyncio
import contextlib
import logging
import subprocess
import time
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Optional
from urllib.parse import parse_qs, quote, urlparse

logger = logging.getLogger(__name__)

MAX_QUEUE = 50
MAX_PLAYLIST_TRACKS = 25
_YOUTUBE_HOSTS = {
    "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
    "youtu.be", "youtube-nocookie.com", "www.youtube-nocookie.com",
}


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

    def to_dict(self) -> dict[str, Any]:
        return {"title": self.title, "url": self.url, "duration": self.duration,
                "requested_by": self.requested_by}


def _youtube_video_id(host: str, path: str, query: dict[str, list[str]]) -> str:
    if host == "youtu.be":
        return path.strip("/").split("/")[0]
    if path.startswith("/watch"):
        return query.get("v", [""])[0]
    if path.startswith(("/shorts/", "/live/", "/embed/", "/clip/")):
        parts = path.split("/")
        return parts[2] if len(parts) > 2 else ""
    return ""


def normalize_youtube_url(raw: str) -> tuple[str, bool]:
    """Validate a user-supplied link; return ``(normalized_url, is_playlist_only)``.

    A watch URL carrying a ``list=`` param is reduced to the single video.
    Raises :class:`MusicPlaybackError` (``not_youtube`` / ``bad_url``).
    """
    text = (raw or "").strip().strip("<>").split()[0] if (raw or "").strip() else ""
    if not text:
        raise MusicPlaybackError("bad_url")
    if "://" not in text:
        text = "https://" + text
    parsed = urlparse(text)
    if parsed.scheme not in ("http", "https"):
        raise MusicPlaybackError("bad_url")
    host = (parsed.hostname or "").lower()
    if host not in _YOUTUBE_HOSTS:
        raise MusicPlaybackError("not_youtube")
    path = parsed.path or ""
    query = parse_qs(parsed.query)
    video_id = _youtube_video_id(host, path, query)
    if video_id:
        return f"https://www.youtube.com/watch?v={quote(video_id, safe='-_')}", False
    playlist_id = query.get("list", [""])[0]
    if playlist_id or path.startswith("/playlist"):
        if not playlist_id:
            raise MusicPlaybackError("bad_url")
        return f"https://www.youtube.com/playlist?list={quote(playlist_id, safe='-_')}", True
    raise MusicPlaybackError("bad_url")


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
    opts: dict[str, Any] = {"format": "bestaudio/best", "quiet": True, "no_warnings": True,
                            "noplaylist": True, "socket_timeout": 15}
    opts.update(extra)
    return opts


def _track_from_info(info: dict[str, Any], fallback_url: str) -> Track:
    duration = info.get("duration")
    return Track(
        title=str(info.get("title") or "Unknown title"),
        url=str(info.get("webpage_url") or fallback_url),
        duration=float(duration) if isinstance(duration, (int, float)) else None,
    )


def extract_single_track(url: str) -> Track:
    """Resolve one video's metadata (runs in a worker thread; no download)."""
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
    """Expand a playlist link to its first ``limit`` videos (flat extraction)."""
    ytdlp = _import_ytdlp()
    try:
        with ytdlp.YoutubeDL(_yt_opts(noplaylist=False, extract_flat=True)) as ydl:
            info = ydl.extract_info(url, download=False)
    except MusicPlaybackError:
        raise
    except Exception as e:
        raise MusicPlaybackError("extract_failed") from e
    tracks: list[Track] = []
    for entry in (info or {}).get("entries") or []:
        if not isinstance(entry, dict):
            continue
        webpage = entry.get("webpage_url")
        if not webpage and entry.get("id"):
            webpage = f"https://www.youtube.com/watch?v={entry['id']}"
        if not webpage:
            continue
        tracks.append(_track_from_info(entry, str(webpage)))
        if len(tracks) >= limit:
            break
    if not tracks:
        raise MusicPlaybackError("extract_failed")
    return tracks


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


class MusicPlayer:
    """Queue + supervisor for one guild; feeds the guild mixer's music child."""

    def __init__(self, adapter: Any, guild_id: int, *, volume: float = 0.9):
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
        self._last_error_code: Optional[str] = None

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

    # -- queue operations --------------------------------------------------

    async def enqueue(self, raw_url: str, *, requested_by: Optional[str] = None) -> dict[str, Any]:
        normalized, is_playlist = normalize_youtube_url(raw_url)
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
            was_idle = self.current is None and (
                self._supervisor is None or self._supervisor.done())
            self._queue.extend(tracks)
            if was_idle:
                self._stop_requested = False
                self._supervisor = asyncio.ensure_future(self._run())
        status = "queued" if self.current is not None or not was_idle else "playing"
        position = 0 if status == "playing" else len(self._queue) - len(tracks) + 1
        return {"ok": True, "status": status, "added": len(tracks),
                "title": tracks[0].title, "track": tracks[0].to_dict(),
                "position": position, "queue_depth": len(self._queue)}

    async def skip(self) -> dict[str, Any]:
        if self.current is None:
            raise MusicPlaybackError("nothing_playing")
        title = self.current.title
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
        self.paused = True
        mixer.set_music_paused(True)
        return {"ok": True, "title": self.current.title}

    def resume(self) -> dict[str, Any]:
        if self.current is None:
            raise MusicPlaybackError("nothing_playing")
        if not self.paused:
            return {"ok": True, "already": True, "title": self.current.title}
        mixer = self._mixer()
        if mixer is None:
            raise MusicPlaybackError("no_mixer")
        self.paused = False
        mixer.set_music_paused(False)
        return {"ok": True, "title": self.current.title}

    async def stop(self) -> dict[str, Any]:
        async with self._lock:
            cleared = len(self._queue) + (1 if self.current else 0)
            self._queue.clear()
            self._stop_requested = True
        self._signal_advance()
        self._terminate_proc()
        task = self._supervisor
        if task is not None and task is not asyncio.current_task():
            await asyncio.gather(task, return_exceptions=True)
        self._stop_requested = False
        self.paused = False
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
        return {"ok": True, "volume": self.volume}

    def snapshot(self) -> dict[str, Any]:
        return {"current": self.current.to_dict() if self.current else None,
                "paused": self.paused, "volume": self.volume,
                "queue": [t.to_dict() for t in self._queue],
                "last_error_code": self._last_error_code}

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

    async def _run(self) -> None:
        try:
            while True:
                async with self._lock:
                    if self._stop_requested or not self._queue:
                        break
                    self.current = self._queue.popleft()
                self._advance = asyncio.Event()
                await self._play_current()
                self.current = None
        except asyncio.CancelledError:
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
            if not self._queue:
                self.paused = False

    async def _play_current(self) -> None:
        track = self.current
        assert track is not None
        try:
            stream_url = await asyncio.to_thread(resolve_stream_url, track.url)
        except MusicPlaybackError as e:
            self._last_error_code = e.code
            logger.debug("music stream resolve failed code=%s (guild=%s)", e.code, self.guild_id)
            return
        mixer = self._mixer()
        if mixer is None:
            self._last_error_code = "no_mixer"
            return
        try:
            ffmpeg = _ffmpeg_executable()
            proc = await asyncio.to_thread(
                subprocess.Popen,
                [ffmpeg, "-loglevel", "error",
                 "-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5",
                 "-i", stream_url, "-vn",
                 "-f", "s16le", "-ar", "48000", "-ac", "2", "pipe:1"],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
        except (OSError, MusicPlaybackError) as e:
            self._last_error_code = "ffmpeg_missing"
            logger.debug("music ffmpeg start failed (guild=%s): %s", self.guild_id, type(e).__name__)
            return
        assert proc.stdout is not None
        self._proc = proc
        self._last_error_code = None
        mixer.set_music(proc.stdout)
        mixer.set_music_gain(self.volume)
        mixer.set_music_paused(self.paused)
        self._adapter_hook("_cancel_voice_timeout")
        last_reset = time.monotonic()
        try:
            advance = self._advance
            while advance is None or not advance.is_set():
                if not mixer.music_active:
                    break
                now = time.monotonic()
                if now - last_reset > 60:
                    self._adapter_hook("_reset_voice_timeout")
                    last_reset = now
                await asyncio.sleep(0.25)
        finally:
            mixer.clear_music()
            await self._wait_proc(proc)
            if self._proc is proc:
                self._proc = None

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
