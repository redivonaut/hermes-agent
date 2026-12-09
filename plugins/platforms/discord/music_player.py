from __future__ import annotations

"""Per-guild YouTube playback for the Discord adapter.

Owns everything between a YouTube link and the adapter's ``VoiceMixer`` music
child: link validation, yt-dlp stream resolution (in a worker thread), the
ffmpeg producer decoding to 48 kHz stereo PCM, and the queue/supervisor that
advances tracks. The adapter is duck-typed (``_voice_mixers`` dict plus the
voice-timeout hooks) so this module stays importable without a live gateway.
YouTube URLs and search queries (resolved to YouTube matches) are accepted —
no local files. When constructed with ``state_path``, the queue/volume/loop
mode persist to that JSON file so they survive gateway restarts.
"""

import asyncio
import contextlib
import json
import logging
import random
import subprocess
import time
from pathlib import Path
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
LOOP_MODES = ("off", "track", "queue")
_LOOP_ALIASES = {
    "off": "off", "none": "off", "false": "off", "0": "off",
    "track": "track", "single": "track", "one": "track", "1": "track",
    "queue": "queue", "all": "queue", "2": "queue",
}
# Normalize YouTube's wildly varying loudness to one target (-16 LUFS, -1.5 dBTP).
LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"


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
        webpage = entry.get("webpage_url")
        if not webpage and entry.get("id"):
            webpage = f"https://www.youtube.com/watch?v={entry['id']}"
        if not webpage:
            continue
        tracks.append(_track_from_info(entry, str(webpage)))
        if len(tracks) >= max(1, int(limit)):
            break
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


def build_ffmpeg_argv(ffmpeg: str, stream_url: str, *,
                      start_offset: float = 0.0) -> list[str]:
    """Producer argv: decode ``stream_url`` to 48 kHz stereo PCM on stdout,
    loudness-normalized so quiet and mastered-loud uploads sit at one level.
    ``start_offset`` (seconds) fast-seeks before input — the seek mechanism:
    the supervisor restarts the producer at the target position."""
    argv = [ffmpeg, "-loglevel", "error",
            "-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"]
    if start_offset and float(start_offset) > 0:
        argv += ["-ss", f"{float(start_offset):.3f}"]
    argv += ["-i", stream_url, "-vn", "-af", LOUDNORM_FILTER,
             "-f", "s16le", "-ar", "48000", "-ac", "2", "pipe:1"]
    return argv


class MusicPlayer:
    """Queue + supervisor for one guild; feeds the guild mixer's music child."""

    def __init__(self, adapter: Any, guild_id: int, *, volume: float = 0.9,
                 state_path: Optional[Any] = None):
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

    def _persist(self) -> None:
        """Atomically snapshot queue/volume/loop to ``state_path`` (best-effort)."""
        if self._state_path is None:
            return
        data = {"version": 1, "guild_id": self.guild_id,
                "current": self.current.to_dict() if self.current else None,
                "queue": [t.to_dict() for t in self._queue],
                "volume": self.volume, "loop_mode": self.loop_mode}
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
        fn = getattr(self._adapter, "_on_music_state_change", None)
        if not callable(fn):
            return
        try:
            fn(self.guild_id, event, track.to_dict() if track else None, error_code)
        except Exception:  # health: allow BLE001 -- state-change hook is cosmetic; supervisor continues
            logger.debug("music state-change hook failed (guild=%s)", self.guild_id)

    # -- queue operations --------------------------------------------------

    async def enqueue(self, raw_url: str, *, requested_by: Optional[str] = None,
                      at_front: bool = False) -> dict[str, Any]:
        """Queue a link (or its playlist). ``at_front`` plays it next: the new
        tracks jump ahead of everything already queued (the current track
        still finishes). When idle, ``at_front`` just plays immediately."""
        normalized, is_playlist = normalize_youtube_url(raw_url)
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
                self._supervisor = asyncio.ensure_future(self._run())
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
        return {"current": self.current.to_dict() if self.current else None,
                "paused": self.paused, "volume": self.volume,
                "queue": [t.to_dict() for t in self._queue],
                "loop_mode": self.loop_mode,
                "last_skipped": dict(self._last_skipped) if self._last_skipped else None,
                "last_error_code": self._last_error_code,
                "position_seconds": position,
                "remaining_seconds": remaining,
                "queue_remaining_seconds": queue_remaining,
                "sleep_remaining_seconds": sleep_remaining,
                "sleep_after_track": self._sleep_after_track}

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

    async def _run(self) -> None:
        cancelled = False
        try:
            while True:
                async with self._lock:
                    if self._stop_requested or not self._queue:
                        break
                    self.current = self._queue.popleft()
                    self._skip_requested = False
                    self._back_requested = False
                    self._seek_target = None
                    self._position_base = 0.0
                    self._position_since = None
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
            try:
                stream_url = await asyncio.to_thread(resolve_stream_url, track.url)
            except MusicPlaybackError as e:
                self._record_skipped(track, e.code)
                return "error"
            mixer = self._mixer()
            if mixer is None:
                self._record_skipped(track, "no_mixer")
                return "error"
            try:
                ffmpeg = _ffmpeg_executable()
                proc = await asyncio.to_thread(
                    subprocess.Popen,
                    build_ffmpeg_argv(ffmpeg, stream_url, start_offset=offset),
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
                self._notify_state_change("track_started", track)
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
