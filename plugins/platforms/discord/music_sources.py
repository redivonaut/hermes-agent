from __future__ import annotations

"""Music source URL validation/normalization for the Discord player.

Supported sources: YouTube (watch/Shorts/Live/youtu.be/music, playlist),
SoundCloud tracks/sets, Bandcamp track/album pages, Spotify
track/episode links (mapped to YouTube matches at extraction time;
album/playlist links are unsupported), and direct media-file URLs. Split
out of music_player.py to keep
that file under the line cap; the player imports what it uses and tests
import this module directly.
"""

import ipaddress
import re
import socket
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, quote, urlparse

_YOUTUBE_HOSTS = {
    "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
    "youtu.be", "youtube-nocookie.com", "www.youtube-nocookie.com",
}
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


def _youtube_video_id(host: str, path: str, query: dict[str, list[str]]) -> str:
    if host == "youtu.be":
        return path.strip("/").split("/")[0]
    if path.startswith("/watch"):
        return query.get("v", [""])[0]
    if path.startswith(("/shorts/", "/live/", "/embed/", "/clip/")):
        parts = path.split("/")
        return parts[2] if len(parts) > 2 else ""
    return ""


def _ip_blocked(ip) -> bool:
    """Loopback/link-local/unspecified/multicast, incl. IPv4-mapped IPv6."""
    if isinstance(ip, ipaddress.IPv6Address):
        mapped = ip.ipv4_mapped
        if mapped is not None:
            ip = mapped
        else:
            sixtofour = ip.sixtofour
            if sixtofour is not None and _ip_blocked(sixtofour):
                return True
    return ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast


def _literal_ip(host: str):
    """The IP for canonical and inet_aton-style numeric hosts (decimal, hex,
    octal, short forms like 127.1 — all spellings ffmpeg/curl accept).
    False for numeric-looking hosts inet_aton rejects; None for DNS names."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    parts = host.split(".")

    def _numeric(part: str) -> bool:
        part = part.lower()
        return part.isdigit() or (
            part.startswith("0x") and len(part) > 2
            and all(c in "0123456789abcdef" for c in part[2:]))

    if len(parts) > 4 or not all(_numeric(part) for part in parts):
        return None
    try:
        return ipaddress.ip_address(socket.inet_aton(host))
    except OSError:
        return False


def _embedded_blocked_ip(host: str) -> bool:
    """DNS names embedding a blocked IP in their labels (127.0.0.1.nip.io,
    127-0-0-1.sslip.io style wildcard-DNS services)."""
    labels = host.split(".")
    for i in range(len(labels) - 3):
        try:
            ip = ipaddress.ip_address(".".join(labels[i: i + 4]))
        except ValueError:
            continue
        if _ip_blocked(ip):
            return True
    for label in labels:
        match = re.fullmatch(r"(\d{1,3})-(\d{1,3})-(\d{1,3})-(\d{1,3})", label)
        if match:
            try:
                ip = ipaddress.ip_address(".".join(match.groups()))
            except ValueError:
                continue
            if _ip_blocked(ip):
                return True
    return False


_LOOPBACK_WILDCARD_HOSTS = ("lvh.me", "localtest.me")


def _blocked_media_host(host: str) -> bool:
    """Loopback/link-local/unspecified hosts (incl. the cloud metadata
    address, in any numeric spelling) are never legitimate music sources;
    RFC1918 LAN hosts stay allowed so self-hosted files on the home network
    still play."""
    host = host.lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    if any(host == name or host.endswith("." + name)
           for name in _LOOPBACK_WILDCARD_HOSTS):
        return True
    ip = _literal_ip(host)
    if ip is False:
        return True
    if ip is not None:
        return _ip_blocked(ip)
    return _embedded_blocked_ip(host)


def _resolves_to_blocked_host(host: str) -> bool:
    """DNS check for direct-media hosts (the only branch where ffmpeg fetches
    an arbitrary user host): block names resolving to loopback/link-local.
    Bounded wait; lookup failure allows (the fetch itself will fail later).
    Residual TOCTOU/redirect risk remains — validation cannot pin the
    resolver result ffmpeg later uses."""
    def _lookup():
        return socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)

    executor = ThreadPoolExecutor(max_workers=1)
    try:
        infos = executor.submit(_lookup).result(timeout=2.0)
    except Exception:  # health: allow BLE001 -- DNS failure/timeout allows; the fetch itself will fail later
        return False
    finally:
        executor.shutdown(wait=False)
    for info in infos or []:
        try:
            ip = ipaddress.ip_address(info[4][0])
        except (ValueError, IndexError, TypeError):
            continue
        if _ip_blocked(ip):
            return True
    return False


def _normalize_spotify_url(path: str) -> tuple[str, bool]:
    parts = [p for p in path.split("/") if p]
    if parts and parts[0].startswith("intl-"):
        parts = parts[1:]
    if len(parts) >= 2 and parts[0] in ("track", "episode"):
        return f"https://open.spotify.com/{parts[0]}/{parts[1]}", False
    if len(parts) >= 2 and parts[0] in ("album", "playlist"):
        # Expanding these needs Spotify embed-page scraping (removed).
        raise MusicPlaybackError("unsupported_url")
    raise MusicPlaybackError("bad_url")


def normalize_media_url(raw: str) -> tuple[str, bool]:
    """Validate a user-supplied link; return ``(normalized_url, is_playlist)``.

    Supported: YouTube (a watch URL carrying ``list=`` still reduces to the
    single video), SoundCloud tracks/sets, Bandcamp track/album pages,
    Spotify track/episode links (mapped to YouTube matches at extraction
    time), and direct media-file URLs. Raises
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
        return _normalize_spotify_url(path)
    if not path.strip("/"):
        raise MusicPlaybackError("unsupported_url")
    lowered = path.lower()
    if host in _SOUNDCLOUD_HOSTS:
        return f"https://{host}{path}", "/sets/" in lowered
    if host == "bandcamp.com" or host.endswith(".bandcamp.com"):
        return f"https://{host}{path}", "/album/" in lowered
    if any(lowered.endswith(ext) for ext in _MEDIA_SUFFIXES):
        if _resolves_to_blocked_host(host):
            raise MusicPlaybackError("unsupported_url")
        rebuilt = f"{parsed.scheme}://{parsed.netloc}{path}"
        if parsed.query:
            rebuilt += f"?{parsed.query}"
        return rebuilt, False
    raise MusicPlaybackError("unsupported_url")


def normalize_youtube_url(raw: str) -> tuple[str, bool]:
    """Back-compat alias: validates any supported music link (see
    :func:`normalize_media_url`)."""
    return normalize_media_url(raw)
