"""Tests for /music YouTube playback: URL validation, the mixer's streaming
music child, the per-guild MusicPlayer queue, and the gateway /music handler.

No network and no real ffmpeg: yt-dlp resolution is monkeypatched and the
ffmpeg producer is a fake subprocess streaming constant PCM from BytesIO.
"""

import contextlib
import io
import json
import os
import struct
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

_DISCORD_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "plugins", "platforms", "discord",
)
if _DISCORD_DIR not in sys.path:
    sys.path.insert(0, _DISCORD_DIR)

import music_lyrics as ml
import music_player as mp
import music_sources as ms
from tests.waiting import async_wait_until, wait_until

# voice_mixer + numpy ship in optional extras (test env may omit them, like
# test_discord_voice_mixer.py); mixer/player tests skip there, URL/handler
# tests still run.
np = None


@pytest.fixture(scope="module")
def mixer_mod():
    global np
    np = pytest.importorskip("numpy")
    # The handler tests below install a discord mock when discord.py is absent;
    # the real mixer needs the real package (its absence is a skip, like the
    # existing mixer suite), not the mock.
    real_discord = sys.modules.get("discord")
    if real_discord is None or not isinstance(getattr(real_discord, "__file__", None), str):
        pytest.skip("discord.py not installed")
    import voice_mixer as vm
    return vm


def _const_pcm(value: int, frames: int) -> bytes:
    samples = 1920 * frames  # 48kHz stereo x 20ms frames
    return struct.pack(f"<{samples}h", *([value] * samples))


def _peak(frame_bytes: bytes) -> int:
    values = struct.unpack(f"<{len(frame_bytes) // 2}h", frame_bytes)
    return max(abs(v) for v in values)


# =====================================================================
# YouTube URL validation
# =====================================================================

class TestNormalizeYouTubeUrl:
    @pytest.mark.parametrize("raw,expected,is_playlist", [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLx&index=3",
         "https://www.youtube.com/watch?v=dQw4w9WgXcQ", False),
        ("https://youtu.be/dQw4w9WgXcQ?t=42",
         "https://www.youtube.com/watch?v=dQw4w9WgXcQ", False),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ",
         "https://www.youtube.com/watch?v=dQw4w9WgXcQ", False),
        ("https://music.youtube.com/watch?v=dQw4w9WgXcQ",
         "https://www.youtube.com/watch?v=dQw4w9WgXcQ", False),
        ("youtube.com/watch?v=dQw4w9WgXcQ",
         "https://www.youtube.com/watch?v=dQw4w9WgXcQ", False),
        ("<https://www.youtube.com/watch?v=dQw4w9WgXcQ>",
         "https://www.youtube.com/watch?v=dQw4w9WgXcQ", False),
        ("https://www.youtube.com/playlist?list=PLabc123",
         "https://www.youtube.com/playlist?list=PLabc123", True),
    ])
    def test_valid_links_normalize(self, raw, expected, is_playlist):
        assert ms.normalize_youtube_url(raw) == (expected, is_playlist)

    @pytest.mark.parametrize("raw,code", [
        ("https://vimeo.com/12345", "unsupported_url"),
        ("https://example.com/watch?v=x", "unsupported_url"),
        ("https://www.youtube.com/feed/subscriptions", "bad_url"),
        ("https://www.youtube.com/playlist", "bad_url"),
        ("ftp://www.youtube.com/watch?v=x", "bad_url"),
        ("", "bad_url"),
    ])
    def test_invalid_links_rejected(self, raw, code):
        with pytest.raises(mp.MusicPlaybackError) as exc:
            ms.normalize_youtube_url(raw)
        assert exc.value.code == code


class TestNormalizeMediaUrl:
    @pytest.mark.parametrize("raw,expected,is_playlist", [
        ("https://soundcloud.com/artist/track-one",
         "https://soundcloud.com/artist/track-one", False),
        ("soundcloud.com/artist/sets/mix",
         "https://soundcloud.com/artist/sets/mix", True),
        ("https://artist.bandcamp.com/track/song",
         "https://artist.bandcamp.com/track/song", False),
        ("https://artist.bandcamp.com/album/record",
         "https://artist.bandcamp.com/album/record", True),
        ("https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT?si=xyz",
         "https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT", False),
        ("https://files.example.com/song.mp3?dl=1",
         "https://files.example.com/song.mp3?dl=1", False),
        ("http://192.168.1.20/music/song.flac",
         "http://192.168.1.20/music/song.flac", False),
    ])
    def test_supported_sources_normalize(self, raw, expected, is_playlist):
        assert ms.normalize_media_url(raw) == (expected, is_playlist)

    @pytest.mark.parametrize("raw,code", [
        ("http://127.0.0.1/song.mp3", "unsupported_url"),
        ("http://169.254.169.254/latest/meta-data", "unsupported_url"),
        ("https://user:pass@soundcloud.com/artist/track", "bad_url"),
        ("https://soundcloud.com/", "unsupported_url"),
        ("https://open.spotify.com/artist/abc", "bad_url"),
        ("https://open.spotify.com/intl-en/playlist/37i9dQZF1DXcBWIGoYBM5M",
         "unsupported_url"),
        ("https://open.spotify.com/album/4aawyAECe9O1MOo6OqEVdX", "unsupported_url"),
    ])
    def test_unsupported_or_blocked_rejected(self, raw, code):
        with pytest.raises(mp.MusicPlaybackError) as exc:
            ms.normalize_media_url(raw)
        assert exc.value.code == code

    @pytest.mark.parametrize("raw", [
        # inet_aton spellings of 127.0.0.1 / 169.254.169.254 (decimal, hex,
        # octal, short forms) — ffmpeg/curl accept all of these.
        "http://2130706433/song.mp3",
        "http://0x7f000001/song.mp3",
        "http://0177.0.0.1/song.mp3",
        "http://127.1/song.mp3",
        "http://2852039166/song.mp3",
        "http://0xa9fea9fe/song.mp3",
        "http://[::1]/song.mp3",
        "http://[::ffff:127.0.0.1]/song.mp3",
        # Wildcard-DNS loopback services / embedded-IP hostnames.
        "https://127.0.0.1.nip.io/song.mp3",
        "https://127-0-0-1.sslip.io/song.mp3",
        "https://lvh.me/song.mp3",
        "https://sub.localhost/song.mp3",
    ])
    def test_blocked_host_alternate_forms_rejected(self, raw):
        with pytest.raises(mp.MusicPlaybackError) as exc:
            ms.normalize_media_url(raw)
        assert exc.value.code == "unsupported_url"

    def test_direct_media_dns_loopback_rejected(self, monkeypatch):
        monkeypatch.setattr(ms.socket, "getaddrinfo", lambda *a, **k: [
            (ms.socket.AF_INET, ms.socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))])
        with pytest.raises(mp.MusicPlaybackError) as exc:
            ms.normalize_media_url("https://sneaky.example.com/song.mp3")
        assert exc.value.code == "unsupported_url"

    def test_direct_media_dns_rfc1918_allowed(self, monkeypatch):
        # LAN hosts stay allowed by design (self-hosted home-network files).
        monkeypatch.setattr(ms.socket, "getaddrinfo", lambda *a, **k: [
            (ms.socket.AF_INET, ms.socket.SOCK_STREAM, 6, "", ("192.168.1.20", 0))])
        assert ms.normalize_media_url("https://nas.example.com/song.mp3") == (
            "https://nas.example.com/song.mp3", False)


class TestSpotifyAndLyricsHelpers:
    def test_spotify_track_maps_via_oembed_to_youtube(self, monkeypatch):
        monkeypatch.setattr(mp, "_spotify_oembed",
                            lambda url: {"title": "Never Gonna Give You Up"})
        monkeypatch.setattr(
            mp, "search_tracks",
            lambda q, limit=5: [mp.Track("Rick Astley - Never Gonna Give You Up",
                                         "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                                         duration=213)])
        track = mp.extract_single_track(
            "https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT")
        assert track.url == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    def test_spotify_playlist_extraction_unsupported(self):
        # Expanding Spotify albums/playlists would require embed-page
        # scraping (removed); track/episode mapping via oEmbed stays.
        with pytest.raises(mp.MusicPlaybackError) as exc:
            mp.extract_playlist_tracks("https://open.spotify.com/playlist/abc")
        assert exc.value.code == "unsupported_url"
        assert not hasattr(mp, "_parse_spotify_embed_tracks")

    def test_related_tracks_filters_seed_dupes_and_shorts(self, monkeypatch):
        seed = mp.Track("Seed", "https://www.youtube.com/watch?v=seed", duration=100)
        monkeypatch.setattr(mp, "extract_playlist_tracks", lambda url, limit=25: [
            seed,
            mp.Track("Good", "https://www.youtube.com/watch?v=good", duration=180),
            mp.Track("Good dup", "https://www.youtube.com/watch?v=good", duration=180),
            mp.Track("Short", "https://www.youtube.com/watch?v=short", duration=5),
            mp.Track("Seen", "https://www.youtube.com/watch?v=seen", duration=180),
        ])
        out = mp.related_tracks(seed, exclude_urls={"https://www.youtube.com/watch?v=seen"})
        assert [(t.title, t.autoplay) for t in out] == [("Good", True)]

    def test_clean_search_title_strips_mv_tags(self):
        assert mp._clean_search_title("[MV] Artist - Song (Official Music Video)") == "Artist - Song"
        assert mp._clean_search_title("Artist - Song [M/V]") == "Artist - Song"

    def test_vtt_and_synced_lyrics_cleanup(self):
        vtt = ("WEBVTT\n\n00:00.000 --> 00:02.000\nHello <b>wor</b>ld\n\n"
               "00:02.000 --> 00:04.000\nHello world again\n\n"
               "00:04.000 --> 00:06.000\nSame line\n\n00:06.000 --> 00:08.000\nSame line\n")
        assert ml._parse_vtt_text(vtt) == "Hello world again\nSame line"
        assert ml._strip_synced_timestamps("[00:01.00]Sing <00:02.00>loud") == "Sing loud"

    def test_timed_lyrics_parsers_and_window(self):
        lrc = "[00:01.00]First line\n[00:05.50]Second <b>line</b>\n[00:09.00]\n[00:12.25]Fourth"
        lines = ml.parse_synced_lyrics(lrc)
        assert lines == [(1.0, "First line"), (5.5, "Second line"), (9.0, "♪"), (12.25, "Fourth")]
        vtt = ("WEBVTT\n\n00:01.000 --> 00:03.000\nHello\n\n"
               "00:03.000 --> 00:05.000\nHello world\n\n00:05.000 --> 00:07.000\nNext line\n")
        assert ml.parse_vtt_timed(vtt) == [(1.0, "Hello world"), (5.0, "Next line")]
        assert ml.synced_lyric_window(lines, 6.0) == [
            ("First line", False), ("Second line", True), ("♪", False), ("Fourth", False)]
        early = ml.synced_lyric_window(lines, 0.0)
        assert early and all(not current for _, current in early)
        assert ml.synced_lyric_window([], 3.0) == []

    def test_fetch_timed_lyrics_from_lrclib_synced(self, monkeypatch):
        monkeypatch.setattr(
            mp, "_fetch_lrclib_payload",
            lambda track: {"syncedLyrics": "[00:01.00]la\n[00:05.00]lo"})
        track = mp.Track("Song", "https://www.youtube.com/watch?v=x")
        assert mp.fetch_timed_lyrics(track) == [(1.0, "la"), (5.0, "lo")]
        # The plain-text full-lyrics dump path is gone (synced panel only).
        assert not hasattr(mp, "fetch_lyrics")

    def test_track_thumbnail_picked_and_derived(self):
        picked = mp._track_from_info(
            {"title": "Song", "webpage_url": "https://www.youtube.com/watch?v=abc",
             "thumbnails": [{"url": "https://img.example/small.jpg", "width": 120},
                            {"url": "https://img.example/big.jpg", "width": 1280}]},
            "https://www.youtube.com/watch?v=abc")
        assert picked.thumbnail == "https://img.example/big.jpg"
        derived = mp._track_from_info(
            {"title": "Song", "webpage_url": "https://youtu.be/dQw4w9WgXcQ"},
            "https://youtu.be/dQw4w9WgXcQ")
        assert derived.thumbnail == "https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg"
        plain = mp._track_from_info(
            {"title": "Song", "webpage_url": "https://artist.bandcamp.com/track/x"},
            "https://artist.bandcamp.com/track/x")
        assert plain.thumbnail is None

    def test_audio_presets(self):
        assert mp.normalize_audio_preset("Boost") == "bass"
        assert mp.normalize_audio_preset("hifi") == "studio"
        assert mp.normalize_audio_preset("bogus") is None
        assert "LRA=18" in mp.audio_filter_chain("studio")
        assert "dynaudnorm" in mp.audio_filter_chain("night")
        bass_argv = mp.build_ffmpeg_argv("ffmpeg", "https://media.example.com/x.opus",
                                         preset="bass")
        assert "bass=g=10" in bass_argv[bass_argv.index("-af") + 1]
        assert "-reconnect" in bass_argv  # remote input keeps reconnect flags
        local_argv = mp.build_ffmpeg_argv("ffmpeg", "C:/music/x.m4a")
        assert "-reconnect" not in local_argv  # non-remote inputs skip them


class TestSearchTracks:
    def test_search_maps_entries_and_caps(self, monkeypatch):
        captured = {}

        class _FakeYDL:
            def __init__(self, opts):
                captured["opts"] = opts

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def extract_info(self, url, download=False):
                captured["url"] = url
                return {"entries": [
                    {"id": "abc123", "title": "Song A", "duration": 65},
                    {"title": "Song B", "webpage_url": "https://www.youtube.com/watch?v=b",
                     "duration": 187},
                    {"title": "Song C"},
                ]}

        fake = SimpleNamespace(YoutubeDL=_FakeYDL)
        monkeypatch.setattr(mp, "_import_ytdlp", lambda: fake)
        tracks = mp.search_tracks("some song", limit=2)
        assert captured["url"] == "ytsearch2:some song"
        assert captured["opts"]["extract_flat"] is True
        assert [(t.title, t.url, t.duration) for t in tracks] == [
            ("Song A", "https://www.youtube.com/watch?v=abc123", 65.0),
            ("Song B", "https://www.youtube.com/watch?v=b", 187.0),
        ]

    def test_search_empty_query_and_no_entries(self, monkeypatch):
        monkeypatch.setattr(mp, "_import_ytdlp", lambda: SimpleNamespace(YoutubeDL=object))
        assert mp.search_tracks("   ") == []

        class _EmptyYDL:
            def __init__(self, opts=None):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def extract_info(self, url, download=False):
                return {"entries": []}

        monkeypatch.setattr(mp, "_import_ytdlp",
                            lambda: SimpleNamespace(YoutubeDL=_EmptyYDL))
        assert mp.search_tracks("nothing matches") == []


# =====================================================================
# Streaming mixer child + mixer music slot
# =====================================================================

class TestStreamingMixerChild:
    def test_gain_and_pause(self, mixer_mod):
        vm = mixer_mod
        child = vm.StreamingMixerChild(io.BytesIO(_const_pcm(10000, 30)), gain=0.5)
        def _has_peak():
            frame = child.read_frame()
            return frame is not None and bool(np.any(frame))
        wait_until(_has_peak, what="first frame")
        frame = child.read_frame()
        assert frame is not None and int(np.max(np.abs(frame))) == pytest.approx(5000, abs=1)
        child.paused = True
        assert not np.any(child.read_frame())
        child.paused = False
        assert np.any(child.read_frame())
        child.close()

    def test_eof_after_drain(self, mixer_mod):
        child = mixer_mod.StreamingMixerChild(io.BytesIO(_const_pcm(10000, 3)))
        frames = []
        def _drained():
            frame = child.read_frame()
            if frame is None:
                return frames
            frames.append(frame)
            return None
        result = wait_until(_drained, what="stream exhaustion")
        assert len(result) == 3


class TestVoiceMixerMusic:
    def test_music_plays_and_ducks_under_speech(self, mixer_mod):
        mx = mixer_mod.VoiceMixer(music_gain=1.0, music_duck_gain=0.1)
        mx.set_music(io.BytesIO(_const_pcm(10000, 400)))
        assert wait_until(lambda: mx.music_active, what="music active")
        peaks = [_peak(mx.read()) for _ in range(5)]
        assert max(peaks) > 9000
        mx.play_speech(_const_pcm(10000, 400))
        for _ in range(12):
            mx.read()
        ducked = _peak(mx.read())
        # Speech at full gain plus music ducked toward 0.1 — far below music+speech unducked.
        assert 10000 < ducked < 13000
        mx.clear_music()
        assert not mx.music_active


# =====================================================================
# MusicPlayer queue behavior (fake ffmpeg producer)
# =====================================================================

class _FakeProc:
    instances: list["_FakeProc"] = []

    def __init__(self, argv, **kwargs):
        self.argv = argv
        self.stdout = io.BytesIO(_const_pcm(10000, 40))
        self.returncode = None
        _FakeProc.instances.append(self)

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0
        with contextlib.suppress(Exception):
            self.stdout.close()

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def kill(self):
        self.returncode = -9


class _FakeAdapter:
    def __init__(self, vm):
        self._voice_mixers = {111: vm.VoiceMixer(music_gain=1.0)}
        self._voice_clients = {}
        self.reset_timeouts = MagicMock()
        self.cancel_timeouts = MagicMock()
        self.music_events = []

    def _on_music_state_change(self, guild_id, event="", track=None, error_code=None):
        self.music_events.append((event, track, error_code))

    def _reset_voice_timeout(self, guild_id):
        self.reset_timeouts(guild_id)

    def _cancel_voice_timeout(self, guild_id):
        self.cancel_timeouts(guild_id)


@pytest.fixture
def fake_player_env(mixer_mod, monkeypatch):
    _FakeProc.instances.clear()
    monkeypatch.setattr(mp, "extract_single_track",
                        lambda url: mp.Track(title=f"Song {url.rsplit('=', 1)[-1]}", url=url, duration=187))
    monkeypatch.setattr(mp, "resolve_stream_url", lambda url: "fake-stream")
    monkeypatch.setattr(mp.subprocess, "Popen", _FakeProc)
    adapter = _FakeAdapter(mixer_mod)
    return mp.MusicPlayer(adapter, 111), adapter


async def _pump_until(predicate, mixer, what):
    def _pump():
        for _ in range(100):
            mixer.read()
        return predicate()
    return await async_wait_until(_pump, what=what)


class TestMusicPlayer:
    @pytest.mark.asyncio
    async def test_play_advances_then_drains(self, fake_player_env):
        player, adapter = fake_player_env
        mixer = adapter._voice_mixers[111]
        first = await player.enqueue("https://www.youtube.com/watch?v=aaa")
        assert first["status"] == "playing" and first["title"] == "Song aaa"
        await player.enqueue("https://www.youtube.com/watch?v=bbb")
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="first track started")
        await _pump_until(lambda: player.current and player.current.title == "Song bbb",
                          mixer, "advance to second track")
        await _pump_until(lambda: player.current is None and not player.snapshot()["queue"],
                          mixer, "queue drained")
        assert not mixer.music_active

    @pytest.mark.asyncio
    async def test_skip_terminates_and_advances(self, fake_player_env):
        player, _adapter = fake_player_env
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await player.enqueue("https://www.youtube.com/watch?v=bbb")
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="first track started")
        skipped = await player.skip()
        assert skipped["title"] == "Song aaa"
        await async_wait_until(lambda: player.current and player.current.title == "Song bbb",
                               what="second track after skip")
        await player.stop()

    @pytest.mark.asyncio
    async def test_pause_resume_stop(self, fake_player_env):
        player, _adapter = fake_player_env
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await async_wait_until(lambda: player.current is not None, what="track started")
        assert player.pause()["ok"] is True
        assert player.snapshot()["paused"] is True
        assert player.resume()["ok"] is True
        result = await player.stop()
        assert result["cleared"] == 1
        played = {"title": "Song aaa", "url": "https://www.youtube.com/watch?v=aaa",
                  "duration": 187, "requested_by": None, "uploader": None,
                  "source": None, "autoplay": False, "thumbnail": None}
        assert player.snapshot() == {
            "current": None, "paused": False, "volume": player.volume,
            "queue": [], "loop_mode": "off", "autoplay_enabled": False,
            "audio_preset": "off",
            "stats": {"total_plays": 1,
                      "top_tracks": [{"title": "Song aaa",
                                      "url": "https://www.youtube.com/watch?v=aaa",
                                      "count": 1}],
                      "by_requester": [], "recent": [played]},
            "last_skipped": None,
            "last_error_code": None, "position_seconds": 0.0,
            "remaining_seconds": None, "queue_remaining_seconds": 0.0,
            "sleep_remaining_seconds": None, "sleep_after_track": False,
            "lyrics_sync_enabled": False, "lyrics_state": "off", "lyrics_window": [],
            "block_duplicates": False}

    @pytest.mark.asyncio
    async def test_lyrics_sync_toggle_and_snapshot_window(self, fake_player_env, monkeypatch):
        player, _adapter = fake_player_env
        monkeypatch.setattr(mp, "fetch_timed_lyrics",
                            lambda track: [(1.0, "one"), (4.0, "two"), (9.0, "three")])
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await async_wait_until(lambda: player.current is not None, what="track started")
        assert player.set_lyrics_sync(True)["lyrics_sync_enabled"] is True
        await async_wait_until(lambda: player.snapshot()["lyrics_state"] == "synced",
                               what="timed lyrics loaded")
        window = player.snapshot()["lyrics_window"]
        assert [item["text"] for item in window] == ["one", "two", "three"]
        assert player.set_lyrics_sync(False)["lyrics_sync_enabled"] is False
        assert player.snapshot()["lyrics_state"] == "off"
        await player.stop()

    @pytest.mark.asyncio
    async def test_enqueue_rejects_unsupported_source(self, fake_player_env):
        player, _adapter = fake_player_env
        with pytest.raises(mp.MusicPlaybackError) as exc:
            await player.enqueue("https://vimeo.com/123")
        assert exc.value.code == "unsupported_url"

    def test_ffmpeg_argv_normalizes_loudness(self):
        argv = mp.build_ffmpeg_argv("ffmpeg", "https://stream.example/x")
        assert mp.LOUDNORM_FILTER in argv
        assert "loudnorm" in mp.LOUDNORM_FILTER
        assert argv[argv.index("-af") + 1] == mp.LOUDNORM_FILTER
        assert "-ss" not in argv
        assert argv[-1] == "pipe:1"
        seek_argv = mp.build_ffmpeg_argv(
            "ffmpeg", "https://stream.example/x", start_offset=95.5)
        assert seek_argv[seek_argv.index("-i") - 2] == "-ss"
        assert seek_argv[seek_argv.index("-i") - 1] == "95.500"

    @pytest.mark.asyncio
    async def test_loop_track_replays_then_skip_advances(self, fake_player_env):
        player, adapter = fake_player_env
        mixer = adapter._voice_mixers[111]
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await player.enqueue("https://www.youtube.com/watch?v=bbb")
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="first track started")
        assert player.set_loop("track")["loop_mode"] == "track"
        await _pump_until(lambda: len(_FakeProc.instances) >= 2, mixer, "track loop replay")
        assert player.current is not None and player.current.title == "Song aaa"
        await player.skip()
        await async_wait_until(lambda: player.current and player.current.title == "Song bbb",
                               what="skip overrides track loop")
        await player.stop()

    @pytest.mark.asyncio
    async def test_loop_queue_rotates_and_skip_discards(self, fake_player_env):
        player, adapter = fake_player_env
        mixer = adapter._voice_mixers[111]
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await player.enqueue("https://www.youtube.com/watch?v=bbb")
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="first track started")
        player.set_loop("queue")
        await _pump_until(lambda: player.current and player.current.title == "Song bbb",
                          mixer, "queue loop advances to bbb")
        await _pump_until(lambda: player.current and player.current.title == "Song aaa",
                          mixer, "queue loop rotates back to aaa")
        await player.skip()
        await async_wait_until(lambda: player.current and player.current.title == "Song bbb",
                               what="skip discards aaa instead of requeuing it")
        assert player.snapshot()["queue"] == []
        await player.stop()

    @pytest.mark.asyncio
    async def test_loop_cycle_and_bad_mode(self, fake_player_env):
        player, _adapter = fake_player_env
        assert player.set_loop()["loop_mode"] == "track"
        assert player.set_loop()["loop_mode"] == "queue"
        assert player.set_loop()["loop_mode"] == "off"
        with pytest.raises(mp.MusicPlaybackError) as exc:
            player.set_loop("bogus")
        assert exc.value.code == "bad_loop_mode"

    @pytest.mark.asyncio
    async def test_shuffle_remove_clear(self, fake_player_env, monkeypatch):
        player, _adapter = fake_player_env
        monkeypatch.setattr(mp.random, "shuffle", lambda lst: lst.reverse())
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        for vid in ("bbb", "ccc", "ddd"):
            await player.enqueue(f"https://www.youtube.com/watch?v={vid}")
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="first track started")
        assert player.shuffle()["count"] == 3
        assert [t["title"] for t in player.snapshot()["queue"]] == ["Song ddd", "Song ccc", "Song bbb"]
        removed = player.remove(2)
        assert removed["title"] == "Song ccc" and removed["position"] == 2
        assert [t["title"] for t in player.snapshot()["queue"]] == ["Song ddd", "Song bbb"]
        for bad in (0, 99):
            with pytest.raises(mp.MusicPlaybackError) as exc:
                player.remove(bad)
            assert exc.value.code == "invalid_position"
        assert player.clear_queue()["cleared"] == 2
        assert player.snapshot()["queue"] == []
        assert player.current is not None and player.current.title == "Song aaa"
        await player.stop()

    @pytest.mark.asyncio
    async def test_play_next_move_and_persistence(self, fake_player_env, tmp_path):
        _player, adapter = fake_player_env
        state = tmp_path / "music" / "111.json"
        player = mp.MusicPlayer(adapter, 111, state_path=state)
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await player.enqueue("https://www.youtube.com/watch?v=bbb")
        await player.enqueue("https://www.youtube.com/watch?v=ccc")
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="first track started")
        nxt = await player.enqueue("https://www.youtube.com/watch?v=ddd", at_front=True)
        assert nxt["status"] == "queued" and nxt["position"] == 1
        assert [t["title"] for t in player.snapshot()["queue"]] == [
            "Song ddd", "Song bbb", "Song ccc"]
        moved = player.move(3, 1)
        assert moved["title"] == "Song ccc"
        assert moved["from_position"] == 3 and moved["to_position"] == 1
        assert [t["title"] for t in player.snapshot()["queue"]] == [
            "Song ccc", "Song ddd", "Song bbb"]
        for bad in ((0, 1), (1, 0), (1, 99), (99, 1)):
            with pytest.raises(mp.MusicPlaybackError) as exc:
                player.move(*bad)
            assert exc.value.code == "invalid_position"
        player.set_volume(0.42)
        player.set_loop("queue")

        # A fresh player on the same state file restores order + settings;
        # the interrupted current track lands at the head of the queue.
        restored = mp.MusicPlayer(adapter, 111, state_path=state)
        snap = restored.snapshot()
        assert snap["current"] is None
        assert [t["title"] for t in snap["queue"]] == [
            "Song aaa", "Song ccc", "Song ddd", "Song bbb"]
        assert snap["volume"] == 0.42 and snap["loop_mode"] == "queue"

        await player.stop()
        # Resume on the restored player starts playback at the queue head.
        assert restored.resume()["ok"] is True
        await async_wait_until(lambda: restored.current
                               and restored.current.title == "Song aaa",
                               what="restored queue resumes at head")
        await restored.stop()
        # stop() persisted the cleared state.
        fresh = mp.MusicPlayer(adapter, 111, state_path=state)
        assert fresh.snapshot()["queue"] == [] and fresh.snapshot()["current"] is None

    @pytest.mark.asyncio
    async def test_teardown_close_preserves_queue_for_restart(self, fake_player_env, tmp_path):
        _player, adapter = fake_player_env
        state = tmp_path / "music" / "111.json"
        player = mp.MusicPlayer(adapter, 111, state_path=state)
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await player.enqueue("https://www.youtube.com/watch?v=bbb")
        await player.enqueue("https://www.youtube.com/watch?v=ccc")
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="first track started")
        await player.close(teardown=True)
        restored = mp.MusicPlayer(adapter, 111, state_path=state)
        snap = restored.snapshot()
        assert snap["current"] is None
        assert [t["title"] for t in snap["queue"]] == ["Song aaa", "Song bbb", "Song ccc"]

    @pytest.mark.asyncio
    async def test_teardown_close_preserves_paused_for_restart(self, fake_player_env, tmp_path):
        _player, adapter = fake_player_env
        state = tmp_path / "music" / "111.json"
        player = mp.MusicPlayer(adapter, 111, state_path=state)
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await player.enqueue("https://www.youtube.com/watch?v=bbb")
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="first track started")
        assert player.pause()["ok"] is True
        await player.close(teardown=True)
        restored = mp.MusicPlayer(adapter, 111, state_path=state)
        snap = restored.snapshot()
        assert snap["paused"] is True
        assert [t["title"] for t in snap["queue"]] == ["Song aaa", "Song bbb"]

    @pytest.mark.asyncio
    async def test_paused_state_persists_for_restart(self, fake_player_env, tmp_path):
        _player, adapter = fake_player_env
        state = tmp_path / "music" / "111.json"
        player = mp.MusicPlayer(adapter, 111, state_path=state)
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="track started")
        assert player.pause()["ok"] is True
        restored = mp.MusicPlayer(adapter, 111, state_path=state)
        snap = restored.snapshot()
        assert snap["current"] is None and snap["paused"] is True
        assert [t["title"] for t in snap["queue"]] == ["Song aaa"]
        await player.stop()

    @pytest.mark.asyncio
    async def test_unloadable_track_is_skipped_and_recorded(self, fake_player_env, monkeypatch):
        player, adapter = fake_player_env
        def _resolve(url):
            if url.endswith("=bad"):
                raise mp.MusicPlaybackError("extract_failed")
            return "fake-stream"
        monkeypatch.setattr(mp, "resolve_stream_url", _resolve)
        await player.enqueue("https://www.youtube.com/watch?v=bad")
        await player.enqueue("https://www.youtube.com/watch?v=good")
        await async_wait_until(lambda: player.current and player.current.title == "Song good",
                               what="good track after bad one is skipped")
        last_skipped = player.snapshot()["last_skipped"]
        assert last_skipped["title"] == "Song bad"
        assert last_skipped["error_code"] == "extract_failed"
        assert any(event == "track_skipped" and (track or {}).get("title") == "Song bad"
                   and code == "extract_failed"
                   for event, track, code in adapter.music_events)
        await async_wait_until(
            lambda: any(event == "track_started" and (track or {}).get("title") == "Song good"
                        for event, track, _code in adapter.music_events),
            what="track_started notification for good track")
        await player.stop()


    @pytest.mark.asyncio
    async def test_seek_and_restart_restart_producer_at_offset(self, fake_player_env):
        player, adapter = fake_player_env
        mixer = adapter._voice_mixers[111]
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await player.enqueue("https://www.youtube.com/watch?v=bbb")
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="first track started")
        snap = player.snapshot()
        assert 0.0 <= snap["position_seconds"] < 5
        assert snap["remaining_seconds"] is not None and 180 < snap["remaining_seconds"] <= 187
        assert snap["queue_remaining_seconds"] is not None
        assert 360 < snap["queue_remaining_seconds"] <= 374

        sought = player.seek_by(10)
        assert sought["ok"] is True and 10.0 <= sought["position_seconds"] < 11.0
        await _pump_until(lambda: len(_FakeProc.instances) >= 2, mixer, "seek segment starts")
        argv = _FakeProc.instances[-1].argv
        assert "-ss" in argv and 10.0 <= float(argv[argv.index("-ss") + 1]) < 11.0
        assert player.current is not None and player.current.title == "Song aaa"

        restarted = player.restart()
        assert restarted["restarted"] is True and restarted["position_seconds"] == 0.0
        await _pump_until(lambda: len(_FakeProc.instances) >= 3, mixer, "restart segment starts")
        assert "-ss" not in _FakeProc.instances[-1].argv

        with pytest.raises(mp.MusicPlaybackError) as exc:
            player.seek_to(-1)
        assert exc.value.code == "bad_seek"
        await player.stop()
        with pytest.raises(mp.MusicPlaybackError) as exc:
            player.seek_by(10)
        assert exc.value.code == "nothing_playing"

    @pytest.mark.asyncio
    async def test_back_undo_skip_and_history(self, fake_player_env):
        player, adapter = fake_player_env
        mixer = adapter._voice_mixers[111]
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await player.enqueue("https://www.youtube.com/watch?v=bbb")
        await player.enqueue("https://www.youtube.com/watch?v=ccc")
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="first track started")
        await player.skip()
        await async_wait_until(lambda: player.current and player.current.title == "Song bbb",
                               what="second track after skip")
        undone = player.undo_skip()
        assert undone["title"] == "Song aaa"
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="undo returns to skipped track")
        assert [t["title"] for t in player.snapshot()["queue"]] == ["Song bbb", "Song ccc"]
        with pytest.raises(mp.MusicPlaybackError) as exc:
            player.undo_skip()
        assert exc.value.code == "nothing_to_undo"

        # Natural end records history; back from ccc returns to bbb.
        await _pump_until(lambda: player.current and player.current.title == "Song bbb",
                          mixer, "natural advance to bbb after undo")
        await player.skip()
        await async_wait_until(lambda: player.current and player.current.title == "Song ccc",
                               what="third track after skip")
        assert player.back()["title"] == "Song bbb"
        await async_wait_until(lambda: player.current and player.current.title == "Song bbb",
                               what="back returns to previous track")
        assert [t["title"] for t in player.snapshot()["queue"]] == ["Song ccc"]
        await player.stop()
        with pytest.raises(mp.MusicPlaybackError) as exc:
            player.back()
        assert exc.value.code == "no_previous"

    @pytest.mark.asyncio
    async def test_back_without_history_restarts(self, fake_player_env):
        player, _adapter = fake_player_env
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="track started")
        result = player.back()
        assert result["restarted"] is True and result["title"] == "Song aaa"
        await player.stop()

    @pytest.mark.asyncio
    async def test_sleep_after_track_and_minutes_timer(self, fake_player_env):
        player, adapter = fake_player_env
        mixer = adapter._voice_mixers[111]
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await player.enqueue("https://www.youtube.com/watch?v=bbb")
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="first track started")
        assert player.set_sleep_minutes(30)["sleep_remaining_seconds"] == 1800.0
        snap = player.snapshot()
        assert snap["sleep_remaining_seconds"] is not None
        assert 1790 < snap["sleep_remaining_seconds"] <= 1800
        assert snap["sleep_after_track"] is False
        assert player.clear_sleep_timer()["sleep_remaining_seconds"] is None
        assert player.snapshot()["sleep_remaining_seconds"] is None

        player.set_sleep_after_track()
        assert player.snapshot()["sleep_after_track"] is True
        await _pump_until(lambda: player.current is None and not player.snapshot()["queue"],
                          mixer, "sleep after track stops instead of advancing")
        assert not mixer.music_active
        assert player.snapshot()["sleep_after_track"] is False

        await player.enqueue("https://www.youtube.com/watch?v=ccc")
        await async_wait_until(lambda: player.current and player.current.title == "Song ccc",
                               what="track for minutes timer")
        player.set_sleep_minutes(0.005)  # 0.3s
        await async_wait_until(lambda: player.current is None and not player.snapshot()["queue"],
                               what="minutes sleep timer stops playback")
        assert not mixer.music_active
        with pytest.raises(mp.MusicPlaybackError) as exc:
            player.set_sleep_minutes(0)
        assert exc.value.code == "bad_sleep"

    @pytest.mark.asyncio
    async def test_autoplay_radio_refills_drained_queue(self, fake_player_env, monkeypatch):
        player, adapter = fake_player_env
        mixer = adapter._voice_mixers[111]
        monkeypatch.setattr(mp, "related_tracks", lambda seed, exclude=None, limit=5: [
            mp.Track("Radio One", "https://www.youtube.com/watch?v=rad1", duration=187),
            mp.Track("Radio Two", "https://www.youtube.com/watch?v=rad2", duration=187),
        ])
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="seed track started")
        assert player.set_autoplay(True)["autoplay_enabled"] is True
        assert player.snapshot()["autoplay_enabled"] is True
        await _pump_until(lambda: player.current and player.current.title == "Radio One",
                          mixer, "radio refills after seed drains")
        assert player.current.autoplay is True
        assert [t["title"] for t in player.snapshot()["queue"]] == ["Radio Two"]
        await async_wait_until(
            lambda: player.snapshot()["stats"]["total_plays"] >= 2,
            what="radio play recorded")
        stats = player.snapshot()["stats"]
        assert stats["total_plays"] >= 2
        assert stats["recent"][0]["title"] == "Radio One"
        assert stats["top_tracks"][0]["count"] >= 1
        assert player.set_autoplay(False)["autoplay_enabled"] is False
        await player.stop()

    @pytest.mark.asyncio
    async def test_next_track_stream_is_prefetched(self, fake_player_env, monkeypatch):
        player, adapter = fake_player_env
        mixer = adapter._voice_mixers[111]
        calls: list[str] = []

        def counting_resolve(url):
            calls.append(url)
            return "fake-stream"

        monkeypatch.setattr(mp, "resolve_stream_url", counting_resolve)
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await player.enqueue("https://www.youtube.com/watch?v=bbb")
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="first track started")
        await async_wait_until(
            lambda: "https://www.youtube.com/watch?v=bbb" in player._stream_cache,
            what="next stream prefetched during playback")
        await _pump_until(lambda: player.current and player.current.title == "Song bbb",
                          mixer, "advance to prefetched track")
        assert calls.count("https://www.youtube.com/watch?v=bbb") == 1
        await async_wait_until(
            lambda: player.snapshot()["stats"]["total_plays"] >= 2,
            what="second play recorded")
        await player.stop()

    @pytest.mark.asyncio
    async def test_audio_preset_applies_and_validates(self, fake_player_env):
        player, adapter = fake_player_env
        mixer = adapter._voice_mixers[111]
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="track started")
        with pytest.raises(mp.MusicPlaybackError) as exc:
            player.set_audio_preset("loud")
        assert exc.value.code == "bad_preset"
        result = player.set_audio_preset("boost")
        assert result["audio_preset"] == "bass"
        assert player.snapshot()["audio_preset"] == "bass"
        await _pump_until(lambda: len(_FakeProc.instances) >= 2, mixer,
                          "preset restarts the producer")
        argv = _FakeProc.instances[-1].argv
        assert "bass=g=10" in argv[argv.index("-af") + 1]
        assert player.set_audio_preset("off")["audio_preset"] == "off"
        player.set_audio_preset("vocal")
        assert player.set_audio_preset(None)["audio_preset"] == "studio"
        assert player.set_audio_preset(None)["audio_preset"] == "off"
        await player.stop()

    @pytest.mark.asyncio
    async def test_block_duplicates_rejects_queued_url(self, fake_player_env):
        player, _adapter = fake_player_env
        await player.enqueue("https://www.youtube.com/watch?v=aaa")
        await async_wait_until(lambda: player.current is not None, what="track started")
        assert player.set_block_duplicates(True)["block_duplicates"] is True
        with pytest.raises(mp.MusicPlaybackError) as exc:
            await player.enqueue("https://www.youtube.com/watch?v=aaa")
        assert exc.value.code == "duplicate_track"
        assert player.set_block_duplicates(False)["block_duplicates"] is False
        result = await player.enqueue("https://www.youtube.com/watch?v=aaa")
        assert result["ok"] is True
        await player.stop()

    @pytest.mark.asyncio
    async def test_recommend_urls_ranking_and_exclusions(self, fake_player_env):
        player, _adapter = fake_player_env
        player._stats_by_url = {
            url: {"title": url, "url": url, "count": count}
            for url, count in [("u1", 5), ("u2", 9), ("u3", 9), ("u4", 1)]}
        player._stats_recent = [{"url": "u3"}, {"url": "u2"}]  # most-recent first
        player._recent_urls.append("u2")  # heard this session
        player._queue.append(mp.Track(title="Q", url="u1"))
        assert player.recommend_urls(5) == ["u3", "u4"]
        assert player.recommend_urls(1) == ["u3"]
        player._queue.clear()
        player._recent_urls.extend(["u3", "u4"])
        assert player.recommend_urls(5) == ["u1"]

    @pytest.mark.asyncio
    async def test_stream_cache_reuse_skips_reextraction(self, mixer_mod, monkeypatch):
        _FakeProc.instances.clear()
        monkeypatch.setattr(
            mp, "extract_single_track",
            lambda url: mp.Track(title=f"Song {url.rsplit('=', 1)[-1]}", url=url, duration=187))
        resolve_calls: list[str] = []

        def counting_resolve(url):
            resolve_calls.append(url)
            return "fake-stream"

        monkeypatch.setattr(mp, "resolve_stream_url", counting_resolve)
        monkeypatch.setattr(mp.subprocess, "Popen", _FakeProc)
        adapter = _FakeAdapter(mixer_mod)
        # Stream-only playback: no download cache exists any more.
        assert not hasattr(mp, "download_to_cache")
        player = mp.MusicPlayer(adapter, 111)
        url = "https://www.youtube.com/watch?v=aaa"
        await player.enqueue(url)
        await async_wait_until(lambda: player.current and player.current.title == "Song aaa",
                               what="first play started")
        await player.stop()
        resolve_calls.clear()
        _FakeProc.instances.clear()
        await player.enqueue(url)
        await async_wait_until(lambda: len(_FakeProc.instances) >= 1,
                               what="stream-cache replay producer started")
        argv = _FakeProc.instances[-1].argv
        assert "fake-stream" in [str(part) for part in argv]
        assert resolve_calls == []  # in-memory stream URL reused, no re-extraction
        await player.stop()


# =====================================================================
# Gateway /music handler
# =====================================================================

def _ensure_discord_mock():
    try:
        import discord as _real
        if isinstance(getattr(_real, "__file__", None), str):
            return
    except Exception:
        pass
    discord_mod = MagicMock()
    discord_mod.Intents.default.return_value = MagicMock()
    discord_mod.Client = MagicMock
    discord_mod.File = MagicMock
    discord_mod.DMChannel = type("DMChannel", (), {})
    discord_mod.Thread = type("Thread", (), {})
    discord_mod.ForumChannel = type("ForumChannel", (), {})
    discord_mod.ui = SimpleNamespace(View=object, button=lambda *a, **k: (lambda fn: fn), Button=object)
    discord_mod.ButtonStyle = SimpleNamespace(success=1, primary=2, danger=3, green=1, grey=2, blurple=2, red=3)
    discord_mod.Color = SimpleNamespace(orange=lambda: 1, green=lambda: 2, blue=lambda: 3, red=lambda: 4, purple=lambda: 5)
    discord_mod.Interaction = object
    discord_mod.Embed = MagicMock
    discord_mod.app_commands = SimpleNamespace(
        describe=lambda **kwargs: (lambda fn: fn), choices=lambda **kwargs: (lambda fn: fn),
        Choice=lambda **kwargs: SimpleNamespace(**kwargs))
    discord_mod.opus = SimpleNamespace(is_loaded=lambda: True, load_opus=lambda *_a, **_k: None)
    discord_mod.FFmpegPCMAudio = MagicMock
    discord_mod.PCMVolumeTransformer = MagicMock
    discord_mod.http = SimpleNamespace(Route=MagicMock)
    ext_mod = MagicMock()
    commands_mod = MagicMock()
    commands_mod.Bot = MagicMock
    ext_mod.commands = commands_mod
    sys.modules.setdefault("discord", discord_mod)
    sys.modules.setdefault("discord.ext", ext_mod)
    sys.modules.setdefault("discord.ext.commands", commands_mod)


_ensure_discord_mock()

from gateway.platforms.event import MessageEvent, MessageType
from gateway.platforms.base import SessionSource


def _make_runner(tmp_path):
    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner.adapters = {}
    runner._voice_mode = {}
    runner._VOICE_MODE_PATH = tmp_path / "gateway_voice_mode.json"
    runner._session_db = None
    runner.session_store = MagicMock()
    return runner


def _make_music_event(text):
    source = SessionSource(chat_id="123", user_id="user1", platform=MagicMock())
    source.platform.value = "discord"
    source.thread_id = None
    event = MessageEvent(text=text, message_type=MessageType.TEXT, source=source)
    event.message_id = "msg42"
    event.raw_message = SimpleNamespace(guild_id=111, guild=None)
    return event


def _make_music_adapter():
    adapter = AsyncMock()
    channel = SimpleNamespace(id=222, name="General")
    adapter._voice_clients = {111: SimpleNamespace(
        is_connected=lambda: True, channel=channel)}
    adapter.is_in_voice_channel = MagicMock(return_value=True)
    adapter.get_user_voice_channel = AsyncMock(return_value=channel)
    adapter.join_voice_channel = AsyncMock(return_value=True)
    adapter._voice_text_channels = {}
    adapter._voice_sources = {}
    adapter._voice_input_callback = None
    adapter.play_music_youtube = AsyncMock(return_value={
        "ok": True, "status": "playing", "added": 1, "title": "Song A",
        "position": 0, "queue_depth": 0})
    adapter.music_skip = AsyncMock(return_value={"ok": True, "title": "Song A"})
    adapter.music_pause = MagicMock(return_value={"ok": True, "title": "Song A"})
    adapter.music_resume = MagicMock(return_value={"ok": True, "title": "Song A"})
    adapter.music_stop = AsyncMock(return_value={"ok": True, "cleared": 2})
    adapter.music_status = MagicMock(return_value={
        "current": {"title": "Song A", "url": "https://www.youtube.com/watch?v=a",
                    "duration": 187, "requested_by_name": "Alice"},
        "paused": False, "volume": 0.9, "loop_mode": "track", "last_skipped": None,
        "position_seconds": 12.0, "remaining_seconds": 175.0,
        "queue_remaining_seconds": 240.0, "sleep_remaining_seconds": None,
        "sleep_after_track": False, "autoplay_enabled": False, "audio_preset": "off",
        "block_duplicates": False,
        "stats": {"total_plays": 3,
                  "top_tracks": [{"title": "Song A", "url": "https://www.youtube.com/watch?v=a",
                                  "count": 2}],
                  "by_requester": [{"requested_by": "user1",
                                    "requested_by_name": "Alice", "count": 3}],
                  "recent": [{"title": "Song A",
                              "url": "https://www.youtube.com/watch?v=a",
                              "requested_by_name": "Alice"}]},
        "queue": [{"title": "Song B", "url": "https://www.youtube.com/watch?v=b",
                   "duration": 65, "requested_by_name": "Bob"}]})
    adapter.music_set_volume = MagicMock(return_value={"ok": True, "volume": 0.5})
    adapter.music_loop = MagicMock(return_value={"ok": True, "loop_mode": "track"})
    adapter.music_shuffle = MagicMock(return_value={"ok": True, "count": 3})
    adapter.music_remove = MagicMock(return_value={"ok": True, "title": "Song B", "position": 1})
    adapter.music_clear = MagicMock(return_value={"ok": True, "cleared": 2})
    adapter.music_move = MagicMock(return_value={
        "ok": True, "title": "Song B", "from_position": 2, "to_position": 1})
    adapter.music_back = MagicMock(return_value={
        "ok": True, "title": "Song A", "restarted": False})
    adapter.music_undo = MagicMock(return_value={"ok": True, "title": "Song A"})
    adapter.music_restart = MagicMock(return_value={
        "ok": True, "title": "Song A", "restarted": True})
    adapter.music_seek = MagicMock(return_value={
        "ok": True, "title": "Song A", "position_seconds": 95.0})
    adapter.music_seek_by = MagicMock(return_value={
        "ok": True, "title": "Song A", "position_seconds": 22.0})
    adapter.music_sleep_minutes = MagicMock(return_value={
        "ok": True, "sleep_remaining_seconds": 1800.0, "sleep_after_track": False})
    adapter.music_sleep_after_track = MagicMock(return_value={
        "ok": True, "sleep_remaining_seconds": None, "sleep_after_track": True})
    adapter.music_sleep_off = MagicMock(return_value={
        "ok": True, "sleep_remaining_seconds": None, "sleep_after_track": False})
    adapter.music_autoplay = MagicMock(return_value={"ok": True, "autoplay_enabled": True})
    adapter.music_preset = MagicMock(return_value={"ok": True, "audio_preset": "bass"})
    adapter.music_lyrics = AsyncMock(return_value={
        "ok": True, "title": "Song A", "lyrics": "la la la"})
    adapter.music_set_lyrics_sync = MagicMock(
        return_value={"ok": True, "lyrics_sync_enabled": True})
    adapter.music_timed_lyrics_available = AsyncMock(
        return_value={"ok": True, "available": False})
    adapter.music_set_block_duplicates = MagicMock(
        return_value={"ok": True, "block_duplicates": True})
    adapter.music_recommend = AsyncMock(return_value={"ok": True, "added": 3})
    adapter.search_music = AsyncMock(return_value={"ok": True, "results": [
        {"title": "Top Hit", "url": "https://www.youtube.com/watch?v=top",
         "duration": 200, "requested_by": None},
        {"title": "Second Hit", "url": "https://www.youtube.com/watch?v=two",
         "duration": 61, "requested_by": None}]})
    return adapter


class TestMusicCommand:
    @pytest.fixture
    def runner(self, tmp_path):
        return _make_runner(tmp_path)

    def _wire(self, runner, event, adapter):
        runner.adapters[event.source.platform] = adapter

    @pytest.mark.asyncio
    async def test_play_bare_youtube_url(self, runner):
        adapter = _make_music_adapter()
        event = _make_music_event("/music https://www.youtube.com/watch?v=abc")
        self._wire(runner, event, adapter)
        result = await runner._handle_music_command(event)
        assert "Song A" in result
        adapter.play_music_youtube.assert_awaited_once()
        args, _kwargs = adapter.play_music_youtube.await_args
        assert args[1] == "https://www.youtube.com/watch?v=abc"

    @pytest.mark.asyncio
    async def test_play_requires_voice_channel(self, runner):
        adapter = _make_music_adapter()
        adapter.is_in_voice_channel = MagicMock(return_value=False)
        adapter.get_user_voice_channel = AsyncMock(return_value=None)
        event = _make_music_event("/music https://www.youtube.com/watch?v=abc")
        self._wire(runner, event, adapter)
        result = await runner._handle_music_command(event)
        assert "voice channel" in result.lower()
        adapter.play_music_youtube.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_skip_queue_and_volume(self, runner):
        adapter = _make_music_adapter()
        event = _make_music_event("/music skip")
        self._wire(runner, event, adapter)
        assert "Song A" in await runner._handle_music_command(event)

        event = _make_music_event("/music queue")
        self._wire(runner, event, adapter)
        queued = await runner._handle_music_command(event)
        assert "Song B" in queued and "1:05" in queued

        event = _make_music_event("/music volume 50")
        self._wire(runner, event, adapter)
        assert "50%" in await runner._handle_music_command(event)
        assert adapter.music_set_volume.call_args.args[1] == 0.5

    @pytest.mark.asyncio
    async def test_loop_shuffle_remove_clear_and_requesters(self, runner):
        adapter = _make_music_adapter()
        event = _make_music_event("/music loop track")
        self._wire(runner, event, adapter)
        result = await runner._handle_music_command(event)
        assert "Looping the current track" in result
        assert adapter.music_loop.call_args.args == (111, "track")

        event = _make_music_event("/music loop")
        result = await runner._handle_music_command(event)
        assert "Looping" in result
        assert adapter.music_loop.call_args.args == (111, None)

        event = _make_music_event("/music shuffle")
        result = await runner._handle_music_command(event)
        assert "Shuffled 3" in result

        event = _make_music_event("/music remove 1")
        result = await runner._handle_music_command(event)
        assert "Removed #1" in result and "Song B" in result
        assert adapter.music_remove.call_args.args == (111, 1)

        event = _make_music_event("/music remove bogus")
        result = await runner._handle_music_command(event)
        assert "queue position" in result.lower()

        event = _make_music_event("/music clear")
        result = await runner._handle_music_command(event)
        assert "Cleared 2" in result

        event = _make_music_event("/music queue")
        result = await runner._handle_music_command(event)
        assert "requested by Bob" in result
        assert "Loop: track" in result

        adapter.music_loop = MagicMock(return_value={"ok": False, "error_code": "bad_loop_mode"})
        event = _make_music_event("/music loop bogus")
        result = await runner._handle_music_command(event)
        assert "Loop mode must be" in result

    @pytest.mark.asyncio
    async def test_bare_terms_search_and_play_top_match(self, runner):
        adapter = _make_music_adapter()
        event = _make_music_event("/music never gonna give you up")
        self._wire(runner, event, adapter)
        result = await runner._handle_music_command(event)
        assert "Song A" in result
        adapter.search_music.assert_awaited_once_with("never gonna give you up")
        args, kwargs = adapter.play_music_youtube.await_args
        assert args[1] == "https://www.youtube.com/watch?v=top"
        assert kwargs["play_next"] is False

    @pytest.mark.asyncio
    async def test_play_without_argument_shows_usage(self, runner):
        adapter = _make_music_adapter()
        event = _make_music_event("/music play")
        self._wire(runner, event, adapter)
        assert "Usage:" in await runner._handle_music_command(event)

    @pytest.mark.asyncio
    async def test_search_next_move(self, runner):
        adapter = _make_music_adapter()
        event = _make_music_event("/music search jazz")
        self._wire(runner, event, adapter)
        listed = await runner._handle_music_command(event)
        assert "Top Hit" in listed and "Second Hit" in listed and "3:20" in listed

        adapter.play_music_youtube = AsyncMock(return_value={
            "ok": True, "status": "queued", "added": 1, "title": "Top Hit",
            "position": 1, "queue_depth": 3})
        event = _make_music_event("/music next lofi beats")
        result = await runner._handle_music_command(event)
        assert "Up next" in result and "Top Hit" in result
        _args, kwargs = adapter.play_music_youtube.await_args
        assert kwargs["play_next"] is True

        event = _make_music_event("/music move 2 1")
        result = await runner._handle_music_command(event)
        assert "Moved" in result and "#2" in result and "#1" in result
        assert adapter.music_move.call_args.args == (111, 2, 1)

        event = _make_music_event("/music move bogus")
        result = await runner._handle_music_command(event)
        assert "queue position" in result.lower()

        adapter.search_music = AsyncMock(return_value={"ok": True, "results": []})
        event = _make_music_event("/music play zzzznope")
        result = await runner._handle_music_command(event)
        assert "No matches" in result

    @pytest.mark.asyncio
    async def test_control_improvements(self, runner):
        adapter = _make_music_adapter()
        self._wire(runner, _make_music_event("/music back"), adapter)

        async def cmd(text):
            return await runner._handle_music_command(_make_music_event(text))

        assert "Song A" in await cmd("/music back")
        assert adapter.music_back.call_args.args == (111,)
        assert "Restarted" in await cmd("/music restart")
        adapter.music_restart.assert_called_once_with(111)

        seeked = await cmd("/music seek 1:35")
        assert adapter.music_seek.call_args.args == (111, 95.0)
        assert "1:35" in seeked
        await cmd("/music seek +10")
        assert adapter.music_seek_by.call_args.args == (111, 10.0)
        await cmd("/music seek -10")
        assert adapter.music_seek_by.call_args.args == (111, -10.0)
        await cmd("/music forward")
        assert adapter.music_seek_by.call_args.args == (111, 30.0)
        await cmd("/music rewind 15")
        assert adapter.music_seek_by.call_args.args == (111, -15.0)
        assert "seek 1:30" in await cmd("/music seek bogus")

        assert "Song A" in await cmd("/music undo")
        adapter.music_undo.assert_called_once_with(111)

        assert "30:00" in await cmd("/music sleep 30")
        assert adapter.music_sleep_minutes.call_args.args == (111, 30.0)
        assert "after the current track" in await cmd("/music sleep track")
        adapter.music_sleep_after_track.assert_called_once_with(111)
        assert "off" in await cmd("/music sleep off")
        adapter.music_sleep_off.assert_called_once_with(111)
        assert "Sleep timer is off" in await cmd("/music sleep")

        now_text = await cmd("/music now")
        assert "0:12 / 3:07" in now_text and "2:55 left" in now_text
        assert "Queue finishes in ~4:00" in now_text

    @pytest.mark.asyncio
    async def test_autoplay_preset_lyrics_stats(self, runner):
        adapter = _make_music_adapter()
        self._wire(runner, _make_music_event("/music autoplay on"), adapter)

        async def cmd(text):
            return await runner._handle_music_command(_make_music_event(text))

        assert "Autoplay on" in await cmd("/music autoplay on")
        assert adapter.music_autoplay.call_args.args == (111, True)
        await cmd("/music radio off")
        assert adapter.music_autoplay.call_args.args == (111, False)
        assert "autoplay on" in await cmd("/music autoplay bogus")

        assert "bass" in await cmd("/music preset bass")
        assert adapter.music_preset.call_args.args == (111, "bass")
        assert "off" in await cmd("/music preset")

        # No timed version: no plain-text dump, sync is not enabled.
        assert "no timed" in (await cmd("/music lyrics")).lower()
        adapter.music_lyrics.assert_not_awaited()
        adapter.music_set_lyrics_sync.assert_not_called()

        # Timed version available: sync on + short reply, no dump.
        adapter.music_timed_lyrics_available = AsyncMock(
            return_value={"ok": True, "available": True})
        assert "Synced lyrics on" in await cmd("/music lyrics")
        assert adapter.music_set_lyrics_sync.call_args.args == (111, True)
        assert "Synced lyrics off" in await cmd("/music lyrics off")
        assert adapter.music_set_lyrics_sync.call_args.args == (111, False)

        assert "Duplicate blocking on" in await cmd("/music duplicates on")
        assert adapter.music_set_block_duplicates.call_args.args == (111, True)
        assert "Duplicate blocking" in await cmd("/music duplicates")
        assert "Queued 3" in await cmd("/music recommend")
        adapter.music_recommend.assert_awaited_once()
        assert adapter.music_recommend.await_args.kwargs["limit"] == 5

        stats_text = await cmd("/music stats")
        assert "3 track play" in stats_text and "Song A" in stats_text
        assert "Alice" in stats_text
        assert "Recently played" in await cmd("/music recent")

    @pytest.mark.asyncio
    async def test_error_code_mapping(self, runner):
        adapter = _make_music_adapter()
        adapter.play_music_youtube = AsyncMock(
            return_value={"ok": False, "error_code": "not_youtube"})
        event = _make_music_event("/music https://vimeo.com/1")
        self._wire(runner, event, adapter)
        assert "search by name" in await runner._handle_music_command(event)

    def test_music_registered_as_plain_command(self, runner):
        from hermes_cli.commands import resolve_command
        cmd = resolve_command("music")
        assert cmd is not None and cmd.busy_policy == "dispatch" and cmd.gateway_only
        assert "music" in runner._gateway_plain_command_handlers()

    @pytest.mark.asyncio
    async def test_bare_music_posts_panel(self, runner):
        adapter = _make_music_adapter()
        adapter.send_music_panel = AsyncMock(return_value=True)
        event = _make_music_event("/music")
        self._wire(runner, event, adapter)
        result = await runner._handle_music_command(event)
        assert result == ""  # panel post itself is the reply; no confirmation text
        adapter.send_music_panel.assert_awaited_once_with(111, 123)

    @pytest.mark.asyncio
    async def test_panel_posts_music_panel(self, runner):
        adapter = _make_music_adapter()
        adapter.send_music_panel = AsyncMock(return_value=True)
        event = _make_music_event("/music panel")
        self._wire(runner, event, adapter)
        result = await runner._handle_music_command(event)
        assert result == ""  # panel post itself is the reply; no confirmation text
        adapter.send_music_panel.assert_awaited_once_with(111, 123)

    @pytest.mark.asyncio
    async def test_panel_off_deletes_panel(self, runner):
        adapter = _make_music_adapter()
        adapter.delete_music_panel = AsyncMock(return_value=True)
        adapter.send_music_panel = AsyncMock(return_value=True)
        event = _make_music_event("/music panel off")
        self._wire(runner, event, adapter)
        result = await runner._handle_music_command(event)
        assert "deleted" in result.lower()
        adapter.delete_music_panel.assert_awaited_once_with(111)
        adapter.send_music_panel.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_panel_off_without_panel(self, runner):
        adapter = _make_music_adapter()
        adapter.delete_music_panel = AsyncMock(return_value=False)
        event = _make_music_event("/music panel off")
        self._wire(runner, event, adapter)
        result = await runner._handle_music_command(event)
        assert "no music panel" in result.lower()

    @pytest.mark.asyncio
    async def test_numpy_missing_error_mapping(self, runner):
        adapter = _make_music_adapter()
        adapter.play_music_youtube = AsyncMock(
            return_value={"ok": False, "error_code": "numpy_missing"})
        event = _make_music_event("/music https://www.youtube.com/watch?v=abc")
        self._wire(runner, event, adapter)
        assert "numpy" in await runner._handle_music_command(event)


class TestMusicNumpyGuard:
    @pytest.mark.asyncio
    async def test_play_music_youtube_without_numpy_errors_cleanly(self, monkeypatch):
        """Regression: without numpy the mixer died on its first frame and
        playback was silently absent; the adapter must refuse up front."""
        monkeypatch.setitem(sys.modules, "numpy", None)
        from plugins.platforms.discord.adapter import DiscordAdapter
        from gateway.config import Platform, PlatformConfig
        config = PlatformConfig(enabled=True, extra={})
        config.token = "fake-token"
        adapter = object.__new__(DiscordAdapter)
        adapter.platform = Platform.DISCORD
        adapter.config = config
        adapter._client = MagicMock()
        adapter._voice_mixers = {}
        adapter._music_players = {}
        adapter._voice_clients = {111: SimpleNamespace(is_connected=lambda: True)}
        adapter._voice_fx_cfg = {}
        result = await adapter.play_music_youtube(111, "https://www.youtube.com/watch?v=abc")
        assert result == {"ok": False, "error_code": "numpy_missing"}


class TestPlayMusicForUser:
    @pytest.mark.asyncio
    async def test_joins_invokers_channel_then_plays(self):
        from plugins.platforms.discord.adapter import DiscordAdapter
        from gateway.config import Platform, PlatformConfig
        config = PlatformConfig(enabled=True, extra={})
        config.token = "fake-token"
        adapter = object.__new__(DiscordAdapter)
        adapter.platform = Platform.DISCORD
        adapter.config = config
        adapter._client = MagicMock()
        adapter._voice_mixers = {}
        adapter._music_players = {}
        adapter._voice_clients = {}
        adapter._voice_fx_cfg = {}
        user_channel = SimpleNamespace(id=222, name="General")
        text_channel = SimpleNamespace(id=999, name="general")
        adapter.get_user_voice_channel = AsyncMock(return_value=user_channel)
        adapter.is_in_voice_channel = MagicMock(return_value=False)
        adapter.join_voice_channel = AsyncMock(return_value=True)
        adapter.play_music_youtube = AsyncMock(return_value={"ok": True, "status": "playing"})
        adapter.build_source = MagicMock(
            return_value=SimpleNamespace(to_dict=lambda: {"chat_id": "999"}))

        result = await adapter.play_music_for_user(
            111, "https://www.youtube.com/watch?v=abc",
            user_id=7, user_name="User", channel=text_channel)

        assert result["ok"] is True
        adapter.join_voice_channel.assert_awaited_once()
        join_kwargs = adapter.join_voice_channel.await_args.kwargs
        assert join_kwargs["text_channel_id"] == 999
        assert join_kwargs["source"] == {"chat_id": "999"}
        adapter.play_music_youtube.assert_awaited_once()


class TestMusicAdapterTier1:
    def _make_adapter(self, player, *, members):
        from plugins.platforms.discord.adapter import DiscordAdapter
        from gateway.config import Platform, PlatformConfig
        config = PlatformConfig(enabled=True, extra={})
        config.token = "fake-token"
        adapter = object.__new__(DiscordAdapter)
        adapter.platform = Platform.DISCORD
        adapter.config = config
        guild = MagicMock()
        guild.get_member.return_value = SimpleNamespace(display_name="Alice")
        adapter._client = MagicMock()
        adapter._client.get_guild.return_value = guild
        adapter._voice_mixers = {}
        adapter._music_players = {111: player}
        adapter._voice_clients = {111: SimpleNamespace(
            channel=SimpleNamespace(members=members))}
        adapter._voice_fx_cfg = {}
        return adapter

    def test_status_enriches_requester_name(self):
        player = SimpleNamespace(snapshot=lambda: {
            "current": {"title": "Song A", "requested_by": "42"},
            "paused": False, "volume": 0.9, "loop_mode": "off", "last_skipped": None,
            "queue": [{"title": "Song B", "requested_by": "42"}],
            "last_error_code": None})
        adapter = self._make_adapter(player, members=[])
        snapshot = adapter.music_status(111)
        assert snapshot["current"]["requested_by_name"] == "Alice"
        assert snapshot["queue"][0]["requested_by_name"] == "Alice"

    def test_auto_pause_when_channel_has_no_humans(self):
        mixer = MagicMock()
        player_adapter = SimpleNamespace(_voice_mixers={111: mixer})
        player = mp.MusicPlayer(player_adapter, 111)
        player.current = mp.Track(title="Song A", url="https://www.youtube.com/watch?v=a")
        channel = SimpleNamespace(members=[SimpleNamespace(bot=True)])
        adapter = self._make_adapter(player, members=channel.members)

        # A human (non-bot member) present: no pause.
        adapter._voice_clients[111].channel.members.append(SimpleNamespace(bot=False))
        adapter._pause_music_if_voice_empty(111)
        assert player.paused is False

        # Last human gone: pause, without auto-resume bookkeeping.
        adapter._voice_clients[111].channel.members.pop()
        adapter._pause_music_if_voice_empty(111)
        assert player.paused is True
        mixer.set_music_paused.assert_called_with(True)


class TestMusicAnnounce:
    def _make_announce_adapter(self, mixer, *, speech_active=False):
        base = TestMusicAdapterTier1()
        adapter = base._make_adapter(SimpleNamespace(), members=[])
        mixer.speech_active = speech_active
        adapter._voice_mixers = {111: mixer}
        adapter._voice_fx_cfg = {"music_announce_enabled": True, "speech_gain": 1.0,
                                 "lead_silence_ms": 0}
        adapter._voice_timeout_tasks = {}
        adapter._reset_voice_timeout = MagicMock()
        adapter._music_announced = {}
        return adapter

    @staticmethod
    def _fake_tts(monkeypatch, tmp_path):
        import tools.tts_tool as tts_mod

        def _fake(text=None, output_path=None, **kwargs):
            assert text and "Song A" in text
            assert "Official" not in text and "requested by" not in text.lower()
            path = output_path or str(tmp_path / "tts.mp3")
            with open(path, "wb") as fh:
                fh.write(b"fake-mp3")
            return json.dumps({"success": True, "file_path": path})

        monkeypatch.setattr(tts_mod, "text_to_speech_tool", _fake)
        from plugins.platforms.discord.adapter import _voice_mixer_module
        monkeypatch.setattr(_voice_mixer_module(), "decode_to_pcm",
                            lambda path, **kw: b"pcm-bytes")

    @pytest.mark.asyncio
    async def test_announce_speaks_track_then_dedupes(self, monkeypatch, tmp_path):
        self._fake_tts(monkeypatch, tmp_path)
        mixer = MagicMock()
        adapter = self._make_announce_adapter(mixer)
        track = {"title": "Song A (Official Video)", "url": "https://www.youtube.com/watch?v=a",
                 "requested_by": "42"}
        assert await adapter._announce_music_track(111, track) is True
        mixer.play_speech.assert_called_once()
        assert mixer.play_speech.call_args.args[0].endswith(b"pcm-bytes")
        # Loop replay of the same track is not re-announced.
        assert await adapter._announce_music_track(111, track) is False
        assert mixer.play_speech.call_count == 1

    @pytest.mark.asyncio
    async def test_announce_skips_stale_track_after_skip(self, monkeypatch, tmp_path):
        self._fake_tts(monkeypatch, tmp_path)
        mixer = MagicMock()
        adapter = self._make_announce_adapter(mixer)
        # Track was skipped during TTS synthesis: current moved on.
        adapter._music_players = {111: SimpleNamespace(
            current=SimpleNamespace(url="https://www.youtube.com/watch?v=other"))}
        track = {"title": "Song A", "url": "https://www.youtube.com/watch?v=a",
                 "requested_by": None}
        assert await adapter._announce_music_track(111, track) is False
        mixer.play_speech.assert_not_called()

    @pytest.mark.asyncio
    async def test_announce_skips_when_disabled_or_already_speaking(self, monkeypatch, tmp_path):
        self._fake_tts(monkeypatch, tmp_path)
        track = {"title": "Song A", "url": "https://www.youtube.com/watch?v=a",
                 "requested_by": None}
        mixer = MagicMock()
        adapter = self._make_announce_adapter(mixer)
        adapter._voice_fx_cfg["music_announce_enabled"] = False
        assert await adapter._announce_music_track(111, track) is False
        mixer.play_speech.assert_not_called()

        mixer2 = MagicMock()
        adapter2 = self._make_announce_adapter(mixer2, speech_active=True)
        assert await adapter2._announce_music_track(111, track) is False
        mixer2.play_speech.assert_not_called()


class TestMusicNowPlayingDisplay:
    def _make_display_adapter(self):
        base = TestMusicAdapterTier1()
        state = {"title": "Song A (Official Video)", "paused": False}

        def _snapshot():
            current = None
            if state["title"] is not None:
                current = {"title": state["title"],
                           "url": "https://www.youtube.com/watch?v=a",
                           "duration": 187, "requested_by": "42",
                           "uploader": "The Artist",
                           "thumbnail": "https://i.ytimg.com/vi/a/hqdefault.jpg"}
            return {"current": current, "paused": state["paused"], "volume": 0.9,
                    "loop_mode": "off", "last_skipped": None, "queue": [],
                    "last_error_code": None, "position_seconds": 0.0,
                    "remaining_seconds": 187.0, "queue_remaining_seconds": 187.0,
                    "sleep_remaining_seconds": None, "sleep_after_track": False}

        player = SimpleNamespace(snapshot=_snapshot)
        adapter = base._make_adapter(player, members=[])
        adapter._client = MagicMock()
        adapter._client.change_presence = AsyncMock()
        adapter._client.get_guild.return_value = MagicMock(
            get_member=lambda uid: SimpleNamespace(display_name="Alice"))
        adapter._client.user = SimpleNamespace(
            display_name="Yamato",
            display_avatar=SimpleNamespace(url="https://cdn.example/avatar.png"))
        channel = SimpleNamespace(edit=AsyncMock())
        adapter._voice_clients = {111: SimpleNamespace(channel=channel)}
        adapter._voice_fx_cfg = {}
        adapter._music_display_state = {}
        adapter._music_display_tasks = {}
        return adapter, channel, state

    @pytest.mark.asyncio
    async def test_presence_and_channel_status_follow_track(self):
        adapter, channel, state = self._make_display_adapter()
        await adapter._update_music_now_playing_display(111)
        channel.edit.assert_awaited_once_with(status="🎧 Song A")
        activity = adapter._client.change_presence.await_args.kwargs["activity"]
        assert activity is not None
        assert adapter._music_presence_name == "Song A"
        # Expanded presence: uploader details, no requester state (presence
        # is a public profile surface), media-proxy artwork refs, and
        # start/end timestamps spanning the track duration.
        assert activity.name == "Song A"
        assert activity.details == "The Artist"
        assert not activity.state
        assert activity.assets["large_image"] == (
            "mp:external/https%3A%2F%2Fi.ytimg.com%2Fvi%2Fa%2Fhqdefault.jpg")
        assert activity.assets["small_image"] == (
            "mp:external/https%3A%2F%2Fcdn.example%2Favatar.png")
        assert activity.timestamps["end"] - activity.timestamps["start"] == 187_000

        # Unchanged state is deduped — no second channel edit or presence.
        await adapter._update_music_now_playing_display(111)
        assert channel.edit.await_count == 1
        assert adapter._client.change_presence.await_count == 1

        # Paused shows the pause marker (age the throttle window first) and
        # drops the timestamps so Discord doesn't count down a paused track.
        adapter._music_display_state[111]["edited_at"] = time.monotonic() - 60
        state["paused"] = True
        await adapter._update_music_now_playing_display(111)
        channel.edit.assert_awaited_with(status="⏸ Song A")
        assert not adapter._client.change_presence.await_args.kwargs["activity"].timestamps

        # A rapid title change inside the throttle window is deferred, not sent.
        adapter._music_display_state[111]["edited_at"] = time.monotonic()
        state["title"] = "Song B"
        state["paused"] = False
        await adapter._update_music_now_playing_display(111)
        assert channel.edit.await_count == 2
        assert adapter._music_display_tasks.get(111) is not None
        for task in adapter._music_display_tasks.values():
            task.cancel()

        # Idle clears both surfaces.
        state["title"] = None
        await adapter._update_music_now_playing_display(111, _force=True)
        channel.edit.assert_awaited_with(status=None)
        assert adapter._client.change_presence.await_args.kwargs["activity"] is None

    @pytest.mark.asyncio
    async def test_display_disabled_by_config(self):
        adapter, channel, _state = self._make_display_adapter()
        adapter._voice_fx_cfg = {"music_display_enabled": False}
        await adapter._update_music_now_playing_display(111)
        channel.edit.assert_not_awaited()
        adapter._client.change_presence.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_presence_falls_back_to_other_guild_track(self):
        adapter, channel, state = self._make_display_adapter()
        state["title"] = None  # this guild is idle
        adapter._music_players = {222: SimpleNamespace(snapshot=lambda: {
            "current": {"title": "Other Song (Official Video)",
                        "url": "https://www.youtube.com/watch?v=b",
                        "duration": 90, "requested_by": None,
                        "uploader": "Someone"},
            "paused": False, "position_seconds": 10.0, "queue": []})}
        await adapter._update_music_now_playing_display(111)
        activity = adapter._client.change_presence.await_args.kwargs["activity"]
        assert activity.name == "Other Song"
        assert activity.details == "Someone"
        assert activity.timestamps["end"] - activity.timestamps["start"] == 90_000
        # The VC status line stays per-guild: idle here means no edit.
        channel.edit.assert_not_awaited()


class TestMusicPanelStaleSweep:
    @pytest.mark.asyncio
    async def test_send_music_panel_sweeps_orphaned_panels(self):
        # Orphaned panels stranded by interrupted reposts are invisible to
        # the canonical-pointer bookkeeping; posting a fresh panel sweeps
        # the bot's other panel posts out of the recent channel history.
        from plugins.platforms.discord.adapter import DiscordAdapter
        from gateway.config import Platform, PlatformConfig

        config = PlatformConfig(enabled=True, extra={})
        config.token = "fake-token"
        adapter = object.__new__(DiscordAdapter)
        adapter.platform = Platform.DISCORD
        adapter.config = config
        bot_id = 999999

        def panel_message(mid, author_id):
            return SimpleNamespace(
                id=mid,
                author=SimpleNamespace(id=author_id, bot=author_id == bot_id),
                components=[SimpleNamespace(children=[
                    SimpleNamespace(custom_id="music_panel:skip")])],
                delete=AsyncMock())

        orphan = panel_message(10, bot_id)
        keep = panel_message(11, bot_id)
        bot_text = SimpleNamespace(
            id=12, author=SimpleNamespace(id=bot_id, bot=True),
            components=[], delete=AsyncMock())
        user_panel = panel_message(13, 4242)
        history_messages = [keep, orphan, bot_text, user_panel]

        async def _history(limit=50):
            for message in history_messages:
                yield message

        new_message = SimpleNamespace(id=11, delete=AsyncMock())
        channel = SimpleNamespace(
            id=555,
            send=AsyncMock(return_value=new_message),
            history=lambda limit=50: _history(limit=limit))
        remembered = []
        fake_view = SimpleNamespace(
            remember_message=lambda gid, msg: remembered.append((gid, msg)),
            panel_message=lambda gid: None)
        adapter._music_panel_view_obj = fake_view
        adapter._music_panels = {}
        adapter._music_panel_registered = True
        adapter._client = SimpleNamespace(
            user=SimpleNamespace(id=bot_id),
            get_channel=lambda cid: channel)
        adapter.music_status = lambda gid: {
            "current": None, "queue": [], "paused": False, "volume": 0.9,
            "loop_mode": "off", "last_skipped": None}

        assert await adapter.send_music_panel(111, 555) is True
        orphan.delete.assert_awaited_once()
        keep.delete.assert_not_awaited()
        bot_text.delete.assert_not_awaited()
        user_panel.delete.assert_not_awaited()
        assert remembered == [(111, new_message)]


class TestMusicSessionRestore:
    """Gateway-restart restore: rejoin the persisted voice channel, reattach
    the panel, and auto-resume only when unpaused with a human present."""

    def _make_restore_adapter(self, tmp_path, *, paused=False, humans=True):
        from plugins.platforms.discord.adapter import DiscordAdapter
        from gateway.config import Platform, PlatformConfig

        config = PlatformConfig(enabled=True, extra={})
        config.token = "fake-token"
        adapter = object.__new__(DiscordAdapter)
        adapter.platform = Platform.DISCORD
        adapter.config = config
        bot_id = 999999

        vc = SimpleNamespace(is_connected=lambda: True, channel=None)
        members = [SimpleNamespace(id=bot_id, bot=True)]
        if humans:
            members.append(SimpleNamespace(id=42, bot=False))
        vc_channel = SimpleNamespace(
            id=777, guild=SimpleNamespace(id=111), members=members,
            connect=AsyncMock(return_value=vc))
        vc.channel = vc_channel
        text_channel = SimpleNamespace(id=555, guild=SimpleNamespace(id=111))
        panel_message = SimpleNamespace(
            id=888, delete=AsyncMock(), edit=AsyncMock(), channel=text_channel)
        text_channel.fetch_message = AsyncMock(return_value=panel_message)

        fake_player = SimpleNamespace(
            paused=paused,
            snapshot=lambda: {"current": None,
                              "queue": [{"title": "Song A"}],
                              "paused": paused},
            resume=MagicMock(return_value={"ok": True, "title": "Song A"}))
        remembered = []

        def _remain(gid, msg):
            remembered.append((gid, msg))

        fake_view = SimpleNamespace(
            panel_message=lambda gid: None,
            remember_message=_remain,
            refresh_guild=AsyncMock())
        channels = {777: vc_channel, 555: text_channel}
        adapter._client = SimpleNamespace(
            user=SimpleNamespace(id=bot_id),
            get_channel=lambda cid: channels.get(cid),
            get_guild=lambda gid: SimpleNamespace(id=gid))
        adapter._voice_clients = {}
        adapter._voice_mixers = {}
        adapter._voice_text_channels = {}
        adapter._voice_receivers = {}
        adapter._voice_listen_tasks = {}
        adapter._voice_timeout_tasks = {}
        adapter._voice_sources = {}
        adapter._voice_locks = {}
        adapter._voice_fx_cfg = {}
        adapter._music_players = {111: fake_player}
        adapter._music_panels = {"111": {"channel_id": 555, "message_id": 888}}
        adapter._music_voice_sessions = {
            "111": {"voice_channel_id": 777, "text_channel_id": 555}}
        adapter._music_state_dir = tmp_path / "discord-music"
        adapter._music_panel_view_obj = fake_view
        adapter._reset_voice_timeout = lambda gid: None
        adapter._ensure_music_mixer = AsyncMock(return_value=True)
        adapter._update_music_now_playing_display = AsyncMock()
        adapter.discard_pending_voice_input = MagicMock()
        return adapter, vc_channel, vc, fake_player, fake_view, remembered

    @pytest.mark.asyncio
    async def test_restore_rejoins_resumes_and_reattaches_panel(self, tmp_path):
        adapter, vc_channel, vc, fake_player, fake_view, remembered = \
            self._make_restore_adapter(tmp_path)
        await adapter._restore_music_sessions()
        vc_channel.connect.assert_awaited_once()
        assert adapter._voice_clients[111] is vc
        fake_player.resume.assert_called_once_with()
        adapter._ensure_music_mixer.assert_awaited_once_with(111)
        fake_view.refresh_guild.assert_awaited()
        assert [msg.id for _gid, msg in remembered] == [888]

    @pytest.mark.asyncio
    async def test_restore_stays_silent_when_paused_or_empty(self, tmp_path):
        for kwargs in ({"paused": True}, {"humans": False}):
            adapter, vc_channel, _vc, fake_player, fake_view, _rem = \
                self._make_restore_adapter(tmp_path, **kwargs)
            await adapter._restore_music_sessions()
            vc_channel.connect.assert_awaited_once()
            fake_player.resume.assert_not_called()
            fake_view.refresh_guild.assert_awaited()

    @pytest.mark.asyncio
    async def test_join_records_voice_session(self, tmp_path):
        adapter, vc_channel, _vc, _player, _view, _rem = \
            self._make_restore_adapter(tmp_path)
        adapter._music_voice_sessions = {}
        assert await adapter.join_voice_channel(vc_channel, text_channel_id=555) is True
        assert adapter._music_voice_sessions == {
            "111": {"voice_channel_id": 777, "text_channel_id": 555}}

    @pytest.mark.asyncio
    async def test_leave_clears_record_unless_teardown(self, tmp_path):
        adapter, _ch, _vc, _player, _view, _rem = self._make_restore_adapter(tmp_path)
        adapter.delete_music_panel = AsyncMock(return_value=True)

        async def _leave(close_mock):
            adapter._music_players = {111: SimpleNamespace(close=close_mock)}
            adapter._voice_clients = {111: SimpleNamespace(
                is_connected=lambda: True, is_playing=lambda: False,
                disconnect=AsyncMock())}
            adapter._voice_text_channels = {111: 555}
            await adapter.leave_voice_channel(111)

        adapter._disconnecting = False
        close1 = AsyncMock()
        await _leave(close1)
        close1.assert_awaited_once_with(teardown=False)
        assert "111" not in adapter._music_voice_sessions

        adapter._music_voice_sessions["111"] = {
            "voice_channel_id": 777, "text_channel_id": 555}
        adapter._disconnecting = True
        close2 = AsyncMock()
        await _leave(close2)
        close2.assert_awaited_once_with(teardown=True)
        assert adapter._music_voice_sessions["111"]["voice_channel_id"] == 777

    @pytest.mark.asyncio
    async def test_resume_for_user_joins_clicker_vc(self, tmp_path):
        adapter, vc_channel, vc, fake_player, _view, _rem = \
            self._make_restore_adapter(tmp_path)
        adapter.get_user_voice_channel = AsyncMock(return_value=vc_channel)
        adapter.build_source = MagicMock(
            return_value=SimpleNamespace(to_dict=lambda: {"chat_id": "555"}))
        result = await adapter.resume_music_for_user(
            111, 1, user_name="User",
            channel=SimpleNamespace(id=555, name="general"))
        assert result["ok"] is True
        vc_channel.connect.assert_awaited_once()
        assert adapter._voice_clients[111] is vc
        assert adapter._music_voice_sessions["111"]["voice_channel_id"] == 777
        fake_player.resume.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_resume_for_user_not_in_voice(self, tmp_path):
        adapter, vc_channel, _vc, fake_player, _view, _rem = \
            self._make_restore_adapter(tmp_path)
        adapter.get_user_voice_channel = AsyncMock(return_value=None)
        result = await adapter.resume_music_for_user(
            111, 1, channel=SimpleNamespace(id=555, name="general"))
        assert result == {"ok": False, "error_code": "not_in_voice"}
        vc_channel.connect.assert_not_awaited()
        fake_player.resume.assert_not_called()

    @pytest.mark.asyncio
    async def test_adopt_dragged_session_restores(self, tmp_path):
        adapter, vc_channel, _vc, fake_player, _view, _rem = \
            self._make_restore_adapter(tmp_path)
        assert adapter._has_music_footprint(111) is True
        await adapter._adopt_music_voice_session(111)
        vc_channel.connect.assert_awaited_once()
        fake_player.resume.assert_called_once_with()
        # No music footprint: nothing to adopt (panel cleared, no live
        # player, no state file in the temp music dir).
        adapter._music_panels = {}
        adapter._music_players = {}
        assert adapter._has_music_footprint(111) is False
