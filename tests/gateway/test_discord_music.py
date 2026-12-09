"""Tests for /music YouTube playback: URL validation, the mixer's streaming
music child, the per-guild MusicPlayer queue, and the gateway /music handler.

No network and no real ffmpeg: yt-dlp resolution is monkeypatched and the
ffmpeg producer is a fake subprocess streaming constant PCM from BytesIO.
"""

import contextlib
import io
import os
import struct
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

_DISCORD_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "plugins", "platforms", "discord",
)
if _DISCORD_DIR not in sys.path:
    sys.path.insert(0, _DISCORD_DIR)

import music_player as mp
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
        assert mp.normalize_youtube_url(raw) == (expected, is_playlist)

    @pytest.mark.parametrize("raw,code", [
        ("https://vimeo.com/12345", "not_youtube"),
        ("https://example.com/watch?v=x", "not_youtube"),
        ("https://www.youtube.com/feed/subscriptions", "bad_url"),
        ("https://www.youtube.com/playlist", "bad_url"),
        ("ftp://www.youtube.com/watch?v=x", "bad_url"),
        ("", "bad_url"),
    ])
    def test_invalid_links_rejected(self, raw, code):
        with pytest.raises(mp.MusicPlaybackError) as exc:
            mp.normalize_youtube_url(raw)
        assert exc.value.code == code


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
        assert player.snapshot() == {"current": None, "paused": False, "volume": player.volume,
                                     "queue": [], "loop_mode": "off", "last_skipped": None,
                                     "last_error_code": None}

    @pytest.mark.asyncio
    async def test_enqueue_rejects_non_youtube(self, fake_player_env):
        player, _adapter = fake_player_env
        with pytest.raises(mp.MusicPlaybackError) as exc:
            await player.enqueue("https://vimeo.com/123")
        assert exc.value.code == "not_youtube"

    def test_ffmpeg_argv_normalizes_loudness(self):
        argv = mp.build_ffmpeg_argv("ffmpeg", "https://stream.example/x")
        assert mp.LOUDNORM_FILTER in argv
        assert "loudnorm" in mp.LOUDNORM_FILTER
        assert argv[argv.index("-af") + 1] == mp.LOUDNORM_FILTER
        assert argv[-1] == "pipe:1"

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
        "queue": [{"title": "Song B", "url": "https://www.youtube.com/watch?v=b",
                   "duration": 65, "requested_by_name": "Bob"}]})
    adapter.music_set_volume = MagicMock(return_value={"ok": True, "volume": 0.5})
    adapter.music_loop = MagicMock(return_value={"ok": True, "loop_mode": "track"})
    adapter.music_shuffle = MagicMock(return_value={"ok": True, "count": 3})
    adapter.music_remove = MagicMock(return_value={"ok": True, "title": "Song B", "position": 1})
    adapter.music_clear = MagicMock(return_value={"ok": True, "cleared": 2})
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
    async def test_unknown_verb_shows_usage(self, runner):
        adapter = _make_music_adapter()
        event = _make_music_event("/music frobnicate")
        self._wire(runner, event, adapter)
        assert "/music <youtube url>" in await runner._handle_music_command(event)

    @pytest.mark.asyncio
    async def test_error_code_mapping(self, runner):
        adapter = _make_music_adapter()
        adapter.play_music_youtube = AsyncMock(
            return_value={"ok": False, "error_code": "not_youtube"})
        event = _make_music_event("/music https://vimeo.com/1")
        self._wire(runner, event, adapter)
        assert "only plays YouTube URLs" in await runner._handle_music_command(event)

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
        assert "panel" in result.lower()
        adapter.send_music_panel.assert_awaited_once_with(111, 123)

    @pytest.mark.asyncio
    async def test_panel_posts_music_panel(self, runner):
        adapter = _make_music_adapter()
        adapter.send_music_panel = AsyncMock(return_value=True)
        event = _make_music_event("/music panel")
        self._wire(runner, event, adapter)
        result = await runner._handle_music_command(event)
        assert "panel" in result.lower()
        adapter.send_music_panel.assert_awaited_once_with(111, 123)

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


# =====================================================================
# Interactive music panel (buttons + URL modal)
# =====================================================================

@pytest.fixture(scope="module")
def panel_mod():
    real_discord = sys.modules.get("discord")
    if real_discord is None or not isinstance(getattr(real_discord, "__file__", None), str):
        pytest.skip("discord.py not installed")
    import music_panel as mpn
    return mpn


def _make_panel_adapter(allowed=True):
    adapter = SimpleNamespace()
    adapter._is_allowed_user = lambda uid, guild=None, is_dm=False: allowed
    adapter.music_status = lambda gid: {
        "current": {"title": "Song A", "url": "https://www.youtube.com/watch?v=a", "duration": 187,
                    "requested_by_name": "Alice"},
        "paused": False, "volume": 0.9, "loop_mode": "off", "last_skipped": None,
        "queue": [{"title": "Song B", "url": "https://www.youtube.com/watch?v=b", "duration": 65,
                   "requested_by_name": "Bob"}]}
    adapter.music_skip = AsyncMock(return_value={"ok": True, "title": "Song A"})
    adapter.music_pause = MagicMock(return_value={"ok": True, "title": "Song A"})
    adapter.music_resume = MagicMock(return_value={"ok": True, "title": "Song A"})
    adapter.music_stop = AsyncMock(return_value={"ok": True, "cleared": 2})
    adapter.music_set_volume = MagicMock(return_value={"ok": True, "volume": 0.5})
    adapter.music_loop = MagicMock(return_value={"ok": True, "loop_mode": "track"})
    adapter.music_shuffle = MagicMock(return_value={"ok": True, "count": 2})
    adapter.music_clear = MagicMock(return_value={"ok": True, "cleared": 2})
    adapter.leave_voice_channel = AsyncMock()
    adapter.play_music_for_user = AsyncMock(return_value={
        "ok": True, "status": "playing", "added": 1, "title": "Song A", "position": 0})
    return adapter


def _make_panel_interaction():
    return SimpleNamespace(
        guild=SimpleNamespace(id=111),
        user=SimpleNamespace(id=1, display_name="User"),
        channel=SimpleNamespace(id=999, name="general"),
        message=SimpleNamespace(edit=AsyncMock()),
        response=SimpleNamespace(send_message=AsyncMock(), send_modal=AsyncMock()),
    )


def _panel_child(view, custom_id):
    return next(c for c in view.children if c.custom_id == custom_id)


class TestMusicPanel:
    @pytest.mark.asyncio
    async def test_skip_button_runs_action_and_refreshes(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:skip").callback(interaction)
        adapter.music_skip.assert_awaited_once_with(111)
        assert "Song A" in interaction.response.send_message.await_args.args[0]
        interaction.message.edit.assert_awaited()

    @pytest.mark.asyncio
    async def test_unauthorized_click_is_refused(self, panel_mod):
        adapter = _make_panel_adapter(allowed=False)
        view = panel_mod.build_music_panel_view(adapter)
        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:skip").callback(interaction)
        adapter.music_skip.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_play_button_opens_url_modal(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:play").callback(interaction)
        interaction.response.send_modal.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_volume_select_sets_volume(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        interaction = _make_panel_interaction()
        select = _panel_child(view, "music_panel:volume")
        select._values = ["50"]
        await select.callback(interaction)
        assert adapter.music_set_volume.call_args.args[1] == 0.5

    @pytest.mark.asyncio
    async def test_url_modal_submit_plays_for_user(self, panel_mod):
        adapter = _make_panel_adapter()
        modal = panel_mod.MusicUrlModal(adapter)
        modal.url_input._value = "https://www.youtube.com/watch?v=abc"
        interaction = _make_panel_interaction()
        await modal.on_submit(interaction)
        adapter.play_music_for_user.assert_awaited_once()
        args, kwargs = adapter.play_music_for_user.await_args
        assert args[1] == "https://www.youtube.com/watch?v=abc"
        assert kwargs["user_id"] == 1

    def test_panel_embed_shows_now_playing(self, panel_mod):
        embed = panel_mod.build_music_panel_embed(_make_panel_adapter(), 111)
        assert "Song A" in embed.description
        assert "Song B" in embed.description
        assert "requested by Alice" in embed.description
        assert "requested by Bob" in embed.description

    @pytest.mark.asyncio
    async def test_loop_shuffle_clear_buttons(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:loop").callback(interaction)
        adapter.music_loop.assert_called_once_with(111)
        assert "Looping" in interaction.response.send_message.await_args.args[0]

        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:shuffle").callback(interaction)
        adapter.music_shuffle.assert_called_once_with(111)
        assert "Shuffled 2" in interaction.response.send_message.await_args.args[0]

        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:clear").callback(interaction)
        adapter.music_clear.assert_called_once_with(111)
        assert "Cleared 2" in interaction.response.send_message.await_args.args[0]

    @pytest.mark.asyncio
    async def test_refresh_guild_edits_remembered_panel(self, panel_mod):
        adapter = _make_panel_adapter()
        adapter.music_status = lambda gid: {
            "current": {"title": "Song C", "url": "https://www.youtube.com/watch?v=c",
                        "duration": 10, "requested_by_name": "Carol"},
            "paused": False, "volume": 0.5, "loop_mode": "queue",
            "last_skipped": {"title": "Song Bad", "error_code": "extract_failed"},
            "queue": []}
        view = panel_mod.build_music_panel_view(adapter)
        message = SimpleNamespace(edit=AsyncMock())
        view.remember_message(111, message)
        await view.refresh_guild(111)
        message.edit.assert_awaited_once()
        description = message.edit.await_args.kwargs["embed"].description
        assert "Song C" in description
        assert "requested by Carol" in description
        assert "Loop: queue" in description
        assert "Last skipped" in description and "Song Bad" in description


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
