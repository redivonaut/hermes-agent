"""Interactive /music panel tests (buttons, More view, modals, repost).

Split out of test_discord_music.py so each test file stays under the
2,000-line health cap. Shared player/adapter fixtures stay with the main
music test file; this file carries its own panel adapter/interaction
helpers."""

import asyncio
import os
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


# =====================================================================
# Interactive music panel (buttons + URL modal)
# =====================================================================

@pytest.fixture(scope="module")
def panel_mod():
    # Import discord.py ourselves: standalone runs of this file have no
    # earlier test module to populate sys.modules first. A mock discord
    # (no __file__) installed by another test module still skips.
    try:
        import discord
    except ImportError:
        pytest.skip("discord.py not installed")
    if not isinstance(getattr(discord, "__file__", None), str):
        pytest.skip("discord.py not installed")
    import music_panel as mpn
    return mpn


def _make_panel_adapter(allowed=True):
    adapter = SimpleNamespace()
    adapter._is_allowed_user = lambda uid, guild=None, is_dm=False: allowed
    adapter.music_status = lambda gid: {
        "current": {"title": "Song A (Official Video)", "url": "https://www.youtube.com/watch?v=a",
                    "duration": 187, "requested_by_name": "Alice",
                    "thumbnail": "https://i.ytimg.com/vi/a/hqdefault.jpg"},
        "paused": False, "volume": 0.9, "loop_mode": "off", "last_skipped": None,
        "position_seconds": 65.0, "remaining_seconds": 122.0,
        "queue_remaining_seconds": 187.0, "sleep_remaining_seconds": None,
        "sleep_after_track": False, "autoplay_enabled": True, "audio_preset": "bass",
        "lyrics_sync_enabled": False, "lyrics_state": "off", "lyrics_window": [],
        "block_duplicates": True,
        "queue": [{"title": "[MV] Song B", "url": "https://www.youtube.com/watch?v=b", "duration": 65,
                   "requested_by_name": "Bob"}],
        "stats": {"total_plays": 3,
                  "top_tracks": [{"title": "Song A", "url": "https://www.youtube.com/watch?v=a",
                                  "count": 2}],
                  "by_requester": [{"requested_by": "1", "requested_by_name": "Alice",
                                    "count": 3}],
                  "recent": [{"title": "Song A", "url": "https://www.youtube.com/watch?v=a",
                              "requested_by_name": "Alice"}]}}
    adapter.music_skip = AsyncMock(return_value={"ok": True, "title": "Song A"})
    adapter.music_pause = MagicMock(return_value={"ok": True, "title": "Song A"})
    adapter.music_resume = MagicMock(return_value={"ok": True, "title": "Song A"})
    adapter.music_stop = AsyncMock(return_value={"ok": True, "cleared": 2})
    adapter.music_set_volume = MagicMock(return_value={"ok": True, "volume": 0.5})
    adapter.music_loop = MagicMock(return_value={"ok": True, "loop_mode": "track"})
    adapter.music_shuffle = MagicMock(return_value={"ok": True, "count": 2})
    adapter.music_clear = MagicMock(return_value={"ok": True, "cleared": 2})
    adapter.music_back = MagicMock(return_value={
        "ok": True, "title": "Song A", "restarted": False})
    adapter.music_restart = MagicMock(return_value={
        "ok": True, "title": "Song A", "restarted": True})
    adapter.music_undo = MagicMock(return_value={"ok": True, "title": "Song A"})
    adapter.music_seek_by = MagicMock(return_value={
        "ok": True, "title": "Song A", "position_seconds": 75.0})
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
    adapter.music_set_block_duplicates = MagicMock(
        return_value={"ok": True, "block_duplicates": True})
    adapter.leave_voice_channel = AsyncMock()
    adapter.play_music_for_user = AsyncMock(return_value={
        "ok": True, "status": "playing", "added": 1, "title": "Song A", "position": 0})
    adapter.search_music = AsyncMock(return_value={"ok": True, "results": [
        {"title": "Top Hit", "url": "https://www.youtube.com/watch?v=top", "duration": 200},
        {"title": "Second Hit", "url": "https://www.youtube.com/watch?v=two", "duration": 61}]})
    return adapter


def _make_panel_interaction():
    return SimpleNamespace(
        guild=SimpleNamespace(id=111),
        user=SimpleNamespace(id=1, display_name="User"),
        channel=SimpleNamespace(id=999, name="general"),
        message=SimpleNamespace(edit=AsyncMock()),
        response=SimpleNamespace(send_message=AsyncMock(), send_modal=AsyncMock(),
                                 defer=AsyncMock()),
        followup=SimpleNamespace(send=AsyncMock()),
    )


def _panel_child(view, custom_id):
    return next(c for c in view.children if c.custom_id == custom_id)


def _reply_text(interaction):
    """Text of a panel reply: deferred actions answer via followup, immediate
    ones via the initial response."""
    if interaction.followup.send.await_count:
        return interaction.followup.send.await_args.args[0]
    return interaction.response.send_message.await_args.args[0]


def _reply_kwargs(interaction):
    if interaction.followup.send.await_count:
        return interaction.followup.send.await_args.kwargs
    return interaction.response.send_message.await_args.kwargs


class TestMusicPanel:
    @pytest.mark.asyncio
    async def test_skip_button_runs_action_and_refreshes(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:skip").callback(interaction)
        adapter.music_skip.assert_awaited_once_with(111)
        # Slow actions defer first (Discord's ~3s window), then reply via followup.
        interaction.response.defer.assert_awaited_once_with(ephemeral=True)
        interaction.followup.send.assert_awaited_once()
        assert "Song A" in _reply_text(interaction)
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
    async def test_volume_button_opens_modal_and_sets_volume(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:volume").callback(interaction)
        interaction.response.send_modal.assert_awaited_once()
        modal_arg = interaction.response.send_modal.await_args.args[0]
        assert isinstance(modal_arg, panel_mod.MusicVolumeModal)

        modal = panel_mod.MusicVolumeModal(adapter, view)
        modal.percent_input._value = "50"
        interaction = _make_panel_interaction()
        await modal.on_submit(interaction)
        assert adapter.music_set_volume.call_args.args == (111, 0.5)
        assert "50%" in _reply_text(interaction)

    @pytest.mark.asyncio
    async def test_sleep_button_opens_modal_and_sets_timer(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:sleep").callback(interaction)
        interaction.response.send_modal.assert_awaited_once()
        modal_arg = interaction.response.send_modal.await_args.args[0]
        assert isinstance(modal_arg, panel_mod.MusicSleepModal)

        modal = panel_mod.MusicSleepModal(adapter, view)
        modal.value_input._value = "30"
        interaction = _make_panel_interaction()
        await modal.on_submit(interaction)
        assert adapter.music_sleep_minutes.call_args.args == (111, 30.0)
        assert "30:00" in _reply_text(interaction)

        modal = panel_mod.MusicSleepModal(adapter, view)
        modal.value_input._value = "track"
        await modal.on_submit(_make_panel_interaction())
        adapter.music_sleep_after_track.assert_called_once_with(111)

    @pytest.mark.asyncio
    async def test_autoplay_preset_lyrics_stats_buttons(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        more = panel_mod.MusicMoreView(adapter, view)

        interaction = _make_panel_interaction()
        await _panel_child(more, "music_panel:autoplay").callback(interaction)
        adapter.music_autoplay.assert_called_once_with(111, None)
        assert "Autoplay on" in _reply_text(interaction)

        interaction = _make_panel_interaction()
        await _panel_child(more, "music_panel:preset").callback(interaction)
        adapter.music_preset.assert_called_once_with(111, None)
        assert "bass" in _reply_text(interaction)

        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:lyrics").callback(interaction)
        adapter.music_set_lyrics_sync.assert_called_once_with(111, True)
        adapter.music_lyrics.assert_not_called()
        assert "Synced lyrics on" in _reply_text(interaction)

        interaction = _make_panel_interaction()
        await _panel_child(more, "music_panel:stats").callback(interaction)
        assert "3 track play" in _reply_text(interaction)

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

    @pytest.mark.asyncio
    async def test_search_and_next_buttons_open_modals(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:search").callback(interaction)
        search_modal = interaction.response.send_modal.await_args.args[0]
        assert isinstance(search_modal, panel_mod.MusicSearchModal)

        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:next").callback(interaction)
        next_modal = interaction.response.send_modal.await_args.args[0]
        assert next_modal._play_next is True

    @pytest.mark.asyncio
    async def test_search_modal_picker_plays_chosen_track(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        modal = panel_mod.MusicSearchModal(adapter, view)
        modal.query_input._value = "jazz"
        interaction = _make_panel_interaction()
        await modal.on_submit(interaction)
        adapter.search_music.assert_awaited_once_with("jazz", limit=25)
        picker = _reply_kwargs(interaction)["view"]
        assert isinstance(picker, panel_mod.MusicSearchView)
        select = picker.children[0]
        assert [o.value for o in select.options] == [
            "https://www.youtube.com/watch?v=top",
            "https://www.youtube.com/watch?v=two"]

        interaction2 = _make_panel_interaction()
        interaction2.data = {"values": ["https://www.youtube.com/watch?v=two"]}
        await select.callback(interaction2)
        adapter.play_music_for_user.assert_awaited_once()
        args, kwargs = adapter.play_music_for_user.await_args
        assert args[0] == 111 and args[1] == "https://www.youtube.com/watch?v=two"
        assert kwargs["user_id"] == 1

    @pytest.mark.asyncio
    async def test_search_picker_paginates_results(self, panel_mod):
        adapter = _make_panel_adapter()
        results = [{"title": f"Song {i}",
                    "url": f"https://www.youtube.com/watch?v={i}",
                    "duration": 60 + i} for i in range(1, 13)]
        picker = panel_mod.MusicSearchView(adapter, None, results, guild_id=111)
        select = picker.children[0]
        assert [o.label for o in select.options] == [f"Song {i}" for i in range(1, 6)]
        prev = _panel_child(picker, "music_search:prev")
        nxt = _panel_child(picker, "music_search:next")
        assert prev.disabled is True and nxt.disabled is False

        interaction = _make_panel_interaction()
        interaction.response.edit_message = AsyncMock()
        await nxt.callback(interaction)
        assert [o.label for o in select.options] == [f"Song {i}" for i in range(6, 11)]
        interaction.response.edit_message.assert_awaited_once()
        assert prev.disabled is False and nxt.disabled is False

        await nxt.callback(interaction)
        assert [o.label for o in select.options] == ["Song 11", "Song 12"]
        assert nxt.disabled is True and prev.disabled is False

        await prev.callback(interaction)
        assert select.options[0].label == "Song 6"

    @pytest.mark.asyncio
    async def test_next_modal_submit_plays_next(self, panel_mod):
        adapter = _make_panel_adapter()
        modal = panel_mod.MusicUrlModal(adapter, play_next=True)
        modal.url_input._value = "https://www.youtube.com/watch?v=abc"
        interaction = _make_panel_interaction()
        await modal.on_submit(interaction)
        _args, kwargs = adapter.play_music_for_user.await_args
        assert kwargs["play_next"] is True

    def test_panel_embed_shows_now_playing(self, panel_mod):
        embed = panel_mod.build_music_panel_embed(_make_panel_adapter(), 111)
        assert "Song A" in embed.description
        assert "Song B" in embed.description
        assert "requested by Alice" in embed.description
        assert "requested by Bob" in embed.description
        assert "[1:05]" in embed.description and "[3:07]" in embed.description
        assert "2:02 left" in embed.description and "●" in embed.description
        assert "● NOW PLAYING" in embed.description and "```" in embed.description
        assert "Queue finishes in ~3:07" in embed.description
        assert "AUTOPLAY ON" in embed.description
        assert "PRESET BASS" in embed.description and "VOL 90%" in embed.description
        assert "[Song A](https://www.youtube.com/watch?v=a)" in embed.description
        assert "[Song B](https://www.youtube.com/watch?v=b)" in embed.description
        assert "(Official Video)" not in embed.description
        assert "[MV]" not in embed.description and "\\[" not in embed.description
        assert embed.image.url == "https://i.ytimg.com/vi/a/hqdefault.jpg"
        assert not embed.thumbnail.url

    @pytest.mark.asyncio
    async def test_lyrics_button_toggles_sync_off(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        original_status = adapter.music_status
        adapter.music_status = lambda gid: {**original_status(gid),
                                            "lyrics_sync_enabled": True}
        view._sync_dynamic_controls(111)
        assert (_panel_child(view, "music_panel:lyrics").style
                == panel_mod.discord.ButtonStyle.success)
        adapter.music_set_lyrics_sync = MagicMock(
            return_value={"ok": True, "lyrics_sync_enabled": False})
        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:lyrics").callback(interaction)
        adapter.music_set_lyrics_sync.assert_called_once_with(111, False)
        assert "Synced lyrics off" in _reply_text(interaction)

    @pytest.mark.asyncio
    async def test_dupes_button_toggles_block_duplicates(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        more = panel_mod.MusicMoreView(adapter, view)
        adapter.music_set_block_duplicates = MagicMock(
            return_value={"ok": True, "block_duplicates": False})
        interaction = _make_panel_interaction()
        await _panel_child(more, "music_panel:block_duplicates").callback(interaction)
        # Fake snapshot has block_duplicates on, so the click turns it off.
        adapter.music_set_block_duplicates.assert_called_once_with(111, False)
        assert "Duplicate blocking off" in _reply_text(interaction)

    def test_panel_embed_shows_synced_lyrics_window(self, panel_mod):
        adapter = _make_panel_adapter()
        original_status = adapter.music_status

        def status_with(**extra):
            return lambda gid: {**original_status(gid), **extra}

        adapter.music_status = status_with(
            lyrics_sync_enabled=True, lyrics_state="synced",
            lyrics_window=[{"text": "previous line", "current": False},
                           {"text": "sing [along] now", "current": True},
                           {"text": "next line", "current": False}])
        embed = panel_mod.build_music_panel_embed(adapter, 111)
        # One line only: the current lyric, no header/context lines.
        assert "▶ sing [along] now" in embed.description
        assert "previous line" not in embed.description
        assert "next line" not in embed.description
        assert "SYNCED LYRICS" not in embed.description

        adapter.music_status = status_with(
            lyrics_sync_enabled=True, lyrics_state="pending", lyrics_window=[])
        embed = panel_mod.build_music_panel_embed(adapter, 111)
        assert "loading synced lyrics" in embed.description

        adapter.music_status = status_with(
            lyrics_sync_enabled=True, lyrics_state="unavailable", lyrics_window=[])
        embed = panel_mod.build_music_panel_embed(adapter, 111)
        assert "no synced lyrics" in embed.description

        adapter.music_status = status_with(
            lyrics_sync_enabled=False, lyrics_state="off",
            lyrics_window=[{"text": "hidden line", "current": True}])
        embed = panel_mod.build_music_panel_embed(adapter, 111)
        assert "hidden line" not in embed.description

    def test_modal_labels_fit_discord_limits(self, panel_mod):
        # Regression: a >45-char TextInput label makes Discord reject the
        # whole modal (400 Invalid Form Body), silently killing the button.
        adapter = _make_panel_adapter()
        for modal in (panel_mod.MusicUrlModal(adapter),
                      panel_mod.MusicUrlModal(adapter, play_next=True),
                      panel_mod.MusicSearchModal(adapter),
                      panel_mod.MusicVolumeModal(adapter),
                      panel_mod.MusicSleepModal(adapter)):
            assert 1 <= len(modal.title) <= 45
            for child in modal.children:
                assert 1 <= len(child.label) <= 45

    def test_panel_rows_are_grouped(self, panel_mod):
        view = panel_mod.build_music_panel_view(_make_panel_adapter())
        rows = {c.custom_id: c.row for c in view.children}
        assert rows["music_panel:play"] == 0 and rows["music_panel:queue"] == 0
        assert rows["music_panel:volume"] == 0
        assert rows["music_panel:back"] == 1 and rows["music_panel:skip"] == 1
        assert rows["music_panel:lyrics"] == 1 and rows["music_panel:sleep"] == 1
        assert rows["music_panel:seek_back10"] == 2 and rows["music_panel:undo"] == 2
        assert rows["music_panel:more"] == 2
        # Secondary controls live behind More, not on the persistent panel.
        for custom_id in ("music_panel:resume", "music_panel:restart",
                          "music_panel:loop", "music_panel:shuffle",
                          "music_panel:autoplay", "music_panel:preset",
                          "music_panel:stats", "music_panel:block_duplicates",
                          "music_panel:clear",
                          "music_panel:stop", "music_panel:leave"):
            assert custom_id not in rows
        first_row = [c.custom_id for c in view.children if c.row == 0]
        assert first_row == ["music_panel:play", "music_panel:search",
                             "music_panel:next", "music_panel:queue",
                             "music_panel:volume"]
        components = view.to_components()
        assert [len(row["components"]) for row in components] == [5, 5, 4]

    def test_more_view_layout_and_sync(self, panel_mod):
        adapter = _make_panel_adapter()
        more = panel_mod.MusicMoreView(adapter)
        components = more.to_components()
        assert [len(row["components"]) for row in components] == [5, 5, 1]
        assert {c.custom_id for c in more.children} == {
            "music_panel:restart", "music_panel:loop", "music_panel:shuffle",
            "music_panel:autoplay", "music_panel:preset", "music_panel:stats",
            "music_panel:block_duplicates", "music_panel:clear",
            "music_panel:stop", "music_panel:leave", "music_panel:panel_delete"}
        more._sync(111)
        autoplay = _panel_child(more, "music_panel:autoplay")
        assert autoplay.style == panel_mod.discord.ButtonStyle.success
        assert _panel_child(more, "music_panel:preset").label == "Bass"
        assert _panel_child(more, "music_panel:restart").disabled is False
        assert (_panel_child(more, "music_panel:block_duplicates").style
                == panel_mod.discord.ButtonStyle.success)

        adapter.music_status = lambda gid: {
            "current": None, "paused": False, "volume": 0.5, "loop_mode": "off",
            "last_skipped": None, "queue": [], "autoplay_enabled": False,
            "audio_preset": "off", "stats": {}}
        more._sync(111)
        assert _panel_child(more, "music_panel:restart").disabled is True
        autoplay = _panel_child(more, "music_panel:autoplay")
        assert autoplay.style == panel_mod.discord.ButtonStyle.secondary
        assert _panel_child(more, "music_panel:preset").label == "Preset"
        assert (_panel_child(more, "music_panel:block_duplicates").style
                == panel_mod.discord.ButtonStyle.secondary)

    @pytest.mark.asyncio
    async def test_more_button_opens_ephemeral_more_view(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:more").callback(interaction)
        interaction.response.send_message.assert_awaited_once()
        kwargs = interaction.response.send_message.await_args.kwargs
        assert kwargs["ephemeral"] is True
        assert isinstance(kwargs["view"], panel_mod.MusicMoreView)

    def test_panel_controls_sync_with_state(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        view._sync_dynamic_controls(111)
        toggle = _panel_child(view, "music_panel:pause")
        assert toggle.disabled is False
        assert toggle.label == "Pause"
        assert toggle.style == panel_mod.discord.ButtonStyle.secondary
        assert _panel_child(view, "music_panel:skip").disabled is False
        assert _panel_child(view, "music_panel:lyrics").disabled is False

        original_status = adapter.music_status
        adapter.music_status = lambda gid: {**original_status(gid), "paused": True}
        view._sync_dynamic_controls(111)
        toggle = _panel_child(view, "music_panel:pause")
        assert toggle.disabled is False
        assert toggle.label == "Resume"
        assert toggle.style == panel_mod.discord.ButtonStyle.success

        adapter.music_status = lambda gid: {
            "current": None, "paused": False, "volume": 0.5, "loop_mode": "off",
            "last_skipped": None, "queue": [], "autoplay_enabled": False,
            "audio_preset": "off", "stats": {}}
        view._sync_dynamic_controls(111)
        assert _panel_child(view, "music_panel:skip").disabled is True
        assert _panel_child(view, "music_panel:pause").disabled is True
        assert _panel_child(view, "music_panel:sleep").disabled is True

    @pytest.mark.asyncio
    async def test_pause_toggle_pauses_and_resumes(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)

        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:pause").callback(interaction)
        adapter.music_pause.assert_called_once_with(111)
        adapter.music_resume.assert_not_called()
        assert "Paused" in _reply_text(interaction)

        original_status = adapter.music_status
        adapter.music_status = lambda gid: {**original_status(gid), "paused": True}
        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:pause").callback(interaction)
        adapter.music_resume.assert_called_once_with(111)
        assert "Resumed" in _reply_text(interaction)

    def test_restored_queue_syncs_resume_toggle(self, panel_mod):
        # Post-restart: no current track, but a restored queue is waiting —
        # the toggle must offer Resume (start the queue head), not sit
        # disabled as Pause.
        adapter = _make_panel_adapter()
        original_status = adapter.music_status
        adapter.music_status = lambda gid: {
            **original_status(gid), "current": None, "paused": False,
            "queue": [{"title": "Restored Song",
                       "url": "https://www.youtube.com/watch?v=r",
                       "duration": 10, "requested_by_name": "Alice"}]}
        view = panel_mod.build_music_panel_view(adapter)
        view._sync_dynamic_controls(111)
        toggle = _panel_child(view, "music_panel:pause")
        assert toggle.disabled is False
        assert toggle.label == "Resume"
        assert toggle.style == panel_mod.discord.ButtonStyle.success
        # Playback-only controls still require a loaded track.
        assert _panel_child(view, "music_panel:skip").disabled is True

    @pytest.mark.asyncio
    async def test_pause_toggle_starts_restored_queue(self, panel_mod):
        adapter = _make_panel_adapter()
        original_status = adapter.music_status
        adapter.music_status = lambda gid: {
            **original_status(gid), "current": None, "paused": False,
            "queue": [{"title": "Restored Song",
                       "url": "https://www.youtube.com/watch?v=r",
                       "duration": 10, "requested_by_name": "Alice"}]}
        view = panel_mod.build_music_panel_view(adapter)
        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:pause").callback(interaction)
        adapter.music_resume.assert_called_once_with(111)
        adapter.music_pause.assert_not_called()
        assert "Resumed" in _reply_text(interaction)

    @pytest.mark.asyncio
    async def test_pause_toggle_resume_joins_clicker_vc(self, panel_mod):
        # Resume must join the clicker's VC when the bot has no live
        # connection/mixer (restored queue, or bot dragged into the VC by
        # hand) — like play, it goes through resume-for-user when available.
        adapter = _make_panel_adapter()
        adapter.resume_music_for_user = AsyncMock(
            return_value={"ok": True, "title": "Restored Song"})
        original_status = adapter.music_status
        adapter.music_status = lambda gid: {
            **original_status(gid), "current": None, "paused": False,
            "queue": [{"title": "Restored Song",
                       "url": "https://www.youtube.com/watch?v=r",
                       "duration": 10, "requested_by_name": "Alice"}]}
        view = panel_mod.build_music_panel_view(adapter)
        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:pause").callback(interaction)
        adapter.resume_music_for_user.assert_awaited_once()
        args, kwargs = adapter.resume_music_for_user.await_args
        assert args == (111, 1)
        assert kwargs["channel"] is interaction.channel
        adapter.music_resume.assert_not_called()
        assert "Resumed" in _reply_text(interaction)

    @pytest.mark.asyncio
    async def test_control_buttons(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)

        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:back").callback(interaction)
        adapter.music_back.assert_called_once_with(111)
        assert "Song A" in _reply_text(interaction)

        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:seek_fwd10").callback(interaction)
        assert adapter.music_seek_by.call_args.args == (111, 10.0)
        assert "1:15" in _reply_text(interaction)

        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:seek_back10").callback(interaction)
        assert adapter.music_seek_by.call_args.args == (111, -10.0)

        interaction = _make_panel_interaction()
        await _panel_child(view, "music_panel:undo").callback(interaction)
        adapter.music_undo.assert_called_once_with(111)

        more = panel_mod.MusicMoreView(adapter, view)
        interaction = _make_panel_interaction()
        await _panel_child(more, "music_panel:restart").callback(interaction)
        adapter.music_restart.assert_called_once_with(111)


    @pytest.mark.asyncio
    async def test_loop_shuffle_clear_buttons(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        more = panel_mod.MusicMoreView(adapter, view)
        interaction = _make_panel_interaction()
        await _panel_child(more, "music_panel:loop").callback(interaction)
        adapter.music_loop.assert_called_once_with(111)
        assert "Looping" in _reply_text(interaction)

        interaction = _make_panel_interaction()
        await _panel_child(more, "music_panel:shuffle").callback(interaction)
        adapter.music_shuffle.assert_called_once_with(111)
        assert "Shuffled 2" in _reply_text(interaction)

        interaction = _make_panel_interaction()
        await _panel_child(more, "music_panel:clear").callback(interaction)
        adapter.music_clear.assert_called_once_with(111)
        assert "Cleared 2" in _reply_text(interaction)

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
        assert "LOOP QUEUE" in description
        assert "Last skipped" in description and "Song Bad" in description

    @pytest.mark.asyncio
    async def test_refresh_guild_repost_sends_fresh_and_deletes_old(self, panel_mod):
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        new_message = SimpleNamespace(edit=AsyncMock())
        channel = SimpleNamespace(send=AsyncMock(return_value=new_message))
        old_message = SimpleNamespace(edit=AsyncMock(), delete=AsyncMock(), channel=channel)
        view.remember_message(111, old_message)
        await view.refresh_guild(111, repost=True)
        channel.send.assert_awaited_once()
        old_message.delete.assert_awaited_once()
        assert view.panel_message(111) is new_message

    @pytest.mark.asyncio
    async def test_refresh_reads_player_snapshot_once(self, panel_mod):
        # One snapshot read per refresh, shared by control sync, status
        # text, and the banner thumbnail (edit and repost paths alike).
        adapter = _make_panel_adapter()
        calls = [0]
        original_status = adapter.music_status

        def counting_status(gid):
            calls[0] += 1
            return original_status(gid)

        adapter.music_status = counting_status
        view = panel_mod.build_music_panel_view(adapter)
        new_message = SimpleNamespace(edit=AsyncMock())
        channel = SimpleNamespace(send=AsyncMock(return_value=new_message))
        old_message = SimpleNamespace(
            edit=AsyncMock(), delete=AsyncMock(), channel=channel)
        view.remember_message(111, old_message)

        await view.refresh_guild(111)
        assert calls[0] == 1

        calls[0] = 0
        await view.refresh_guild(111, repost=True)
        assert calls[0] == 1

    @pytest.mark.asyncio
    async def test_more_refresh_reads_player_snapshot_once(self, panel_mod):
        adapter = _make_panel_adapter()
        calls = [0]
        original_status = adapter.music_status

        def counting_status(gid):
            calls[0] += 1
            return original_status(gid)

        adapter.music_status = counting_status
        view = panel_mod.build_music_panel_view(adapter)
        view.remember_message(111, SimpleNamespace(edit=AsyncMock()))
        more = panel_mod.MusicMoreView(adapter, view)
        interaction = _make_panel_interaction()
        await more._refresh_all(interaction)
        assert calls[0] == 1

    @pytest.mark.asyncio
    async def test_panel_click_bumps_panel_only_in_voice(self, panel_mod):
        adapter = _make_panel_adapter()
        adapter.is_in_voice_channel = lambda gid: True
        view = panel_mod.build_music_panel_view(adapter)
        new_message = SimpleNamespace(edit=AsyncMock())
        channel = SimpleNamespace(send=AsyncMock(return_value=new_message))
        interaction = _make_panel_interaction()
        interaction.message = SimpleNamespace(
            edit=AsyncMock(), delete=AsyncMock(), channel=channel)
        await _panel_child(view, "music_panel:skip").callback(interaction)
        channel.send.assert_awaited_once()
        interaction.message.delete.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_more_delete_panel_button(self, panel_mod):
        adapter = _make_panel_adapter()
        adapter.delete_music_panel = AsyncMock(return_value=True)
        view = panel_mod.build_music_panel_view(adapter)
        more = panel_mod.MusicMoreView(adapter, view)
        interaction = _make_panel_interaction()
        await _panel_child(more, "music_panel:panel_delete").callback(interaction)
        adapter.delete_music_panel.assert_awaited_once_with(111)
        assert "deleted" in _reply_text(interaction).lower()

        adapter.delete_music_panel.return_value = False
        interaction = _make_panel_interaction()
        await _panel_child(more, "music_panel:panel_delete").callback(interaction)
        assert "no music panel" in _reply_text(interaction).lower()

    @pytest.mark.asyncio
    async def test_concurrent_reposts_leave_exactly_one_panel(self, panel_mod):
        # Regression: a click repost and a track-change repost used to both
        # capture the same old message, send two fresh panels, and each
        # delete only that shared predecessor — orphaning one panel per race.
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        live = {1}

        def make_message(mid):
            async def _delete():
                live.discard(mid)
            return SimpleNamespace(
                id=mid, edit=AsyncMock(), delete=AsyncMock(side_effect=_delete))

        next_id = [2]

        async def _send(**kwargs):
            mid = next_id[0]
            next_id[0] += 1
            message = make_message(mid)
            message.channel = channel
            live.add(mid)
            await asyncio.sleep(0)  # interleave like real HTTP round-trips
            return message

        channel = SimpleNamespace(send=_send)
        old = make_message(1)
        old.channel = channel
        view.remember_message(111, old)
        await asyncio.gather(
            view.refresh_guild(111, repost=True),
            view.refresh_guild(111, repost=True))
        assert live == {view.panel_message(111).id}

    @pytest.mark.asyncio
    async def test_repost_cancellation_mid_delete_still_removes_old(self, panel_mod):
        # Regression: the refresh scheduler cancel-replaces its task on every
        # lyric/progress event; a repost cancelled between send and delete
        # stranded the old panel in the channel forever.
        adapter = _make_panel_adapter()
        view = panel_mod.build_music_panel_view(adapter)
        live = {1}
        delete_started = asyncio.Event()
        release_delete = asyncio.Event()

        async def _blocking_delete():
            delete_started.set()
            await release_delete.wait()
            live.discard(1)

        async def _send(**kwargs):
            message = SimpleNamespace(
                id=2, edit=AsyncMock(), delete=AsyncMock(), channel=channel)
            live.add(2)
            return message

        channel = SimpleNamespace(send=_send)
        old = SimpleNamespace(
            id=1, edit=AsyncMock(), channel=channel,
            delete=AsyncMock(side_effect=_blocking_delete))
        view.remember_message(111, old)
        task = asyncio.create_task(view.refresh_guild(111, repost=True))
        started = asyncio.ensure_future(delete_started.wait())
        await asyncio.wait_for(started, timeout=5)
        task.cancel()
        release_delete.set()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=5)
        except asyncio.CancelledError:
            pass
        assert live == {view.panel_message(111).id} == {2}

