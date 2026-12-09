from __future__ import annotations

"""Interactive /music control panel for Discord.

One persistent view (re-registered on every connect) with buttons + a volume
select, arranged in semantic rows (add / transport / seek / queue+system).
Callbacks act on the
guild of the interaction and are gated by the adapter's live allowlist; the
panel embed is re-rendered from the player snapshot after each action.
"""

import logging
from typing import Any, Optional

import discord

from agent.i18n import t

try:
    from music_player import _clean_search_title
except ImportError:  # package-relative load (same fallback as the adapter)
    try:
        from .music_player import _clean_search_title
    except ImportError:
        _clean_search_title = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_ERROR_CODES = {
    "not_youtube", "unsupported_url", "bad_url", "extract_failed", "yt_dlp_missing",
    "queue_full", "nothing_playing", "no_mixer", "ffmpeg_missing", "not_connected",
    "numpy_missing", "not_in_voice", "join_failed", "invalid_position",
    "bad_loop_mode", "no_results", "no_previous", "nothing_to_undo", "bad_seek",
    "bad_sleep", "bad_preset",
}

# Panel layout: Discord allows 5 action rows; the volume select owns the last
# one, so buttons live in four semantic groups (add / transport / seek /
# queue+destructive), ordered left-to-right as listed.
_PANEL_ROWS = {
    "music_panel:play": 0, "music_panel:search": 0,
    "music_panel:next": 0, "music_panel:queue": 0,
    "music_panel:back": 1, "music_panel:pause": 1,
    "music_panel:resume": 1, "music_panel:skip": 1,
    "music_panel:seek_back10": 2, "music_panel:restart": 2,
    "music_panel:seek_fwd10": 2, "music_panel:undo": 2,
    "music_panel:loop": 3, "music_panel:shuffle": 3,
    "music_panel:clear": 3, "music_panel:stop": 3, "music_panel:leave": 3,
    "music_panel:volume": 4,
}
_PANEL_ORDER = [
    "music_panel:play", "music_panel:search", "music_panel:next",
    "music_panel:queue", "music_panel:back", "music_panel:pause",
    "music_panel:resume", "music_panel:skip", "music_panel:seek_back10",
    "music_panel:restart", "music_panel:seek_fwd10", "music_panel:undo",
    "music_panel:loop", "music_panel:shuffle", "music_panel:clear",
    "music_panel:stop", "music_panel:leave", "music_panel:volume",
]


def error_text(code: Optional[str]) -> str:
    if code in _ERROR_CODES:
        return t(f"gateway.music.error_{code}")
    return t("gateway.music.error_generic")


def _fmt_duration(duration: Any) -> str:
    if not isinstance(duration, (int, float)) or duration < 0:
        return ""
    total = int(duration)
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


def _panel_title(track: dict) -> str:
    """Panel display title: release noise stripped, markdown-escaped, and
    linked to the track page when it has an http(s) URL."""
    title = str(track.get("title") or "?")
    if callable(_clean_search_title):
        title = _clean_search_title(title) or title
    label = title.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
    url = track.get("url")
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        return f"[{label}]({url})"
    return label


def _requester_suffix(track: dict) -> str:
    name = (track.get("requested_by_name") or track.get("requester")
            or track.get("requested_by"))
    if not name:
        return ""
    safe = str(name).replace("@everyone", "@\u200beveryone").replace("@here", "@\u200bhere")
    return t("gateway.music.requested_by", name=safe)


def status_lines(adapter: Any, guild_id: int, *, queue_limit: int = 10) -> list[str]:
    snapshot = adapter.music_status(guild_id)
    current = snapshot.get("current")
    queue = snapshot.get("queue") or []
    lines: list[str] = []
    if current:
        dur = _fmt_duration(current.get("duration"))
        line = t("gateway.music.now_playing", title=_panel_title(current))
        if dur:
            line += f" ({dur})"
        line += _requester_suffix(current)
        if snapshot.get("paused"):
            line += t("gateway.music.paused_suffix")
        lines.append(line)
        position = _fmt_duration(snapshot.get("position_seconds"))
        duration = _fmt_duration(current.get("duration"))
        if position and duration and snapshot.get("remaining_seconds") is not None:
            remaining = _fmt_duration(snapshot.get("remaining_seconds"))
            lines.append(t("platform.discord.music_panel.progress_line",
                           position=position, duration=duration, remaining=remaining))
    else:
        lines.append(t("platform.discord.music_panel.idle"))
    for i, track in enumerate(queue[:queue_limit], 1):
        dur = _fmt_duration(track.get("duration"))
        line = t("gateway.music.queue_line", position=i, title=_panel_title(track))
        if dur:
            line += f" ({dur})"
        line += _requester_suffix(track)
        lines.append(line)
    if len(queue) > queue_limit:
        lines.append(t("gateway.music.more_tracks", count=len(queue) - queue_limit))
    loop_mode = snapshot.get("loop_mode")
    if loop_mode and loop_mode != "off":
        lines.append(t("platform.discord.music_panel.loop_line", mode=loop_mode))
    eta = snapshot.get("queue_remaining_seconds")
    if isinstance(eta, (int, float)) and eta > 0:
        eta_text = _fmt_duration(eta)
        if eta_text:
            lines.append(t("platform.discord.music_panel.queue_eta_line", eta=eta_text))
    if snapshot.get("sleep_after_track"):
        lines.append(t("platform.discord.music_panel.sleep_after_track_line"))
    else:
        sleep_remaining = snapshot.get("sleep_remaining_seconds")
        if isinstance(sleep_remaining, (int, float)):
            sleep_text = _fmt_duration(sleep_remaining)
            if sleep_text:
                lines.append(t("platform.discord.music_panel.sleep_in_line",
                               duration=sleep_text))
    last_skipped = snapshot.get("last_skipped")
    if last_skipped:
        lines.append(t("platform.discord.music_panel.last_skipped_line",
                       title=_panel_title(last_skipped),
                       reason=error_text(last_skipped.get("error_code"))))
    if snapshot.get("autoplay_enabled"):
        lines.append(t("platform.discord.music_panel.autoplay_line"))
    preset = snapshot.get("audio_preset")
    if preset and preset != "off":
        lines.append(t("platform.discord.music_panel.preset_line", preset=preset))
    volume = snapshot.get("volume", 0.9)
    lines.append(t("platform.discord.music_panel.volume_line",
                   percent=round(float(volume) * 100)))
    return lines


def build_music_panel_embed(adapter: Any, guild_id: int) -> discord.Embed:
    embed = discord.Embed(
        title=t("platform.discord.music_panel.title"),
        description="\n".join(status_lines(adapter, guild_id, queue_limit=5)),
        color=discord.Color.blurple(),
    )
    snapshot = adapter.music_status(guild_id)
    current = snapshot.get("current") if isinstance(snapshot, dict) else None
    thumbnail = current.get("thumbnail") if isinstance(current, dict) else None
    if isinstance(thumbnail, str) and thumbnail.startswith(("http://", "https://")):
        embed.set_thumbnail(url=thumbnail)
    return embed


async def _gate(adapter: Any, interaction: discord.Interaction) -> bool:
    """Guild-only + allowlist gate shared by the panel view and the URL modal."""
    if interaction.guild is None:
        await interaction.response.send_message(
            t("platform.discord.music_panel.guild_only"), ephemeral=True)
        return False
    if not adapter._is_allowed_user(str(interaction.user.id), guild=interaction.guild, is_dm=False):
        await interaction.response.send_message(
            t("platform.discord.music_panel.unauthorized"), ephemeral=True)
        return False
    return True


async def _maybe_await(value):
    if hasattr(value, "__await__"):
        return await value
    return value


class MusicPanelView(discord.ui.View):
    """Shared persistent panel; stateless per guild (state lives in the adapter)."""

    def __init__(self, adapter: Any):
        super().__init__(timeout=None)
        self._adapter = adapter
        self._last_messages: dict[int, discord.Message] = {}
        # Assign the semantic rows + left-to-right order. discord.py snapshots
        # each item's rendered row when it is added, so re-add the items in
        # display order with ``row`` preset instead of relying on the class
        # body's definition order.
        order = {custom_id: index for index, custom_id in enumerate(_PANEL_ORDER)}
        ordered = sorted(
            self.children,
            key=lambda child: order.get(getattr(child, "custom_id", None), len(order)))
        for child in list(self.children):
            self.remove_item(child)
        for child in ordered:
            child.row = _PANEL_ROWS.get(getattr(child, "custom_id", None), 0)
            self.add_item(child)

    def remember_message(self, guild_id: int, message: discord.Message) -> None:
        self._last_messages[int(guild_id)] = message

    async def _edit_panel_message(self, guild_id: int, message) -> None:
        try:
            await message.edit(
                embed=build_music_panel_embed(self._adapter, guild_id), view=self)
        except discord.HTTPException:
            logger.debug("[Discord] music panel refresh edit failed", exc_info=True)

    async def _refresh(self, interaction: discord.Interaction) -> None:
        guild_id = interaction.guild.id if interaction.guild else None
        message = self._last_messages.get(guild_id) if guild_id is not None else None
        if message is None:
            message = interaction.message
        if message is None or guild_id is None:
            return
        # A clicked panel becomes the auto-refreshed one (matters for panels
        # posted before a gateway restart, which aren't remembered yet).
        self.remember_message(guild_id, message)
        await self._edit_panel_message(guild_id, message)

    async def refresh_guild(self, guild_id: int) -> None:
        """Re-render the remembered panel for a guild (track-change updates)."""
        message = self._last_messages.get(int(guild_id))
        if message is None:
            return
        await self._edit_panel_message(int(guild_id), message)

    async def _run(self, interaction: discord.Interaction, factory, ok_key: str) -> None:
        if not await _gate(self._adapter, interaction):
            return
        guild_id = interaction.guild.id
        try:
            result = await factory(guild_id)
        except Exception:  # health: allow BLE001 -- panel actions must answer the clicker, never raise into discord.py
            logger.debug("[Discord] music panel action failed", exc_info=True)
            result = {"ok": False, "error_code": "generic"}
        if result.get("ok"):
            position = result.get("position", "?")
            if "position_seconds" in result:
                position = _fmt_duration(result.get("position_seconds")) or "0:00"
            fmt = {"title": result.get("title") or "?",
                   "count": result.get("cleared", result.get("count", 0)),
                   "position": position,
                   "percent": round(float(result.get("volume", 0)) * 100) if "volume" in result else 0}
            await interaction.response.send_message(t(ok_key, **fmt), ephemeral=True)
        else:
            await interaction.response.send_message(
                error_text(result.get("error_code")), ephemeral=True)
        await self._refresh(interaction)

    @discord.ui.button(label="Play a link", custom_id="music_panel:play",
                       emoji="▶️", style=discord.ButtonStyle.primary)
    async def play_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if await _gate(self._adapter, interaction):
            await interaction.response.send_modal(MusicUrlModal(self._adapter))

    @discord.ui.button(label="Search", custom_id="music_panel:search",
                       emoji="🔍", style=discord.ButtonStyle.primary)
    async def search_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if await _gate(self._adapter, interaction):
            await interaction.response.send_modal(MusicSearchModal(self._adapter, self))

    @discord.ui.button(label="Skip", custom_id="music_panel:skip",
                       emoji="⏭️", style=discord.ButtonStyle.secondary)
    async def skip_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run(interaction, self._adapter.music_skip, "gateway.music.skipped")

    @discord.ui.button(label="Pause", custom_id="music_panel:pause",
                       emoji="⏸️", style=discord.ButtonStyle.secondary)
    async def pause_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run(interaction,
                        lambda gid: _maybe_await(self._adapter.music_pause(gid)),
                        "gateway.music.paused")

    @discord.ui.button(label="Resume", custom_id="music_panel:resume",
                       emoji="▶️", style=discord.ButtonStyle.success)
    async def resume_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run(interaction,
                        lambda gid: _maybe_await(self._adapter.music_resume(gid)),
                        "gateway.music.resumed")

    @discord.ui.button(label="Previous", custom_id="music_panel:back",
                       emoji="⏮️", style=discord.ButtonStyle.secondary)
    async def back_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run(interaction,
                        lambda gid: _maybe_await(self._adapter.music_back(gid)),
                        "gateway.music.back_playing")

    @discord.ui.button(label="Restart", custom_id="music_panel:restart",
                       emoji="🔄", style=discord.ButtonStyle.secondary)
    async def restart_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run(interaction,
                        lambda gid: _maybe_await(self._adapter.music_restart(gid)),
                        "gateway.music.restarted")

    @discord.ui.button(label="-10s", custom_id="music_panel:seek_back10",
                       emoji="⏪", style=discord.ButtonStyle.secondary)
    async def seek_back_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run(interaction,
                        lambda gid: _maybe_await(self._adapter.music_seek_by(gid, -10.0)),
                        "gateway.music.seeked")

    @discord.ui.button(label="+10s", custom_id="music_panel:seek_fwd10",
                       emoji="⏩", style=discord.ButtonStyle.secondary)
    async def seek_fwd_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run(interaction,
                        lambda gid: _maybe_await(self._adapter.music_seek_by(gid, 10.0)),
                        "gateway.music.seeked")

    @discord.ui.button(label="Undo skip", custom_id="music_panel:undo",
                       emoji="↩️", style=discord.ButtonStyle.secondary)
    async def undo_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run(interaction,
                        lambda gid: _maybe_await(self._adapter.music_undo(gid)),
                        "gateway.music.undo_skip")

    @discord.ui.button(label="Stop", custom_id="music_panel:stop",
                       emoji="⏹️", style=discord.ButtonStyle.danger)
    async def stop_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run(interaction, self._adapter.music_stop, "gateway.music.stopped")

    @discord.ui.button(label="Queue", custom_id="music_panel:queue",
                       emoji="📋", style=discord.ButtonStyle.secondary)
    async def queue_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not await _gate(self._adapter, interaction):
            return
        lines = status_lines(self._adapter, interaction.guild.id)
        await interaction.response.send_message("\n".join(lines), ephemeral=True)

    @discord.ui.button(label="Leave", custom_id="music_panel:leave",
                       emoji="🚪", style=discord.ButtonStyle.danger)
    async def leave_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not await _gate(self._adapter, interaction):
            return
        guild_id = interaction.guild.id
        await _maybe_await(self._adapter.music_stop(guild_id))
        await self._adapter.leave_voice_channel(guild_id)
        await interaction.response.send_message(
            t("platform.discord.music_panel.left"), ephemeral=True)
        await self._refresh(interaction)

    @discord.ui.button(label="Loop", custom_id="music_panel:loop",
                       emoji="🔁", style=discord.ButtonStyle.secondary)
    async def loop_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not await _gate(self._adapter, interaction):
            return
        guild_id = interaction.guild.id
        try:
            result = await _maybe_await(self._adapter.music_loop(guild_id))
        except Exception:  # health: allow BLE001 -- panel actions must answer the clicker, never raise into discord.py
            logger.debug("[Discord] music panel loop action failed", exc_info=True)
            result = {"ok": False, "error_code": "generic"}
        if result.get("ok"):
            key = {"track": "gateway.music.loop_track", "queue": "gateway.music.loop_queue",
                   "off": "gateway.music.loop_off"}.get(
                       result.get("loop_mode"), "gateway.music.loop_off")
            await interaction.response.send_message(t(key), ephemeral=True)
        else:
            await interaction.response.send_message(
                error_text(result.get("error_code")), ephemeral=True)
        await self._refresh(interaction)

    @discord.ui.button(label="Shuffle", custom_id="music_panel:shuffle",
                       emoji="🔀", style=discord.ButtonStyle.secondary)
    async def shuffle_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run(
            interaction,
            lambda gid: _maybe_await(self._adapter.music_shuffle(gid)),
            "gateway.music.shuffled")

    @discord.ui.button(label="Clear", custom_id="music_panel:clear",
                       emoji="🧹", style=discord.ButtonStyle.secondary)
    async def clear_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run(
            interaction,
            lambda gid: _maybe_await(self._adapter.music_clear(gid)),
            "gateway.music.cleared_queue")

    @discord.ui.button(label="Play next", custom_id="music_panel:next",
                       emoji="⏭️", style=discord.ButtonStyle.secondary)
    async def next_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if await _gate(self._adapter, interaction):
            await interaction.response.send_modal(
                MusicUrlModal(self._adapter, play_next=True))

    @discord.ui.select(placeholder="Volume", custom_id="music_panel:volume", options=[
        discord.SelectOption(label="25%", value="25"),
        discord.SelectOption(label="50%", value="50"),
        discord.SelectOption(label="75%", value="75"),
        discord.SelectOption(label="100%", value="100"),
    ])
    async def volume_select(self, interaction: discord.Interaction, select: discord.ui.Select):
        await self._run(
            interaction,
            lambda gid: _maybe_await(
                self._adapter.music_set_volume(gid, int(select.values[0]) / 100.0)),
            "gateway.music.volume_set")



class MusicUrlModal(discord.ui.Modal):
    def __init__(self, adapter: Any, *, play_next: bool = False):
        title_key = ("platform.discord.music_panel.next_modal_title" if play_next
                     else "platform.discord.music_panel.url_modal_title")
        super().__init__(title=t(title_key))
        self._adapter = adapter
        self._play_next = bool(play_next)
        self.url_input = discord.ui.TextInput(
            label=t("platform.discord.music_panel.url_label"),
            placeholder="Paste a music link (YouTube, SoundCloud, Spotify...)",
            required=True,
            style=discord.TextStyle.short,
            max_length=500,
        )
        self.add_item(self.url_input)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        if not await _gate(self._adapter, interaction):
            return
        guild_id = interaction.guild.id
        result = await self._adapter.play_music_for_user(
            guild_id, self.url_input.value.strip(),
            user_id=interaction.user.id,
            user_name=getattr(interaction.user, "display_name", None),
            channel=interaction.channel,
            play_next=self._play_next)
        if not result.get("ok"):
            await interaction.response.send_message(
                error_text(result.get("error_code")), ephemeral=True)
            return
        reply = await _play_reply(result, play_next=self._play_next)
        await interaction.response.send_message(reply, ephemeral=True)


async def _play_reply(result: dict, *, play_next: bool = False) -> str:
    """Ephemeral confirmation for a successful play/next enqueue."""
    if result.get("status") == "playing":
        reply = t("gateway.music.playing", title=result.get("title") or "?")
    elif play_next:
        reply = t("gateway.music.play_next", title=result.get("title") or "?")
    else:
        reply = t("gateway.music.queued", position=result.get("position", "?"),
                  title=result.get("title") or "?")
    added = int(result.get("added") or 1)
    if added > 1:
        reply += t("gateway.music.playlist_more", count=added - 1)
    return reply


class MusicSearchModal(discord.ui.Modal):
    """Ask for a song name; on submit, offer the top matches in a select."""

    def __init__(self, adapter: Any, panel_view: Any = None):
        super().__init__(title=t("platform.discord.music_panel.search_modal_title"))
        self._adapter = adapter
        self._panel_view = panel_view
        self.query_input = discord.ui.TextInput(
            label=t("platform.discord.music_panel.search_label"),
            placeholder=t("platform.discord.music_panel.search_placeholder"),
            required=True,
            style=discord.TextStyle.short,
            max_length=200,
        )
        self.add_item(self.query_input)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        if not await _gate(self._adapter, interaction):
            return
        query = self.query_input.value.strip()
        search = getattr(self._adapter, "search_music", None)
        if not callable(search) or not query:
            await interaction.response.send_message(
                error_text("no_results"), ephemeral=True)
            return
        try:
            result = await _maybe_await(search(query))
        except Exception:  # health: allow BLE001 -- panel actions must answer the clicker, never raise into discord.py
            logger.debug("[Discord] music search action failed", exc_info=True)
            result = {"ok": False, "error_code": "generic"}
        if not result.get("ok"):
            await interaction.response.send_message(
                error_text(result.get("error_code")), ephemeral=True)
            return
        results = result.get("results") or []
        if not results:
            await interaction.response.send_message(
                error_text("no_results"), ephemeral=True)
            return
        view = MusicSearchView(self._adapter, self._panel_view, results,
                               guild_id=interaction.guild.id)
        await interaction.response.send_message(
            t("platform.discord.music_panel.search_pick"), view=view, ephemeral=True)


class MusicSearchView(discord.ui.View):
    """Ephemeral top-matches picker shown after a panel search."""

    def __init__(self, adapter: Any, panel_view: Any, results: list[dict], *,
                 guild_id: int):
        super().__init__(timeout=180)
        self._adapter = adapter
        self._panel_view = panel_view
        self._guild_id = int(guild_id)
        options = []
        for track in results[:5]:
            label = str(track.get("title") or "?")[:100]
            duration = _fmt_duration(track.get("duration"))
            options.append(discord.SelectOption(
                label=label, value=str(track.get("url") or ""), description=duration or None))
        self.results_select = discord.ui.Select(
            placeholder=t("platform.discord.music_panel.search_placeholder"),
            options=options,
        )
        self.results_select.callback = self._on_select
        self.add_item(self.results_select)

    async def _on_select(self, interaction: discord.Interaction) -> None:
        if not await _gate(self._adapter, interaction):
            return
        values = (interaction.data or {}).get("values") or []
        url = str(values[0]) if values else ""
        if not url:
            await interaction.response.send_message(
                error_text("no_results"), ephemeral=True)
            return
        result = await self._adapter.play_music_for_user(
            self._guild_id, url,
            user_id=interaction.user.id,
            user_name=getattr(interaction.user, "display_name", None),
            channel=interaction.channel)
        if not result.get("ok"):
            await interaction.response.send_message(
                error_text(result.get("error_code")), ephemeral=True)
            return
        await interaction.response.send_message(
            await _play_reply(result), ephemeral=True)
        # Retire the picker so it can't enqueue twice, then refresh the panel.
        message = getattr(interaction, "message", None)
        edit = getattr(message, "edit", None)
        if callable(edit):
            try:
                await _maybe_await(edit(view=None))
            except Exception:  # health: allow BLE001 -- picker retirement is cosmetic
                logger.debug("[Discord] music search picker retire failed", exc_info=True)
        refresh = getattr(self._panel_view, "refresh_guild", None) if self._panel_view else None
        if callable(refresh):
            await _maybe_await(refresh(self._guild_id))


def build_music_panel_view(adapter: Any) -> MusicPanelView:
    return MusicPanelView(adapter)
