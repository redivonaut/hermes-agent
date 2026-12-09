from __future__ import annotations

"""Interactive /music control panel for Discord.

One persistent view (re-registered on every connect) with buttons + a volume
select, plus a modal that asks for a YouTube link. Callbacks act on the
guild of the interaction and are gated by the adapter's live allowlist; the
panel embed is re-rendered from the player snapshot after each action.
"""

import logging
from typing import Any, Optional

import discord

from agent.i18n import t

logger = logging.getLogger(__name__)

_ERROR_CODES = {
    "not_youtube", "bad_url", "extract_failed", "yt_dlp_missing", "queue_full",
    "nothing_playing", "no_mixer", "ffmpeg_missing", "not_connected", "numpy_missing",
    "not_in_voice", "join_failed", "invalid_position", "bad_loop_mode",
}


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
        line = t("gateway.music.now_playing", title=current.get("title") or "?")
        if dur:
            line += f" ({dur})"
        line += _requester_suffix(current)
        if snapshot.get("paused"):
            line += t("gateway.music.paused_suffix")
        lines.append(line)
    else:
        lines.append(t("platform.discord.music_panel.idle"))
    for i, track in enumerate(queue[:queue_limit], 1):
        dur = _fmt_duration(track.get("duration"))
        line = t("gateway.music.queue_line", position=i, title=track.get("title") or "?")
        if dur:
            line += f" ({dur})"
        line += _requester_suffix(track)
        lines.append(line)
    if len(queue) > queue_limit:
        lines.append(t("gateway.music.more_tracks", count=len(queue) - queue_limit))
    loop_mode = snapshot.get("loop_mode")
    if loop_mode and loop_mode != "off":
        lines.append(t("platform.discord.music_panel.loop_line", mode=loop_mode))
    last_skipped = snapshot.get("last_skipped")
    if last_skipped:
        lines.append(t("platform.discord.music_panel.last_skipped_line",
                       title=last_skipped.get("title") or "?",
                       reason=error_text(last_skipped.get("error_code"))))
    volume = snapshot.get("volume", 0.9)
    lines.append(t("platform.discord.music_panel.volume_line",
                   percent=round(float(volume) * 100)))
    return lines


def build_music_panel_embed(adapter: Any, guild_id: int) -> discord.Embed:
    return discord.Embed(
        title=t("platform.discord.music_panel.title"),
        description="\n".join(status_lines(adapter, guild_id, queue_limit=5)),
        color=discord.Color.blurple(),
    )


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
            fmt = {"title": result.get("title") or "?",
                   "count": result.get("cleared", result.get("count", 0)),
                   "position": result.get("position", "?"),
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
    def __init__(self, adapter: Any):
        super().__init__(title=t("platform.discord.music_panel.url_modal_title"))
        self._adapter = adapter
        self.url_input = discord.ui.TextInput(
            label=t("platform.discord.music_panel.url_label"),
            placeholder="https://www.youtube.com/watch?v=...",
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
            channel=interaction.channel)
        if not result.get("ok"):
            await interaction.response.send_message(
                error_text(result.get("error_code")), ephemeral=True)
            return
        if result.get("status") == "playing":
            reply = t("gateway.music.playing", title=result.get("title") or "?")
        else:
            reply = t("gateway.music.queued", position=result.get("position", "?"),
                      title=result.get("title") or "?")
        added = int(result.get("added") or 1)
        if added > 1:
            reply += t("gateway.music.playlist_more", count=added - 1)
        await interaction.response.send_message(reply, ephemeral=True)


def build_music_panel_view(adapter: Any) -> MusicPanelView:
    return MusicPanelView(adapter)
