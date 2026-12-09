from __future__ import annotations

"""Interactive /music control panel for Discord.

One persistent view (re-registered on every connect) with the everyday
controls in three semantic rows (add / transport / seek). Less-used controls
(restart, queue modes, stats, system) live one click away behind the More
button, in a short-lived ephemeral view — the main panel stays the only
persistent view, so routing across restarts is unchanged. Callbacks act on
the guild of the interaction and are gated by the adapter's live allowlist;
the panel embed is re-rendered from the player snapshot after each action.
"""

import asyncio
import logging
from contextlib import asynccontextmanager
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
    "bad_sleep", "bad_preset", "bad_volume", "duplicate_track",
    "no_recommendations",
}

# Main panel layout (3 rows): add / transport / seek, ordered left-to-right
# as listed. Volume is a modal button (not a select). Pause/Resume is one
# toggle button whose label flips with state. Everything else (restart,
# queue modes, stats, system) lives in MusicMoreView behind the More button.
_PANEL_ROWS = {
    "music_panel:play": 0, "music_panel:search": 0,
    "music_panel:next": 0, "music_panel:queue": 0, "music_panel:volume": 0,
    "music_panel:back": 1, "music_panel:pause": 1,
    "music_panel:skip": 1, "music_panel:lyrics": 1, "music_panel:sleep": 1,
    "music_panel:seek_back10": 2, "music_panel:seek_fwd10": 2,
    "music_panel:undo": 2, "music_panel:more": 2,
}
_PANEL_ORDER = [
    "music_panel:play", "music_panel:search", "music_panel:next",
    "music_panel:queue", "music_panel:volume", "music_panel:back",
    "music_panel:pause", "music_panel:skip", "music_panel:lyrics",
    "music_panel:sleep", "music_panel:seek_back10", "music_panel:seek_fwd10",
    "music_panel:undo", "music_panel:more",
]
# Buttons that only make sense while a track is loaded.
_PLAYBACK_ONLY = (
    "music_panel:skip", "music_panel:back",
    "music_panel:seek_back10", "music_panel:seek_fwd10", "music_panel:undo",
    "music_panel:lyrics", "music_panel:sleep",
)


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
    # Drop (don't backslash-escape) brackets: embeds render "\[" literally,
    # and a stray "]" would break the markdown link anyway.
    label = title.replace("[", "").replace("]", "")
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


def _tuner_line(snapshot: dict, current: dict) -> str:
    """Radio-tuner progress readout: [elapsed] ───●─── [duration] · left."""
    position = snapshot.get("position_seconds")
    duration = current.get("duration")
    if not isinstance(position, (int, float)) or not isinstance(duration, (int, float)):
        return ""
    if duration <= 0:
        return ""
    pos_text = _fmt_duration(position)
    dur_text = _fmt_duration(duration)
    if not pos_text or not dur_text:
        return ""
    width = 24
    knob = min(width - 1, max(0, round(float(position) / float(duration) * width)))
    bar = "─" * knob + "●" + "─" * (width - knob - 1)
    line = f"[{pos_text}] {bar} [{dur_text}]"
    remaining = _fmt_duration(snapshot.get("remaining_seconds"))
    if remaining:
        line += f" · {remaining} left"
    return line


def _radio_readout(snapshot: dict) -> str:
    """One-line tuner readout: VOL · PRESET · AUTOPLAY · LOOP · SLEEP."""
    parts = [f"VOL {round(float(snapshot.get('volume', 0.9)) * 100)}%"]
    preset = str(snapshot.get("audio_preset") or "off")
    if preset != "off":
        parts.append(f"PRESET {preset.upper()}")
    if snapshot.get("autoplay_enabled"):
        parts.append("AUTOPLAY ON")
    loop_mode = snapshot.get("loop_mode")
    if loop_mode and loop_mode != "off":
        parts.append(f"LOOP {str(loop_mode).upper()}")
    if snapshot.get("sleep_after_track"):
        parts.append("SLEEP AFTER TRACK")
    else:
        sleep_text = _fmt_duration(snapshot.get("sleep_remaining_seconds"))
        if sleep_text:
            parts.append(f"SLEEP {sleep_text}")
    return " · ".join(parts)


def _lyrics_panel_lines(snapshot: dict) -> list[str]:
    """The single current synced-lyric line for the radio code block."""
    for item in snapshot.get("lyrics_window") or []:
        if not isinstance(item, dict) or not item.get("current"):
            continue
        # Inside a code fence brackets/backticks in the lyric itself are
        # literal; only a stray backtick could break the fence, so drop it.
        text = str(item.get("text") or "").replace("`", "").strip() or "♪"
        return [f"▶ {text}"]
    if snapshot.get("lyrics_state") == "pending":
        return [t("platform.discord.music_panel.lyrics_sync_loading")]
    return [t("platform.discord.music_panel.lyrics_sync_unavailable")]


def status_lines(adapter: Any, guild_id: int, *, queue_limit: int = 10,
                 snapshot: Optional[dict[str, Any]] = None) -> list[str]:
    """Render status text. ``snapshot`` lets a caller reuse the player state
    it already read (e.g. the enclosing panel refresh); otherwise read it."""
    if snapshot is None:
        snapshot = _status_snapshot(adapter, guild_id)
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
        # Radio-tuner readout in a monospace code block: header, tuner bar,
        # synced-lyrics window, then the VOL/PRESET/... status line. The
        # clickable title stays outside the fence (markdown dies inside it).
        block = ["```", "❚❚ PAUSED" if snapshot.get("paused") else "● NOW PLAYING"]
        tuner = _tuner_line(snapshot, current)
        if tuner:
            block.append(tuner)
        if snapshot.get("lyrics_sync_enabled"):
            block.extend(_lyrics_panel_lines(snapshot))
        block.append(_radio_readout(snapshot))
        block.append("```")
        lines.extend(block)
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
    eta = snapshot.get("queue_remaining_seconds")
    if isinstance(eta, (int, float)) and eta > 0:
        eta_text = _fmt_duration(eta)
        if eta_text:
            lines.append(t("platform.discord.music_panel.queue_eta_line", eta=eta_text))
    last_skipped = snapshot.get("last_skipped")
    if last_skipped:
        lines.append(t("platform.discord.music_panel.last_skipped_line",
                       title=_panel_title(last_skipped),
                       reason=error_text(last_skipped.get("error_code"))))
    return lines


def _format_panel_stats(stats: dict) -> str:
    """Ephemeral stats text for the Stats button (mirrors the gateway's
    /music stats format)."""
    if not isinstance(stats, dict):
        stats = {}
    lines = [t("gateway.music.stats_total", count=stats.get("total_plays", 0))]
    for i, track in enumerate((stats.get("top_tracks") or [])[:5], 1):
        if isinstance(track, dict):
            lines.append(t("gateway.music.queue_line", position=i,
                           title=_panel_title(track))
                         + t("gateway.music.stats_plays", count=track.get("count", 0)))
    for entry in (stats.get("by_requester") or [])[:5]:
        if isinstance(entry, dict):
            name = entry.get("requested_by_name") or entry.get("requested_by") or "?"
            safe = str(name).replace("@everyone", "@\u200beveryone").replace("@here", "@\u200bhere")
            lines.append(t("gateway.music.stats_requester", name=safe,
                           count=entry.get("count", 0)))
    recent = [r for r in (stats.get("recent") or []) if isinstance(r, dict)]
    if recent:
        lines.append(t("gateway.music.stats_recent_header"))
        for i, track in enumerate(recent[:5], 1):
            lines.append(t("gateway.music.queue_line", position=i,
                           title=_panel_title(track)) + _requester_suffix(track))
    elif not stats.get("total_plays"):
        lines.append(t("gateway.music.stats_no_recent"))
    return "\n".join(lines)


def build_music_panel_embed(adapter: Any, guild_id: int, *,
                            snapshot: Optional[dict[str, Any]] = None) -> discord.Embed:
    """Build the panel embed. One snapshot feeds both the status text and the
    banner thumbnail, so a refresh reads the player state only once."""
    if snapshot is None:
        snapshot = _status_snapshot(adapter, guild_id)
    embed = discord.Embed(
        title=t("platform.discord.music_panel.title"),
        description="\n".join(status_lines(adapter, guild_id, queue_limit=5,
                                           snapshot=snapshot)),
        color=discord.Color.blurple(),
    )
    current = snapshot.get("current")
    thumbnail = current.get("thumbnail") if isinstance(current, dict) else None
    if isinstance(thumbnail, str) and thumbnail.startswith(("http://", "https://")):
        # Full-width banner image rather than the small corner thumbnail.
        embed.set_image(url=thumbnail)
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


def _status_snapshot(adapter: Any, guild_id: int) -> dict[str, Any]:
    """Best-effort player snapshot for cosmetic panel work.

    Rendering one refresh needs the same snapshot several times (control
    states, status lines, banner thumbnail). Reading it once and sharing it
    avoids rebuilding the whole snapshot — queue dicts, sorted stats, lyrics
    window — for every consumer. A failed/non-dict read yields ``{}`` so
    callers render the idle state without duplicating error handling.
    """
    try:
        snapshot = adapter.music_status(guild_id)
    except Exception:  # health: allow BLE001 -- panel refresh is cosmetic
        logger.debug("[Discord] music panel status read failed (guild=%s)", guild_id, exc_info=True)
        return {}
    return snapshot if isinstance(snapshot, dict) else {}


async def _defer_ephemeral(interaction) -> bool:
    """Ack the interaction before slow work (Discord's initial-response
    window is ~3s; yt-dlp extraction/search can take far longer). True when
    deferred — replies must then go through followup. Best-effort: an
    already-responded/expired interaction falls back to response replies."""
    defer = getattr(getattr(interaction, "response", None), "defer", None)
    if not callable(defer):
        return False
    try:
        await _maybe_await(defer(ephemeral=True))
        return True
    except Exception:  # health: allow BLE001 -- defer is best-effort; slow path still runs
        logger.debug("[Discord] music panel defer failed", exc_info=True)
        return False


async def _reply_ephemeral(interaction, deferred: bool, content, **kwargs) -> None:
    kwargs.setdefault("ephemeral", True)
    if deferred:
        send = getattr(getattr(interaction, "followup", None), "send", None)
        if callable(send):
            await _maybe_await(send(content, **kwargs))
            return
    await _maybe_await(interaction.response.send_message(content, **kwargs))


def _ok_reply_fmt(result: dict) -> dict[str, Any]:
    """Interpolation values for a panel action's ok reply (shared by both views)."""
    position = result.get("position", "?")
    if "position_seconds" in result:
        position = _fmt_duration(result.get("position_seconds")) or "0:00"
    return {"title": result.get("title") or "?",
            "count": result.get("cleared", result.get("count", 0)),
            "position": position,
            "percent": round(float(result.get("volume", 0)) * 100) if "volume" in result else 0}


class MusicPanelView(discord.ui.View):
    """Shared persistent panel; stateless per guild (state lives in the adapter)."""

    def __init__(self, adapter: Any):
        super().__init__(timeout=None)
        self._adapter = adapter
        self._last_messages: dict[int, discord.Message] = {}
        self._panel_locks: dict[int, asyncio.Lock] = {}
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
        # Persist the panel's location (adapter-side) so refreshes and the
        # delete option still find it after a gateway restart.
        channel_id = getattr(getattr(message, "channel", None), "id", None)
        message_id = getattr(message, "id", None)
        persist = getattr(self._adapter, "_remember_music_panel_message", None)
        if channel_id is not None and message_id is not None and callable(persist):
            try:
                persist(int(guild_id), int(channel_id), int(message_id))
            except Exception:  # health: allow BLE001 -- panel persistence is cosmetic
                logger.debug("[Discord] music panel persist failed", exc_info=True)

    def panel_message(self, guild_id: int):
        return self._last_messages.get(int(guild_id))

    def forget_message(self, guild_id: int) -> None:
        self._last_messages.pop(int(guild_id), None)

    def _panel_lock(self, guild_id: int) -> asyncio.Lock:
        lock = self._panel_locks.get(int(guild_id))
        if lock is None:
            lock = self._panel_locks[int(guild_id)] = asyncio.Lock()
        return lock

    @staticmethod
    async def _await_shielded(task):
        """Await *task* to completion even if the caller is cancelled.

        The refresh scheduler cancel-replaces its per-guild task on every
        new state change (lyric line, progress tick, …); an unshielded
        repost cancelled between send and delete strands the old panel in
        the channel forever (nothing references it any more). Cancellation
        is re-raised only once the wrapped task is done, so callers still
        end up cancelled but the wrapped work always settles."""
        while True:
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                if task.done():
                    raise

    @asynccontextmanager
    async def panel_operation(self, guild_id: int):
        """Serialize every panel send/edit/delete for one guild.

        Click refreshes run in the interaction task while track-change
        refreshes run in the scheduler task; without serialization both
        can capture the same old message, send two fresh panels, and each
        delete only that shared predecessor — orphaning one panel per
        race. The adapter's send/delete paths take the same lock."""
        lock = self._panel_lock(guild_id)
        acquire = asyncio.ensure_future(lock.acquire())
        try:
            await self._await_shielded(acquire)
        except asyncio.CancelledError:
            if acquire.done() and not acquire.cancelled():
                lock.release()
            raise
        try:
            yield
        finally:
            lock.release()

    def _sync_dynamic_controls(self, guild_id: int,
                               snapshot: Optional[dict[str, Any]] = None) -> None:
        """Reflect playback state on the shared view before an edit: playback
        buttons disable while idle, and the Pause/Resume toggle flips label,
        emoji, and style with the paused state. Each message carries its own
        component snapshot, so syncing per edit is correct per guild.
        Best-effort. Pass the refresh's snapshot to avoid a second read."""
        if snapshot is None:
            snapshot = _status_snapshot(self._adapter, guild_id)
        by_id = {getattr(c, "custom_id", None): c for c in self.children}
        playing = snapshot.get("current") is not None
        paused = bool(snapshot.get("paused"))
        # A restored queue (post-restart) has no current track yet, but the
        # toggle can still start it — that is a Resume, not a Pause.
        startable = playing or bool(snapshot.get("queue"))

        def _set_disabled(custom_id: str, disabled: bool) -> None:
            item = by_id.get(custom_id)
            if item is not None:
                item.disabled = disabled

        for custom_id in _PLAYBACK_ONLY:
            _set_disabled(custom_id, not playing)
        toggle = by_id.get("music_panel:pause")
        if toggle is not None:
            toggle.disabled = not startable
            resume = paused or not playing
            toggle.label = "Resume" if resume else "Pause"
            toggle.emoji = discord.PartialEmoji(name="▶️" if resume else "⏸️")
            toggle.style = (discord.ButtonStyle.success if resume
                            else discord.ButtonStyle.secondary)
        lyrics_item = by_id.get("music_panel:lyrics")
        if lyrics_item is not None:
            lyrics_item.style = (discord.ButtonStyle.success
                                 if snapshot.get("lyrics_sync_enabled")
                                 else discord.ButtonStyle.secondary)

    async def _edit_panel_message(self, guild_id: int, message,
                                  snapshot: dict[str, Any]) -> None:
        self._sync_dynamic_controls(guild_id, snapshot)
        try:
            await message.edit(
                embed=build_music_panel_embed(self._adapter, guild_id,
                                              snapshot=snapshot), view=self)
        except discord.HTTPException:
            logger.debug("[Discord] music panel refresh edit failed", exc_info=True)

    async def _repost_panel_message(self, guild_id: int, message,
                                    snapshot: dict[str, Any]) -> bool:
        """Send a fresh panel at the channel bottom, then delete the old one.

        Editing never moves a message in Discord, so delete+repost is the
        only way to keep the panel the most recent message. Send first so a
        failed send leaves the old panel intact. False (caller edits in
        place) when the message/channel can't support it."""
        channel = getattr(message, "channel", None)
        send = getattr(channel, "send", None)
        if not callable(send):
            return False
        self._sync_dynamic_controls(guild_id, snapshot)
        try:
            new_message = await _maybe_await(send(
                embed=build_music_panel_embed(self._adapter, guild_id,
                                              snapshot=snapshot), view=self))
        except Exception:  # health: allow BLE001 -- repost is cosmetic; edit fallback follows
            logger.debug("[Discord] music panel repost send failed", exc_info=True)
            return False
        self.remember_message(guild_id, new_message)
        delete = getattr(message, "delete", None)
        if callable(delete):
            try:
                await _maybe_await(delete())
            except Exception:  # health: allow BLE001 -- duplicate panel is cosmetic; next post cleans up
                logger.debug("[Discord] music panel old-message delete failed", exc_info=True)
        return True

    async def _refresh_panel_message(self, guild_id: int, message, *, repost: bool,
                                     snapshot: Optional[dict[str, Any]] = None) -> None:
        async with self.panel_operation(guild_id):
            # Re-read under the lock: a concurrent refresh may already have
            # replaced (and deleted) the message we were handed, and the
            # canonical pointer must never regress to that stale message.
            current = self._last_messages.get(int(guild_id)) or message
            if current is None:
                return
            if self._last_messages.get(int(guild_id)) is None:
                self.remember_message(guild_id, current)
            # One read feeds the control sync and the embed, including the
            # edit fallback if a repost fails — no duplicate snapshot builds.
            if snapshot is None:
                snapshot = _status_snapshot(self._adapter, int(guild_id))
            if repost:
                # Shielded: the scheduler may cancel this task mid-repost;
                # the send+remember+delete sequence must still settle.
                repost_task = asyncio.ensure_future(
                    self._repost_panel_message(int(guild_id), current, snapshot))
                try:
                    reposted = await self._await_shielded(repost_task)
                except Exception:  # health: allow BLE001 -- repost is cosmetic; edit fallback follows
                    logger.debug("[Discord] music panel repost failed", exc_info=True)
                    reposted = False
                if reposted:
                    return
            await self._edit_panel_message(int(guild_id), current, snapshot)

    async def _refresh(self, interaction: discord.Interaction) -> None:
        guild_id = interaction.guild.id if interaction.guild else None
        message = self._last_messages.get(guild_id) if guild_id is not None else None
        if message is None:
            message = interaction.message
        if message is None or guild_id is None:
            return
        # A clicked panel becomes the auto-refreshed one (matters for panels
        # posted before a gateway restart, which aren't remembered yet).
        # Clicking also bumps it back to the channel bottom (delete+repost) —
        # but only while the bot is in a voice channel (an idle panel posted
        # ahead of a session just edits in place). The canonical pointer is
        # (re-)read and recorded under the panel lock in
        # _refresh_panel_message, so a concurrent refresh can't regress it
        # to a stale message.
        await self._refresh_panel_message(
            guild_id, message, repost=self._bot_in_voice(guild_id))

    def _bot_in_voice(self, guild_id: int) -> bool:
        fn = getattr(self._adapter, "is_in_voice_channel", None)
        if not callable(fn):
            return False
        try:
            return bool(fn(guild_id))
        except Exception:  # health: allow BLE001 -- cosmetic bump gate; edit fallback is fine
            logger.debug("[Discord] music panel voice-state check failed", exc_info=True)
            return False

    async def refresh_guild(self, guild_id: int, *, repost: bool = False,
                            snapshot: Optional[dict[str, Any]] = None) -> None:
        """Re-render the remembered panel for a guild. ``repost`` (track
        changes) bumps it to the channel bottom; the default edits in place
        (lyric-line/progress-tick refreshes must not churn delete+repost).
        ``snapshot`` lets callers that already read the player state reuse it."""
        message = self._last_messages.get(int(guild_id))
        if message is None:
            return
        await self._refresh_panel_message(int(guild_id), message, repost=repost,
                                          snapshot=snapshot)

    async def _run(self, interaction: discord.Interaction, factory, ok_key: str) -> None:
        if not await _gate(self._adapter, interaction):
            return
        guild_id = interaction.guild.id
        deferred = await _defer_ephemeral(interaction)
        try:
            result = await factory(guild_id)
        except Exception:  # health: allow BLE001 -- panel actions must answer the clicker, never raise into discord.py
            logger.debug("[Discord] music panel action failed", exc_info=True)
            result = {"ok": False, "error_code": "generic"}
        if result.get("ok"):
            await _reply_ephemeral(interaction, deferred,
                                   t(ok_key, **_ok_reply_fmt(result)))
        else:
            await _reply_ephemeral(interaction, deferred,
                                   error_text(result.get("error_code")))
        await self._refresh(interaction)

    @discord.ui.button(label="Play link", custom_id="music_panel:play",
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
        # Single toggle: pauses while playing, resumes while paused (or
        # starts a restored queue); label/emoji/style flip in
        # _sync_dynamic_controls.
        if not await _gate(self._adapter, interaction):
            return
        guild_id = interaction.guild.id
        deferred = await _defer_ephemeral(interaction)
        try:
            snapshot = self._adapter.music_status(guild_id)
        except Exception:  # health: allow BLE001 -- toggle reads are best-effort
            logger.debug("[Discord] music panel pause-toggle status failed", exc_info=True)
            snapshot = {}
        paused = bool(snapshot.get("paused")) if isinstance(snapshot, dict) else False
        has_current = isinstance(snapshot, dict) and snapshot.get("current") is not None
        # Resume intent: explicitly paused, or nothing loaded but a restored
        # queue waiting to start (post-restart panel).
        resume = paused or not has_current
        try:
            if resume:
                # Resume joins the clicker's VC when the bot has no live
                # connection (restored queue, bot dragged in by hand) —
                # mirroring the play path; plain music_resume otherwise.
                resume_for_user = getattr(self._adapter, "resume_music_for_user", None)
                if callable(resume_for_user):
                    result = await _maybe_await(resume_for_user(
                        guild_id, interaction.user.id,
                        user_name=getattr(interaction.user, "display_name", None),
                        channel=interaction.channel))
                else:
                    result = await _maybe_await(self._adapter.music_resume(guild_id))
            else:
                result = await _maybe_await(self._adapter.music_pause(guild_id))
        except Exception:  # health: allow BLE001 -- panel actions must answer the clicker, never raise into discord.py
            logger.debug("[Discord] music panel pause-toggle action failed", exc_info=True)
            result = {"ok": False, "error_code": "generic"}
        key = "gateway.music.resumed" if resume else "gateway.music.paused"
        if result.get("ok"):
            await _reply_ephemeral(interaction, deferred,
                                   t(key, title=result.get("title") or "?"))
        else:
            await _reply_ephemeral(interaction, deferred,
                                   error_text(result.get("error_code")))
        await self._refresh(interaction)

    @discord.ui.button(label="Previous", custom_id="music_panel:back",
                       emoji="⏮️", style=discord.ButtonStyle.secondary)
    async def back_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run(interaction,
                        lambda gid: _maybe_await(self._adapter.music_back(gid)),
                        "gateway.music.back_playing")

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

    @discord.ui.button(label="Queue", custom_id="music_panel:queue",
                       emoji="📋", style=discord.ButtonStyle.secondary)
    async def queue_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not await _gate(self._adapter, interaction):
            return
        lines = status_lines(self._adapter, interaction.guild.id)
        await interaction.response.send_message("\n".join(lines), ephemeral=True)

    @discord.ui.button(label="Play next", custom_id="music_panel:next",
                       emoji="⏭️", style=discord.ButtonStyle.secondary)
    async def next_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if await _gate(self._adapter, interaction):
            await interaction.response.send_modal(
                MusicUrlModal(self._adapter, play_next=True))

    @discord.ui.button(label="Volume", custom_id="music_panel:volume",
                       emoji="🔊", style=discord.ButtonStyle.secondary)
    async def volume_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if await _gate(self._adapter, interaction):
            await interaction.response.send_modal(
                MusicVolumeModal(self._adapter, self))

    @discord.ui.button(label="Lyrics", custom_id="music_panel:lyrics",
                       emoji="🎤", style=discord.ButtonStyle.secondary)
    async def lyrics_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        # Toggle the synced-lyrics window in the panel embed (replacing the
        # old ephemeral full-lyrics dump). Plain lyrics stay available via
        # /music lyrics when a track has no timed version.
        if not await _gate(self._adapter, interaction):
            return
        guild_id = interaction.guild.id
        deferred = await _defer_ephemeral(interaction)
        try:
            snapshot = self._adapter.music_status(guild_id)
        except Exception:  # health: allow BLE001 -- toggle reads are best-effort
            logger.debug("[Discord] music panel lyrics-toggle status failed", exc_info=True)
            snapshot = {}
        enabled = not (snapshot.get("lyrics_sync_enabled")
                       if isinstance(snapshot, dict) else False)
        try:
            result = await _maybe_await(
                self._adapter.music_set_lyrics_sync(guild_id, enabled))
        except Exception:  # health: allow BLE001 -- panel actions must answer the clicker, never raise into discord.py
            logger.debug("[Discord] music panel lyrics-toggle action failed", exc_info=True)
            result = {"ok": False, "error_code": "generic"}
        if result.get("ok"):
            key = ("gateway.music.lyrics_sync_on" if result.get("lyrics_sync_enabled")
                   else "gateway.music.lyrics_sync_off")
            await _reply_ephemeral(interaction, deferred, t(key))
        else:
            await _reply_ephemeral(interaction, deferred,
                                   error_text(result.get("error_code")))
        await self._refresh(interaction)

    @discord.ui.button(label="Sleep", custom_id="music_panel:sleep",
                       emoji="💤", style=discord.ButtonStyle.secondary)
    async def sleep_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if await _gate(self._adapter, interaction):
            await interaction.response.send_modal(
                MusicSleepModal(self._adapter, self))

    @discord.ui.button(label="More", custom_id="music_panel:more",
                       emoji="⚙️", style=discord.ButtonStyle.secondary)
    async def more_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if await _gate(self._adapter, interaction):
            more_view = MusicMoreView(self._adapter, self)
            more_view._sync(interaction.guild.id)
            await interaction.response.send_message(
                t("platform.discord.music_panel.more_title"),
                view=more_view, ephemeral=True)


class MusicMoreView(discord.ui.View):
    """Ephemeral secondary controls behind the main panel's More button.

    Short-lived by design (3 minutes, clicker-only): the persistent panel
    stays the single registered view, while this one re-renders itself and
    refreshes the main panel after each click. Definition order lays the
    buttons out as two rows (discord.py fills rows in add order).
    """

    def __init__(self, adapter: Any, panel_view: Any = None):
        super().__init__(timeout=180)
        self._adapter = adapter
        self._panel_view = panel_view

    def _sync(self, guild_id: int,
              snapshot: Optional[dict[str, Any]] = None) -> None:
        """Autoplay highlights while on, Preset names the current preset,
        Restart disables while idle. Best-effort, like the main panel. Pass
        the refresh's snapshot to avoid a second player-state read."""
        if snapshot is None:
            snapshot = _status_snapshot(self._adapter, guild_id)
        by_id = {getattr(c, "custom_id", None): c for c in self.children}
        autoplay_item = by_id.get("music_panel:autoplay")
        if autoplay_item is not None:
            autoplay_item.style = (discord.ButtonStyle.success
                                   if snapshot.get("autoplay_enabled")
                                   else discord.ButtonStyle.secondary)
        preset_item = by_id.get("music_panel:preset")
        if preset_item is not None:
            preset = str(snapshot.get("audio_preset") or "off")
            preset_item.label = preset.capitalize() if preset != "off" else "Preset"
        dupes_item = by_id.get("music_panel:block_duplicates")
        if dupes_item is not None:
            dupes_item.style = (discord.ButtonStyle.success
                                if snapshot.get("block_duplicates")
                                else discord.ButtonStyle.secondary)
        restart_item = by_id.get("music_panel:restart")
        if restart_item is not None:
            restart_item.disabled = snapshot.get("current") is None

    async def _refresh_all(self, interaction: discord.Interaction) -> None:
        guild_id = interaction.guild.id if interaction.guild else None
        if guild_id is not None:
            # Both this view and the main panel render from the same state.
            snapshot = _status_snapshot(self._adapter, guild_id)
            self._sync(guild_id, snapshot)
            refresh = getattr(self._panel_view, "refresh_guild", None) if self._panel_view else None
            if callable(refresh):
                await _maybe_await(refresh(guild_id, snapshot=snapshot))
        message = interaction.message
        if message is not None:
            try:
                await message.edit(view=self)
            except discord.HTTPException:
                logger.debug("[Discord] music More-panel refresh edit failed", exc_info=True)

    async def _run(self, interaction: discord.Interaction, factory, ok_key: str) -> None:
        if not await _gate(self._adapter, interaction):
            return
        guild_id = interaction.guild.id
        deferred = await _defer_ephemeral(interaction)
        try:
            result = await _maybe_await(factory(guild_id))
        except Exception:  # health: allow BLE001 -- panel actions must answer the clicker, never raise into discord.py
            logger.debug("[Discord] music More-panel action failed", exc_info=True)
            result = {"ok": False, "error_code": "generic"}
        if result.get("ok"):
            await _reply_ephemeral(interaction, deferred,
                                   t(ok_key, **_ok_reply_fmt(result)))
        else:
            await _reply_ephemeral(interaction, deferred,
                                   error_text(result.get("error_code")))
        await self._refresh_all(interaction)

    @discord.ui.button(label="Restart", custom_id="music_panel:restart",
                       emoji="🔄", style=discord.ButtonStyle.secondary)
    async def restart_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run(interaction,
                        lambda gid: _maybe_await(self._adapter.music_restart(gid)),
                        "gateway.music.restarted")

    @discord.ui.button(label="Loop", custom_id="music_panel:loop",
                       emoji="🔁", style=discord.ButtonStyle.secondary)
    async def loop_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not await _gate(self._adapter, interaction):
            return
        guild_id = interaction.guild.id
        deferred = await _defer_ephemeral(interaction)
        try:
            result = await _maybe_await(self._adapter.music_loop(guild_id))
        except Exception:  # health: allow BLE001 -- panel actions must answer the clicker, never raise into discord.py
            logger.debug("[Discord] music More-panel loop action failed", exc_info=True)
            result = {"ok": False, "error_code": "generic"}
        if result.get("ok"):
            key = {"track": "gateway.music.loop_track", "queue": "gateway.music.loop_queue",
                   "off": "gateway.music.loop_off"}.get(
                        result.get("loop_mode"), "gateway.music.loop_off")
            await _reply_ephemeral(interaction, deferred, t(key))
        else:
            await _reply_ephemeral(interaction, deferred,
                                   error_text(result.get("error_code")))
        await self._refresh_all(interaction)

    @discord.ui.button(label="Shuffle", custom_id="music_panel:shuffle",
                       emoji="🔀", style=discord.ButtonStyle.secondary)
    async def shuffle_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run(
            interaction,
            lambda gid: _maybe_await(self._adapter.music_shuffle(gid)),
            "gateway.music.shuffled")

    @discord.ui.button(label="Autoplay", custom_id="music_panel:autoplay",
                       emoji="📻", style=discord.ButtonStyle.secondary)
    async def autoplay_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not await _gate(self._adapter, interaction):
            return
        guild_id = interaction.guild.id
        deferred = await _defer_ephemeral(interaction)
        try:
            result = await _maybe_await(self._adapter.music_autoplay(guild_id, None))
        except Exception:  # health: allow BLE001 -- panel actions must answer the clicker, never raise into discord.py
            logger.debug("[Discord] music More-panel autoplay action failed", exc_info=True)
            result = {"ok": False, "error_code": "generic"}
        if result.get("ok"):
            key = ("gateway.music.autoplay_on" if result.get("autoplay_enabled")
                   else "gateway.music.autoplay_off")
            await _reply_ephemeral(interaction, deferred, t(key))
        else:
            await _reply_ephemeral(interaction, deferred,
                                   error_text(result.get("error_code")))
        await self._refresh_all(interaction)

    @discord.ui.button(label="Preset", custom_id="music_panel:preset",
                       emoji="🎚️", style=discord.ButtonStyle.secondary)
    async def preset_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not await _gate(self._adapter, interaction):
            return
        guild_id = interaction.guild.id
        deferred = await _defer_ephemeral(interaction)
        try:
            result = await _maybe_await(self._adapter.music_preset(guild_id, None))
        except Exception:  # health: allow BLE001 -- panel actions must answer the clicker, never raise into discord.py
            logger.debug("[Discord] music More-panel preset action failed", exc_info=True)
            result = {"ok": False, "error_code": "generic"}
        if result.get("ok"):
            await _reply_ephemeral(
                interaction, deferred,
                t("gateway.music.preset_set", preset=result.get("audio_preset") or "?"))
        else:
            await _reply_ephemeral(interaction, deferred,
                                   error_text(result.get("error_code")))
        await self._refresh_all(interaction)

    @discord.ui.button(label="Stats", custom_id="music_panel:stats",
                       emoji="📊", style=discord.ButtonStyle.secondary)
    async def stats_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not await _gate(self._adapter, interaction):
            return
        snapshot = self._adapter.music_status(interaction.guild.id)
        stats = snapshot.get("stats") if isinstance(snapshot, dict) else None
        await interaction.response.send_message(
            _format_panel_stats(stats or {}), ephemeral=True)

    @discord.ui.button(label="Dupes", custom_id="music_panel:block_duplicates",
                       emoji="🚫", style=discord.ButtonStyle.secondary)
    async def dupes_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not await _gate(self._adapter, interaction):
            return
        guild_id = interaction.guild.id
        deferred = await _defer_ephemeral(interaction)
        try:
            snapshot = self._adapter.music_status(guild_id)
        except Exception:  # health: allow BLE001 -- toggle reads are best-effort
            logger.debug("[Discord] music More-panel dupes-toggle status failed", exc_info=True)
            snapshot = {}
        enabled = not (snapshot.get("block_duplicates")
                       if isinstance(snapshot, dict) else False)
        try:
            result = await _maybe_await(
                self._adapter.music_set_block_duplicates(guild_id, enabled))
        except Exception:  # health: allow BLE001 -- panel actions must answer the clicker, never raise into discord.py
            logger.debug("[Discord] music More-panel dupes-toggle action failed", exc_info=True)
            result = {"ok": False, "error_code": "generic"}
        if result.get("ok"):
            key = ("gateway.music.duplicates_on" if result.get("block_duplicates")
                   else "gateway.music.duplicates_off")
            await _reply_ephemeral(interaction, deferred, t(key))
        else:
            await _reply_ephemeral(interaction, deferred,
                                   error_text(result.get("error_code")))
        await self._refresh_all(interaction)

    @discord.ui.button(label="Clear", custom_id="music_panel:clear",
                       emoji="🧹", style=discord.ButtonStyle.secondary)
    async def clear_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run(
            interaction,
            lambda gid: _maybe_await(self._adapter.music_clear(gid)),
            "gateway.music.cleared_queue")

    @discord.ui.button(label="Stop", custom_id="music_panel:stop",
                       emoji="⏹️", style=discord.ButtonStyle.danger)
    async def stop_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run(interaction, self._adapter.music_stop, "gateway.music.stopped")

    @discord.ui.button(label="Leave", custom_id="music_panel:leave",
                       emoji="🚪", style=discord.ButtonStyle.danger)
    async def leave_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not await _gate(self._adapter, interaction):
            return
        guild_id = interaction.guild.id
        deferred = await _defer_ephemeral(interaction)
        await _maybe_await(self._adapter.music_stop(guild_id))
        await self._adapter.leave_voice_channel(guild_id)
        await _reply_ephemeral(interaction, deferred,
                               t("platform.discord.music_panel.left"))
        await self._refresh_all(interaction)

    @discord.ui.button(label="Delete panel", custom_id="music_panel:panel_delete",
                       emoji="🗑️", style=discord.ButtonStyle.danger)
    async def panel_delete_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not await _gate(self._adapter, interaction):
            return
        guild_id = interaction.guild.id
        deferred = await _defer_ephemeral(interaction)
        delete = getattr(self._adapter, "delete_music_panel", None)
        try:
            deleted = await _maybe_await(delete(guild_id)) if callable(delete) else False
        except Exception:  # health: allow BLE001 -- panel delete must answer the clicker, never raise
            logger.debug("[Discord] music panel delete action failed", exc_info=True)
            deleted = False
        key = ("gateway.music.panel_deleted" if deleted
               else "gateway.music.error_no_panel")
        await _reply_ephemeral(interaction, deferred, t(key))
        await self._refresh_all(interaction)


class MusicVolumeModal(discord.ui.Modal):
    """Ask for a volume percent (0-100) for the Volume button."""

    def __init__(self, adapter: Any, panel_view: Any = None):
        super().__init__(title=t("platform.discord.music_panel.volume_modal_title"))
        self._adapter = adapter
        self._panel_view = panel_view
        self.percent_input = discord.ui.TextInput(
            label=t("platform.discord.music_panel.volume_label"),
            placeholder="50",
            required=True,
            style=discord.TextStyle.short,
            max_length=10,
        )
        self.add_item(self.percent_input)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        if not await _gate(self._adapter, interaction):
            return
        guild_id = interaction.guild.id
        raw = self.percent_input.value.strip().rstrip("%")
        try:
            percent = int(float(raw))
        except (ValueError, OverflowError):  # float("inf") overflows int()
            percent = -1
        if not 0 <= percent <= 100:
            await interaction.response.send_message(
                error_text("bad_volume"), ephemeral=True)
            return
        try:
            result = await _maybe_await(
                self._adapter.music_set_volume(guild_id, percent / 100.0))
        except Exception:  # health: allow BLE001 -- panel actions must answer the clicker, never raise into discord.py
            logger.debug("[Discord] music panel volume action failed", exc_info=True)
            result = {"ok": False, "error_code": "generic"}
        if result.get("ok"):
            await interaction.response.send_message(
                t("gateway.music.volume_set", percent=percent), ephemeral=True)
        else:
            await interaction.response.send_message(
                error_text(result.get("error_code")), ephemeral=True)
        refresh = getattr(self._panel_view, "refresh_guild", None) if self._panel_view else None
        if callable(refresh):
            await _maybe_await(refresh(guild_id))


class MusicSleepModal(discord.ui.Modal):
    """Ask for a sleep-timer value: minutes, a duration like 90s/1h, 'track',
    or 'off' — the panel equivalent of /music sleep."""

    def __init__(self, adapter: Any, panel_view: Any = None):
        super().__init__(title=t("platform.discord.music_panel.sleep_modal_title"))
        self._adapter = adapter
        self._panel_view = panel_view
        self.value_input = discord.ui.TextInput(
            label=t("platform.discord.music_panel.sleep_label"),
            placeholder="30 / 90s / 1h / track / off",
            required=True,
            style=discord.TextStyle.short,
            max_length=20,
        )
        self.add_item(self.value_input)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        if not await _gate(self._adapter, interaction):
            return
        guild_id = interaction.guild.id
        token = self.value_input.value.strip().split()[0].lower() if self.value_input.value.strip() else ""
        try:
            if token in {"off", "cancel", "none", "0"}:
                result = await _maybe_await(self._adapter.music_sleep_off(guild_id))
            elif token in {"track", "end", "current", "after"}:
                result = await _maybe_await(self._adapter.music_sleep_after_track(guild_id))
            else:
                minutes = _parse_sleep_minutes(token)
                if minutes is None:
                    await interaction.response.send_message(
                        error_text("bad_sleep"), ephemeral=True)
                    return
                result = await _maybe_await(
                    self._adapter.music_sleep_minutes(guild_id, minutes))
        except Exception:  # health: allow BLE001 -- panel actions must answer the clicker, never raise into discord.py
            logger.debug("[Discord] music panel sleep action failed", exc_info=True)
            result = {"ok": False, "error_code": "generic"}
        if not result.get("ok"):
            await interaction.response.send_message(
                error_text(result.get("error_code")), ephemeral=True)
        elif result.get("sleep_after_track"):
            await interaction.response.send_message(
                t("gateway.music.sleep_after_track_set"), ephemeral=True)
        elif result.get("sleep_remaining_seconds") is None:
            await interaction.response.send_message(
                t("gateway.music.sleep_off"), ephemeral=True)
        else:
            duration = _fmt_duration(result.get("sleep_remaining_seconds")) or "?"
            await interaction.response.send_message(
                t("gateway.music.sleep_set", duration=duration), ephemeral=True)
        refresh = getattr(self._panel_view, "refresh_guild", None) if self._panel_view else None
        if callable(refresh):
            await _maybe_await(refresh(guild_id))


def _parse_sleep_minutes(token: str) -> Optional[float]:
    """Sleep modal token to minutes: bare number = minutes; ``90s``/``2m``/
    ``1h`` suffixes and ``1:30`` are durations. None when unparsable."""
    text = (token or "").strip().lower()
    if not text:
        return None
    if ":" in text:
        parts = text.split(":")
        if len(parts) != 2:
            return None
        try:
            minutes, seconds = float(parts[0]), float(parts[1])
        except ValueError:
            return None
        if minutes < 0 or seconds < 0 or seconds >= 60:
            return None
        return minutes + seconds / 60.0
    suffix = text[-1:] if text and text[-1].isalpha() else ""
    number = text[:-1] if suffix else text
    try:
        value = float(number)
    except ValueError:
        return None
    if value < 0:
        return None
    return {"s": value / 60.0, "m": value, "h": value * 60.0}.get(suffix, value if not suffix else None)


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
        # Extraction is network-bound and can far exceed Discord's ~3s
        # initial-response window: defer first, answer via followup.
        deferred = await _defer_ephemeral(interaction)
        result = await self._adapter.play_music_for_user(
            guild_id, self.url_input.value.strip(),
            user_id=interaction.user.id,
            user_name=getattr(interaction.user, "display_name", None),
            channel=interaction.channel,
            play_next=self._play_next)
        if not result.get("ok"):
            await _reply_ephemeral(interaction, deferred,
                                   error_text(result.get("error_code")))
            return
        reply = await _play_reply(result, play_next=self._play_next)
        await _reply_ephemeral(interaction, deferred, reply)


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


# Panel search fetches one batch of results and pages through it locally.
_SEARCH_FETCH_LIMIT = 25
_SEARCH_PAGE_SIZE = 5


class MusicSearchModal(discord.ui.Modal):
    """Ask for a song name; on submit, offer the top matches in a picker."""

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
        deferred = await _defer_ephemeral(interaction)
        query = self.query_input.value.strip()
        search = getattr(self._adapter, "search_music", None)
        if not callable(search) or not query:
            await _reply_ephemeral(interaction, deferred, error_text("no_results"))
            return
        try:
            result = await _maybe_await(search(query, limit=_SEARCH_FETCH_LIMIT))
        except Exception:  # health: allow BLE001 -- panel actions must answer the clicker, never raise into discord.py
            logger.debug("[Discord] music search action failed", exc_info=True)
            result = {"ok": False, "error_code": "generic"}
        if not result.get("ok"):
            await _reply_ephemeral(interaction, deferred,
                                   error_text(result.get("error_code")))
            return
        results = result.get("results") or []
        if not results:
            await _reply_ephemeral(interaction, deferred, error_text("no_results"))
            return
        view = MusicSearchView(self._adapter, self._panel_view, results,
                               guild_id=interaction.guild.id)
        await _reply_ephemeral(interaction, deferred,
                               t("platform.discord.music_panel.search_pick"),
                               view=view)


class MusicSearchView(discord.ui.View):
    """Ephemeral top-matches picker shown after a panel search.

    Results are fetched once (up to ``_SEARCH_FETCH_LIMIT``) and paged
    locally, five per page, with Prev/Next buttons (hidden on one page)."""

    def __init__(self, adapter: Any, panel_view: Any, results: list[dict], *,
                 guild_id: int):
        super().__init__(timeout=180)
        self._adapter = adapter
        self._panel_view = panel_view
        self._guild_id = int(guild_id)
        self._results = list(results)[:_SEARCH_FETCH_LIMIT]
        self._page = 0
        self.results_select = discord.ui.Select(
            placeholder=t("platform.discord.music_panel.search_placeholder"),
            options=[],
        )
        self.results_select.callback = self._on_select
        self.results_select.row = 0
        self.add_item(self.results_select)
        self._prev_btn = discord.ui.Button(
            label="Prev", emoji="◀️", style=discord.ButtonStyle.secondary,
            custom_id="music_search:prev", row=1)
        self._prev_btn.callback = self._on_prev
        self._next_btn = discord.ui.Button(
            label="Next", emoji="▶️", style=discord.ButtonStyle.secondary,
            custom_id="music_search:next", row=1)
        self._next_btn.callback = self._on_next
        self._sync()

    def _pages(self) -> int:
        return max(1, (len(self._results) + _SEARCH_PAGE_SIZE - 1) // _SEARCH_PAGE_SIZE)

    def _sync(self) -> None:
        pages = self._pages()
        self._page = min(max(0, self._page), pages - 1)
        start = self._page * _SEARCH_PAGE_SIZE
        self.results_select.options = [
            discord.SelectOption(
                label=str(track.get("title") or "?")[:100],
                value=str(track.get("url") or ""),
                description=_fmt_duration(track.get("duration")) or None)
            for track in self._results[start:start + _SEARCH_PAGE_SIZE]
            if isinstance(track, dict)]
        if pages > 1:
            self.results_select.placeholder = t(
                "platform.discord.music_panel.search_paging",
                page=self._page + 1, pages=pages)
        self._prev_btn.disabled = self._page == 0
        self._next_btn.disabled = self._page >= pages - 1
        for button in (self._prev_btn, self._next_btn):
            if pages > 1 and button not in self.children:
                self.add_item(button)
            elif pages <= 1 and button in self.children:
                self.remove_item(button)

    async def _turn_page(self, interaction: discord.Interaction, delta: int) -> None:
        if not await _gate(self._adapter, interaction):
            return
        new_page = min(max(0, self._page + delta), self._pages() - 1)
        if new_page == self._page:
            return
        self._page = new_page
        self._sync()
        try:
            await interaction.response.edit_message(view=self)
        except Exception:  # health: allow BLE001 -- paging is cosmetic; picker stays usable
            logger.debug("[Discord] music search paging failed", exc_info=True)

    async def _on_prev(self, interaction: discord.Interaction) -> None:
        await self._turn_page(interaction, -1)

    async def _on_next(self, interaction: discord.Interaction) -> None:
        await self._turn_page(interaction, 1)

    async def _on_select(self, interaction: discord.Interaction) -> None:
        if not await _gate(self._adapter, interaction):
            return
        deferred = await _defer_ephemeral(interaction)
        values = (interaction.data or {}).get("values") or []
        url = str(values[0]) if values else ""
        if not url:
            await _reply_ephemeral(interaction, deferred, error_text("no_results"))
            return
        result = await self._adapter.play_music_for_user(
            self._guild_id, url,
            user_id=interaction.user.id,
            user_name=getattr(interaction.user, "display_name", None),
            channel=interaction.channel)
        if not result.get("ok"):
            await _reply_ephemeral(interaction, deferred,
                                   error_text(result.get("error_code")))
            return
        await _reply_ephemeral(interaction, deferred, await _play_reply(result))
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
