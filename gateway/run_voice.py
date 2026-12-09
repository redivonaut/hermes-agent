"""Voice-channel / auto-TTS methods for GatewayRunner (split out of ``gateway/run.py``; bound via
the MRO). ``gateway.run`` internals are imported lazily inside method bodies (import cycle), so
``patch("gateway.run.X")`` keeps intercepting them at call time."""

from __future__ import annotations

from pm import install_hint
import asyncio
import functools
import json
import logging
import os
import re
import time
import weakref
from contextlib import suppress
from difflib import SequenceMatcher
from types import SimpleNamespace
from typing import Dict, List, Optional

from agent.i18n import t
from gateway.config import Platform
from gateway.platforms.base import build_auto_tts_output_path
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource

logger = logging.getLogger("gateway.run")  # log-record parity with the origin module

# Adapter-side per-chat auto-TTS override sets (``/voice off`` vs explicit ``/voice on``/``tts``).
_OFF_SET, _ON_SET = "_auto_tts_disabled_chats", "_auto_tts_enabled_chats"
_VOICE_MODES = {"off", "voice_only", "all"}


def _is_platform_name(segment: str) -> bool:
    try:
        Platform(segment)
    except ValueError:
        return False
    return True


def _is_legacy_voice_key(key: str) -> bool:
    """True for a pre-#12542 bare ``chat_id`` key. Chat ids may contain ``:`` themselves (Matrix
    ``!room:server``, Signal and SimpleX ``group:<id>``), so a key is prefixed only when it starts
    with ``<platform>:`` or ``<profile>:<platform>:``, never merely because it has a colon."""
    parts = key.split(":", 2)
    return not (_is_platform_name(parts[0]) or (len(parts) == 3 and _is_platform_name(parts[1])))


def _owner_voice_config(owner_profile: Optional[str]) -> dict:
    """The ``voice`` block of the adapter OWNER's config. Secondary startup and reconnect sync after
    leaving ``_profile_runtime_scope``, so an ambient read would copy the launch profile's settings."""
    from hermes_cli.config import load_config  # lazy: no gateway -> hermes_cli module dep

    if not isinstance(owner_profile, str):  # primary adapter (None): the launch profile IS the owner
        return load_config().get("voice") or {}
    from gateway.run import _profile_runtime_scope
    from hermes_cli.profiles import get_profile_dir

    with _profile_runtime_scope(get_profile_dir(owner_profile), hydrate_secrets=False):
        return load_config().get("voice") or {}


class GatewayVoiceMixin:
    def _voice_key(self, platform: Platform, chat_id: str, profile: Optional[str] = None) -> str:
        """``<profile>:<platform>:<chat_id>`` under multiplexing (else two bots in one channel
        share a key and one ``/voice`` flips the other's); default keeps ``<platform>:<chat>``.

        Under multiplexing the key is additionally namespaced by the profile whose bot speaks in the chat
        (``<profile>:<platform>:<chat_id>``); the default profile keeps the historical
        ``<platform>:<chat_id>`` shape so persisted state stays valid. See #75198.
        """
        base = f"{platform.value}:{chat_id}"
        profile = profile.strip() if isinstance(profile, str) else ""
        return base if not profile or profile == "default" else f"{profile}:{base}"

    def _voice_key_for_source(self, source: SessionSource) -> str:
        """Voice mode belongs to the (bot, chat) pair: namespace is the profile that OWNS the
        receiving adapter, not the routed profile."""
        profile = self._adapter_profile_for_source(source)
        return self._voice_key(source.platform, source.chat_id, profile=profile)

    def _bind_voice_input_callback(self, adapter) -> None:
        """Route voice transcripts back through the adapter that captured them."""
        if hasattr(adapter, "_voice_input_callback"):
            adapter._voice_input_callback = functools.partial(
                self._handle_voice_channel_input, adapter=adapter)

    def _load_voice_modes(self) -> dict[str, str]:
        try:
            data = json.loads(self._VOICE_MODE_PATH.read_text(encoding="utf-8-sig"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return {}
        if not isinstance(data, dict):
            return {}
        items = {str(k): m for k, m in data.items() if m in _VOICE_MODES}
        # Only a colon-free key is certainly legacy here: a plugin platform that only a named profile
        # installs is not registered yet at load time, so its ``<profile>:<platform>:`` key must stay.
        # A colon-bearing legacy key (Matrix ``!room:server``) is kept as is and read in the sync.
        for key, mode in [(k, m) for k, m in items.items() if ":" not in k]:
            # Legacy pre-#12542 key (no platform). Keep ``off``, so a saved ``/voice off`` still
            # suppresses auto-TTS after the upgrade (#14025); drop voice_only/all, which would
            # speak on a platform the user never turned voice on for.
            if mode == "off":
                logger.info(
                    "Keeping legacy unprefixed voice mode key %r (off) as an auto-TTS suppression "
                    "fallback; any /voice command on that chat writes a prefixed entry that wins.", key)
                continue
            del items[key]
            logger.warning(
                "Skipping legacy unprefixed voice mode key %r (mode=%s) during migration. "
                "Re-enable voice mode on that chat to rebuild the prefixed key.", key, mode)
        return items

    def _save_voice_modes(self) -> None:
        try:
            self._VOICE_MODE_PATH.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(self._voice_mode, indent=2)
            self._VOICE_MODE_PATH.write_text(payload, encoding="utf-8")
        except OSError as e:
            logger.warning("Failed to save voice modes: %s", e)

    @staticmethod
    def _toggle_adapter_auto_tts_set(adapter, chat_id: str, on: bool, *, enable: bool) -> None:
        """Add/discard ``chat_id`` in the adapter's enabled (``enable=True``) or disabled set;
        adding also clears the other set (``/voice off`` and ``/voice on``/``tts`` override)."""
        add_to, clear_from = (_ON_SET, _OFF_SET) if enable else (_OFF_SET, _ON_SET)
        if not isinstance(target := getattr(adapter, add_to, None), set):
            return
        if not on:
            target.discard(chat_id)
            return
        target.add(chat_id)
        if isinstance(other := getattr(adapter, clear_from, None), set):
            other.discard(chat_id)

    def _set_adapter_auto_tts_disabled(self, adapter, chat_id: str, disabled: bool) -> None:
        self._toggle_adapter_auto_tts_set(adapter, chat_id, disabled, enable=False)

    def _set_adapter_auto_tts_enabled(self, adapter, chat_id: str, enabled: bool) -> None:
        self._toggle_adapter_auto_tts_set(adapter, chat_id, enabled, enable=True)

    def _apply_voice_mode(self, adapter, voice_key: str, chat_id: str, mode: str) -> None:
        """Record+persist ``mode``; mirror into adapter sets (``off`` -> disabled, else enabled)."""
        self._voice_mode[voice_key] = mode
        self._save_voice_modes()
        self._toggle_adapter_auto_tts_set(adapter, chat_id, True, enable=mode != "off")

    def _sync_voice_mode_state_to_adapter(self, adapter) -> None:
        """Restore persisted /voice state into a live adapter: ``_auto_tts_default`` from
        ``voice.auto_tts`` and scope from ``voice.auto_tts_mode``; enabled (voice_only/all) /
        disabled (off) sets from ``_voice_mode``."""
        platform = getattr(adapter, "platform", None)
        if not isinstance(platform, Platform):
            return
        chat_sets = [
            (chats, modes)
            for name, modes in ((_OFF_SET, {"off"}), (_ON_SET, {"voice_only", "all"}))
            if isinstance(chats := getattr(adapter, name, None), set)
        ]
        if not chat_sets:
            return
        try:
            voice_cfg = _owner_voice_config(getattr(adapter, "_owner_profile", None))
            auto_tts_default = bool(voice_cfg.get("auto_tts", False))
            auto_tts_mode = str(voice_cfg.get("auto_tts_mode", "all")).strip().lower()
            if auto_tts_mode not in {"all", "voice_only"}:
                logger.warning("Invalid voice.auto_tts_mode=%r; falling back to 'all'", auto_tts_mode)
                auto_tts_mode = "all"
        except Exception:
            logger.warning("Failed to load global voice settings", exc_info=True)
            auto_tts_default = False
            auto_tts_mode = "all"
        if hasattr(adapter, "_auto_tts_default"):
            # A2A never inherits the global speak default. The flag is written by
            # Desktop "Read replies aloud" / voice.auto_tts and is meant for human
            # chat surfaces; an agent peer's replies must stay text (its adapter has
            # no native send_voice, so auto-TTS would synthesize an MP3 and then
            # fail delivery) — /voice scoped modes never applied to A2A anyway.
            if platform.value == "a2a":
                adapter._auto_tts_default = False
            else:
                adapter._auto_tts_default = auto_tts_default
        if hasattr(adapter, "_auto_tts_mode"):
            adapter._auto_tts_mode = auto_tts_mode
        prefix = self._voice_key(platform, "", profile=getattr(adapter, "_owner_profile", None))
        explicit = {key[len(prefix):] for key in self._voice_mode if key.startswith(prefix)}
        # A legacy unprefixed ``off`` row predates platform and profile keys, so it can only have
        # come from the default profile's bots; it suppresses where no explicit entry exists.
        legacy_off = set() if prefix != f"{platform.value}:" else {
            key for key, mode in self._voice_mode.items()
            if mode == "off" and _is_legacy_voice_key(key) and key not in explicit}
        for chats, modes in chat_sets:
            chats.clear()
            chats.update(key[len(prefix):] for key, mode in self._voice_mode.items()
                         if mode in modes and key.startswith(prefix))
            if "off" in modes:
                chats.update(legacy_off)

    @staticmethod
    def _raw_guild_id(event: MessageEvent) -> Optional[int]:
        """Guild named by the live Discord object (message, interaction, or voice-input stand-in)."""
        raw = getattr(event, "raw_message", None)
        if getattr(raw, "guild_id", None):  # slash command interaction
            return int(raw.guild_id)
        return guild.id if (guild := getattr(raw, "guild", None)) else None  # regular message

    @classmethod
    def _get_guild_id(cls, event: MessageEvent) -> Optional[int]:
        """The event's guild, for guild-scoped commands (/voice join, leave, status).

        An event rebuilt without its platform object (native-admission restore) still names its guild
        on the source. That says where the chat lives, not who is listening to a call: audience
        decisions go through ``_voice_call_guild_for``."""
        if (guild_id := cls._raw_guild_id(event)) is not None:
            return guild_id
        source = getattr(event, "source", None)
        scope = str(getattr(source, "scope_id", None) or "")
        return int(scope) if getattr(source, "platform", None) == Platform.DISCORD and scope.isdigit() else None

    def _voice_call_guild_for(self, event: MessageEvent, source: SessionSource, adapter) -> Optional[int]:
        """Guild whose voice call is this turn's audience: its speech plays there, and the agent is
        told about that call.

        The live Discord object proves the guild. Without it (background completion, native-admission
        restore) only the call's binding does: the guild whose bound text channel is this chat, or the
        parent of this thread. A guild alone is not enough, since a call bound to channel A must not
        speak a reply that belongs to channel B of the same server."""
        if (guild_id := self._raw_guild_id(event)) is not None:
            return guild_id
        bindings = getattr(adapter, "_voice_text_channels", None)
        if source.platform != Platform.DISCORD or not isinstance(bindings, dict):
            return None
        chats = {str(c) for c in (source.chat_id, source.parent_chat_id) if c}
        return next((int(gid) for gid, text_ch_id in list(bindings.items())
                     if str(text_ch_id) in chats), None)

    async def _handle_voice_channel_join(self, event: MessageEvent) -> str:
        adapter = self._delivery_adapter_for(event.source)
        if not hasattr(adapter, "join_voice_channel"):
            return t("gateway.voice.channel_unsupported")
        guild_id = self._get_guild_id(event)
        if not guild_id:
            return t("gateway.voice.channel_guild_only")
        voice_channel = await adapter.get_user_voice_channel(guild_id, event.source.user_id)
        if not voice_channel:
            return t("gateway.voice.channel_not_in_voice")
        # Wire callbacks BEFORE join so voice input arriving right after connection is not lost.
        self._bind_voice_input_callback(adapter)
        voice_profile = self._adapter_profile_for_source(event.source)
        if hasattr(adapter, "_on_voice_disconnect"):
            adapter._on_voice_disconnect = functools.partial(
                self._handle_voice_timeout_cleanup, adapter=adapter)
        # Let the adapter's inactivity timer see the live voice-reply mode so it doesn't
        # disconnect a deliberately text-only (/voice off) session.
        if hasattr(adapter, "_voice_mode_getter"):
            adapter._voice_mode_getter = lambda chat_id: self._voice_mode.get(
                self._voice_key(Platform.DISCORD, str(chat_id), profile=voice_profile), "off")
        try:
            success = await adapter.join_voice_channel(voice_channel)
        except Exception as e:
            logger.warning("Failed to join voice channel: %s", e)
            adapter._voice_input_callback = None
            if not any(tok in str(e).lower() for tok in ("pynacl", "nacl", "davey")):
                return t("gateway.voice.channel_join_failed", error=e)
            return t("gateway.voice.channel_deps_missing", hint=install_hint("discord"))
        if not success:
            adapter._voice_input_callback = None
            return t("gateway.voice.channel_join_permissions")
        text_channel_id = int(event.source.chat_id)
        # Moving to another text channel drops speech buffered for the old one (a same-channel rejoin
        # keeps it); nothing awaits between this and the binding write, so no poll sees the gap.
        previous = adapter._voice_text_channels.get(guild_id)
        if previous is not None and previous != text_channel_id and hasattr(adapter, "discard_pending_voice_input"):
            adapter.discard_pending_voice_input(guild_id)
        adapter._voice_text_channels[guild_id] = text_channel_id
        if hasattr(adapter, "_voice_sources"):
            adapter._voice_sources[guild_id] = event.source.to_dict()
        self._apply_voice_mode(adapter, self._voice_key_for_source(event.source),
                               event.source.chat_id, "all")
        return t("gateway.voice.channel_joined", name=voice_channel.name)

    async def _handle_voice_channel_leave(self, event: MessageEvent) -> str:
        adapter = self._delivery_adapter_for(event.source)
        guild_id = self._get_guild_id(event)
        if not (guild_id and hasattr(adapter, "leave_voice_channel")
                and hasattr(adapter, "is_in_voice_channel")
                and adapter.is_in_voice_channel(guild_id)):
            return t("gateway.voice.channel_not_joined")
        try:
            await adapter.leave_voice_channel(guild_id)
        except Exception as e:
            logger.warning("Error leaving voice channel: %s", e)
        # Always clean up state even if leave raised an exception
        self._apply_voice_mode(adapter, self._voice_key_for_source(event.source),
                               event.source.chat_id, "off")
        if hasattr(adapter, "_voice_input_callback"):
            adapter._voice_input_callback = None
        return t("gateway.voice.channel_left")

    # --- /music (YouTube playback in the bound Discord voice channel) ---

    _MUSIC_VERBS = {"play", "next", "playnext", "search", "skip", "pause", "resume", "back", "previous", "restart", "seek", "forward", "rewind", "undo", "sleep", "stop", "queue", "now", "status", "progress", "volume", "leave", "panel", "loop", "shuffle", "remove", "move", "clear", "autoplay", "radio", "preset", "audio", "lyrics", "stats", "recent", "duplicates", "recommend"}

    @staticmethod
    async def _music_call(fn, *args, **kwargs):
        result = fn(*args, **kwargs)
        if asyncio.iscoroutine(result):
            return await result
        return result

    @staticmethod
    def _music_error_reply(code: Optional[str]) -> str:
        return t(f"gateway.music.error_{code}") if code in {
            "not_youtube", "unsupported_url", "bad_url", "extract_failed", "yt_dlp_missing", "queue_full",
            "nothing_playing", "no_mixer", "ffmpeg_missing", "not_connected", "numpy_missing",
            "invalid_position", "bad_loop_mode", "no_results", "no_previous",
            "nothing_to_undo", "bad_seek", "bad_sleep", "bad_preset",
            "duplicate_track", "no_recommendations",
        } else t("gateway.music.error_generic")

    @staticmethod
    def _format_track_duration(duration) -> str:
        if not isinstance(duration, (int, float)) or duration < 0:
            return ""
        total = int(duration)
        hours, rem = divmod(total, 3600)
        minutes, seconds = divmod(rem, 60)
        return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"

    @staticmethod
    def _music_safe_title(value) -> str:
        """Track title safe for plain-text chat replies: titles are untrusted
        metadata, so neutralize mass/user/role mention syntax."""
        title = str(value or "?")
        return (title.replace("@everyone", "@\u200beveryone")
                .replace("@here", "@\u200bhere")
                .replace("<@", "<@\u200b"))

    @staticmethod
    def _music_requester_suffix(track: dict) -> str:
        name = (track.get("requested_by_name") or track.get("requester")
                or track.get("requested_by"))
        if not name:
            return ""
        safe = str(name).replace("@everyone", "@\u200beveryone").replace("@here", "@\u200bhere")
        return t("gateway.music.requested_by", name=safe)

    def _music_sleep_status_line(self, snapshot: dict) -> str:
        """Sleep-timer line for a status snapshot ("" when no timer is set)."""
        if snapshot.get("sleep_after_track"):
            return t("gateway.music.sleep_status_after")
        remaining = snapshot.get("sleep_remaining_seconds")
        if isinstance(remaining, (int, float)):
            duration = self._format_track_duration(remaining)
            if duration:
                return t("gateway.music.sleep_status_in", duration=duration)
        return ""

    def _format_music_status(self, snapshot: dict, *, queue_only: bool = False) -> str:
        current = snapshot.get("current") if isinstance(snapshot, dict) else None
        queue = snapshot.get("queue") or []
        last_skipped = snapshot.get("last_skipped") if isinstance(snapshot, dict) else None
        if not current and not queue:
            lines = [t("gateway.music.idle")]
            if last_skipped:
                lines.append(t("gateway.music.last_skipped",
                               title=self._music_safe_title(last_skipped.get("title"))))
            return "\n".join(lines)
        lines: list[str] = []
        if current:
            dur = self._format_track_duration(current.get("duration"))
            pos = self._format_track_duration(snapshot.get("position_seconds"))
            line = t("gateway.music.now_playing", title=self._music_safe_title(current.get("title")))
            if dur and pos:
                remaining = self._format_track_duration(
                    snapshot.get("remaining_seconds"))
                line += t("gateway.music.progress_suffix", position=pos,
                          duration=dur, remaining=remaining or "?")
            elif dur:
                line += f" ({dur})"
            elif pos:
                line += f" ({pos})"
            line += self._music_requester_suffix(current)
            if snapshot.get("paused"):
                line += t("gateway.music.paused_suffix")
            lines.append(line)
        if queue_only or current:
            lines.extend(self._format_music_queue_lines(queue, queue_only=queue_only))
        loop_mode = snapshot.get("loop_mode") if isinstance(snapshot, dict) else None
        if loop_mode and loop_mode != "off":
            lines.append(t("gateway.music.loop_status", mode=loop_mode))
        if isinstance(snapshot, dict) and snapshot.get("autoplay_enabled"):
            lines.append(t("gateway.music.autoplay_status_on"))
        preset = snapshot.get("audio_preset") if isinstance(snapshot, dict) else None
        if preset and preset != "off":
            lines.append(t("gateway.music.preset_status", preset=preset))
        if isinstance(snapshot, dict):
            if sleep_line := self._music_sleep_status_line(snapshot):
                lines.append(sleep_line)
            eta = snapshot.get("queue_remaining_seconds")
            if isinstance(eta, (int, float)) and eta > 0:
                eta_text = self._format_track_duration(eta)
                if eta_text:
                    lines.append(t("gateway.music.queue_eta", eta=eta_text))
        if last_skipped:
            lines.append(t("gateway.music.last_skipped",
                           title=self._music_safe_title(last_skipped.get("title"))))
        return "\n".join(lines)

    def _format_music_queue_lines(self, queue: list, *, queue_only: bool = False) -> list[str]:
        if not queue:
            return [t("gateway.music.queue_empty")] if queue_only else []
        lines = []
        for i, track in enumerate(queue[:10], 1):
            dur = self._format_track_duration(track.get("duration"))
            line = t("gateway.music.queue_line", position=i, title=self._music_safe_title(track.get("title")))
            if dur:
                line += f" ({dur})"
            line += self._music_requester_suffix(track)
            lines.append(line)
        if len(queue) > 10:
            lines.append(t("gateway.music.more_tracks", count=len(queue) - 10))
        return lines

    async def _ensure_music_voice_connected(self, event: MessageEvent, adapter, guild_id: int) -> Optional[str]:
        """Join/move the bot to the invoker's voice channel; None when ready to play."""
        if not hasattr(adapter, "join_voice_channel"):
            return t("gateway.music.unsupported")
        user_vc = None
        if hasattr(adapter, "get_user_voice_channel"):
            user_vc = await adapter.get_user_voice_channel(guild_id, event.source.user_id)
        connected = bool(getattr(adapter, "is_in_voice_channel", None)
                         and adapter.is_in_voice_channel(guild_id))
        if user_vc is None:
            return None if connected else t("gateway.voice.channel_not_in_voice")
        # Wire callbacks BEFORE join so voice input arriving right after connection is not lost.
        self._bind_voice_input_callback(adapter)
        voice_profile = self._adapter_profile_for_source(event.source)
        if hasattr(adapter, "_on_voice_disconnect"):
            adapter._on_voice_disconnect = functools.partial(
                self._handle_voice_timeout_cleanup, adapter=adapter)
        if hasattr(adapter, "_voice_mode_getter"):
            adapter._voice_mode_getter = lambda chat_id: self._voice_mode.get(
                self._voice_key(Platform.DISCORD, str(chat_id), profile=voice_profile), "off")
        try:
            success = await adapter.join_voice_channel(
                user_vc, text_channel_id=int(event.source.chat_id),
                source=event.source.to_dict())
        except Exception as e:  # health: allow BLE001 -- join failures become a user reply, mirroring _handle_voice_channel_join
            logger.warning("Music voice join failed: %s", e)
            if not any(tok in str(e).lower() for tok in ("pynacl", "nacl", "davey")):
                return t("gateway.voice.channel_join_failed", error=e)
            return t("gateway.voice.channel_deps_missing", hint=install_hint("discord"))
        if not success:
            return t("gateway.voice.channel_join_permissions")
        return None

    @staticmethod
    def _parse_music_action(text: str, first: str, rest: str):
        if first in GatewayVoiceMixin._MUSIC_VERBS:
            return first, rest
        # Bare text plays: a URL plays that link, anything else is a search
        # query whose top match plays (resolved in _music_play).
        return "play", text

    async def _handle_music_control(self, event: MessageEvent, raw_args: str) -> str:
        """Handle /music [<youtube url>|skip|pause|resume|stop|queue|now|volume N|leave]."""
        adapter = self._delivery_adapter_for(event.source)
        if not hasattr(adapter, "play_music_youtube"):
            return t("gateway.music.unsupported")
        guild_id = self._get_guild_id(event)
        if not guild_id:
            return t("gateway.voice.channel_guild_only")
        text = (raw_args or "").strip()
        if not text:
            # Bare /music opens the control panel (its embed shows the same
            # now-playing/queue state as the old status reply).
            if hasattr(adapter, "send_music_panel"):
                sent = await self._music_call(
                    adapter.send_music_panel, guild_id, int(event.source.chat_id))
                if sent:
                    return ""  # the panel post itself is the reply
            snapshot = adapter.music_status(guild_id)
            if snapshot.get("current") or snapshot.get("queue"):
                return self._format_music_status(snapshot)
            return t("gateway.music.usage")
        tokens = text.split(None, 1)
        first = tokens[0].strip("<>").lower()
        rest = tokens[1].strip() if len(tokens) > 1 else ""
        parsed = self._parse_music_action(text, first, rest)
        if parsed is None:
            return t("gateway.music.usage")
        action, arg = parsed
        handlers = {
            "play": self._music_play,
            "next": functools.partial(self._music_play, play_next=True),
            "playnext": functools.partial(self._music_play, play_next=True),
            "search": self._music_search_action,
            "move": self._music_move_action,
            "skip": self._music_skip,
            "back": self._music_back_action,
            "previous": self._music_back_action,
            "restart": self._music_restart_action,
            "seek": self._music_seek_action,
            "forward": functools.partial(self._music_seek_by_action, direction=1.0),
            "rewind": functools.partial(self._music_seek_by_action, direction=-1.0),
            "undo": self._music_undo_action,
            "sleep": self._music_sleep_action,
            "pause": functools.partial(self._music_pause_resume, pause=True),
            "resume": functools.partial(self._music_pause_resume, pause=False),
            "stop": self._music_stop,
            "leave": self._music_leave,
            "queue": functools.partial(self._music_status_action, queue_only=True),
            "now": self._music_status_action,
            "status": self._music_status_action,
            "progress": self._music_status_action,
            "volume": self._music_volume_action,
            "panel": self._music_panel_action,
            "loop": self._music_loop_action,
            "shuffle": self._music_shuffle_action,
            "remove": self._music_remove_action,
            "clear": self._music_clear_action,
            "autoplay": self._music_autoplay_action,
            "radio": self._music_autoplay_action,
            "preset": self._music_preset_action,
            "audio": self._music_preset_action,
            "lyrics": self._music_lyrics_action,
            "stats": self._music_stats_action,
            "recent": self._music_recent_action,
            "duplicates": self._music_duplicates_action,
            "recommend": self._music_recommend_action,
        }
        return await handlers[action](event, adapter, guild_id, arg)

    @staticmethod
    def _music_looks_like_url(token: str) -> bool:
        """First-token URL test for play/next: a scheme, a www./known music
        host, a dotted host with a common TLD, or a direct media file."""
        text = (token or "").strip().lower()
        if not text:
            return False
        if "://" in text or text.startswith(("www.", "youtube.", "youtu.be")):
            return True
        host = text.split("/")[0].split("?")[0].split(":")[0]
        if any(host.endswith(suffix) for suffix in (
                "youtube.com", "youtu.be", "soundcloud.com", "bandcamp.com",
                "open.spotify.com")):
            return True
        if any(text.split("?")[0].endswith(ext) for ext in (
                ".mp3", ".m4a", ".ogg", ".wav", ".flac", ".aac", ".opus", ".webm")):
            return True
        parts = host.split(".")
        return len(parts) >= 2 and parts[-1] in {
            "com", "net", "org", "io", "co", "me", "fm", "gg", "xyz", "tv", "cc"}

    async def _music_resolve_url(self, adapter, arg: str):
        """Playable URL for a play/next argument: the first token when it is
        URL-like, else the top YouTube search match for the whole text.
        Returns ``(url, None)`` or ``(None, user-facing reply)``."""
        text = (arg or "").strip()
        if not text:
            return None, t("gateway.music.usage")
        first = text.split()[0].strip("<>")
        if self._music_looks_like_url(first):
            return first, None
        if not hasattr(adapter, "search_music"):
            return None, t("gateway.music.unsupported")
        result = await self._music_call(adapter.search_music, text)
        if not isinstance(result, dict) or not result.get("ok"):
            code = result.get("error_code") if isinstance(result, dict) else None
            return None, self._music_error_reply(code)
        results = result.get("results") or []
        url = str(results[0].get("url") or "") if results else ""
        if not url:
            return None, t("gateway.music.error_no_results")
        return url, None

    async def _music_play(self, event, adapter, guild_id, arg, *, play_next: bool = False) -> str:
        if not arg or not arg.strip():
            return t("gateway.music.usage")
        url, error = await self._music_resolve_url(adapter, arg)
        if error:
            return error
        if error := await self._ensure_music_voice_connected(event, adapter, guild_id):
            return error
        result = await self._music_call(
            adapter.play_music_youtube, guild_id, url,
            requested_by=str(event.source.user_id), play_next=play_next)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        if result.get("status") == "playing":
            reply = t("gateway.music.playing", title=self._music_safe_title(result.get("title")))
        elif play_next:
            reply = t("gateway.music.play_next", title=self._music_safe_title(result.get("title")))
        else:
            reply = t("gateway.music.queued", position=result.get("position", "?"),
                      title=self._music_safe_title(result.get("title")))
        added = int(result.get("added") or 1)
        if added > 1:
            reply += t("gateway.music.playlist_more", count=added - 1)
        return reply

    async def _music_search_action(self, event, adapter, guild_id, arg) -> str:
        query = (arg or "").strip()
        if not query:
            return t("gateway.music.usage")
        if not hasattr(adapter, "search_music"):
            return t("gateway.music.unsupported")
        result = await self._music_call(adapter.search_music, query)
        if not isinstance(result, dict) or not result.get("ok"):
            code = result.get("error_code") if isinstance(result, dict) else None
            return self._music_error_reply(code)
        results = result.get("results") or []
        if not results:
            return t("gateway.music.error_no_results")
        lines = [t("gateway.music.search_header", query=query)]
        for i, track in enumerate(results, 1):
            line = t("gateway.music.queue_line", position=i, title=self._music_safe_title(track.get("title")))
            dur = self._format_track_duration(track.get("duration"))
            if dur:
                line += f" ({dur})"
            lines.append(line)
        lines.append(t("gateway.music.search_hint"))
        return "\n".join(lines)

    async def _music_move_action(self, event, adapter, guild_id, arg) -> str:
        if not hasattr(adapter, "music_move"):
            return t("gateway.music.unsupported")
        parts = (arg or "").split()
        try:
            from_position, to_position = int(parts[0]), int(parts[1])
        except (IndexError, ValueError):
            return t("gateway.music.error_invalid_position")
        if from_position < 1 or to_position < 1:
            return t("gateway.music.error_invalid_position")
        result = await self._music_call(adapter.music_move, guild_id, from_position, to_position)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        return t("gateway.music.moved", title=self._music_safe_title(result.get("title")),
                 from_position=result.get("from_position", from_position),
                 to_position=result.get("to_position", to_position))

    async def _music_skip(self, event, adapter, guild_id, arg) -> str:
        result = await self._music_call(adapter.music_skip, guild_id)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        return t("gateway.music.skipped", title=self._music_safe_title(result.get("title")))

    async def _music_pause_resume(self, event, adapter, guild_id, arg, *, pause: bool) -> str:
        if pause:
            result = await self._music_call(adapter.music_pause, guild_id)
        else:
            # Resuming a restored queue needs a real voice connection (and
            # its mixer): join the invoker's VC first on adapters with
            # panel-style resume, mirroring play.
            if callable(getattr(adapter, "resume_music_for_user", None)):
                if error := await self._ensure_music_voice_connected(event, adapter, guild_id):
                    return error
            result = await self._music_call(adapter.music_resume, guild_id)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        if result.get("already"):
            key = "gateway.music.already_paused" if pause else "gateway.music.already_playing"
        else:
            key = "gateway.music.paused" if pause else "gateway.music.resumed"
        return t(key, title=self._music_safe_title(result.get("title")))

    async def _music_stop(self, event, adapter, guild_id, arg) -> str:
        result = await self._music_call(adapter.music_stop, guild_id)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        return t("gateway.music.stopped", count=result.get("cleared", 0))

    async def _music_leave(self, event, adapter, guild_id, arg) -> str:
        await self._music_call(adapter.music_stop, guild_id)
        return await self._handle_voice_channel_leave(event)

    async def _music_status_action(self, event, adapter, guild_id, arg, *, queue_only: bool = False) -> str:
        snapshot = adapter.music_status(guild_id)
        return self._format_music_status(snapshot, queue_only=queue_only)

    async def _music_panel_action(self, event, adapter, guild_id, arg) -> str:
        token = (arg or "").strip().lower().split()[0] if (arg or "").strip() else ""
        if token in {"off", "delete", "remove", "close"}:
            delete = getattr(adapter, "delete_music_panel", None)
            if not callable(delete):
                return t("gateway.music.error_panel_failed")
            if await self._music_call(delete, guild_id):
                return t("gateway.music.panel_deleted")
            return t("gateway.music.error_no_panel")
        sent = await self._music_call(
            adapter.send_music_panel, guild_id, int(event.source.chat_id))
        if not sent:
            return t("gateway.music.error_panel_failed")
        return ""  # the panel post itself is the reply

    async def _music_volume_action(self, event, adapter, guild_id, arg) -> str:
        pct = self._parse_music_volume(arg)
        if pct is None:
            return t("gateway.music.usage")
        result = await self._music_call(adapter.music_set_volume, guild_id, pct / 100.0)
        return t("gateway.music.volume_set", percent=round(result.get("volume", pct / 100.0) * 100))

    async def _music_loop_action(self, event, adapter, guild_id, arg) -> str:
        mode = arg.strip().split()[0].lower() if (arg or "").strip() else None
        result = await self._music_call(adapter.music_loop, guild_id, mode)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        key = {"track": "gateway.music.loop_track", "queue": "gateway.music.loop_queue",
               "off": "gateway.music.loop_off"}.get(
                   result.get("loop_mode"), "gateway.music.loop_off")
        return t(key)

    async def _music_shuffle_action(self, event, adapter, guild_id, arg) -> str:
        result = await self._music_call(adapter.music_shuffle, guild_id)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        return t("gateway.music.shuffled", count=result.get("count", 0))

    async def _music_remove_action(self, event, adapter, guild_id, arg) -> str:
        position = self._parse_music_position(arg)
        if position is None:
            return t("gateway.music.error_invalid_position")
        result = await self._music_call(adapter.music_remove, guild_id, position)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        return t("gateway.music.removed", position=result.get("position", position),
                 title=self._music_safe_title(result.get("title")))

    async def _music_clear_action(self, event, adapter, guild_id, arg) -> str:
        result = await self._music_call(adapter.music_clear, guild_id)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        return t("gateway.music.cleared_queue", count=result.get("cleared", 0))

    async def _music_back_action(self, event, adapter, guild_id, arg) -> str:
        if not hasattr(adapter, "music_back"):
            return t("gateway.music.unsupported")
        result = await self._music_call(adapter.music_back, guild_id)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        key = "gateway.music.restarted" if result.get("restarted") else "gateway.music.back_playing"
        return t(key, title=self._music_safe_title(result.get("title")))

    async def _music_undo_action(self, event, adapter, guild_id, arg) -> str:
        if not hasattr(adapter, "music_undo"):
            return t("gateway.music.unsupported")
        result = await self._music_call(adapter.music_undo, guild_id)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        return t("gateway.music.undo_skip", title=self._music_safe_title(result.get("title")))

    async def _music_restart_action(self, event, adapter, guild_id, arg) -> str:
        if not hasattr(adapter, "music_restart"):
            return t("gateway.music.unsupported")
        result = await self._music_call(adapter.music_restart, guild_id)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        return t("gateway.music.restarted", title=self._music_safe_title(result.get("title")))

    def _music_seek_reply(self, result: dict) -> str:
        position = self._format_track_duration(result.get("position_seconds")) or "0:00"
        return t("gateway.music.seeked", title=self._music_safe_title(result.get("title")), position=position)

    async def _music_seek_action(self, event, adapter, guild_id, arg) -> str:
        if not hasattr(adapter, "music_seek"):
            return t("gateway.music.unsupported")
        parsed = self._parse_music_seek(arg)
        if parsed is None:
            return t("gateway.music.error_bad_seek")
        kind, value = parsed
        fn = adapter.music_seek if kind == "absolute" else adapter.music_seek_by
        result = await self._music_call(fn, guild_id, value)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        return self._music_seek_reply(result)

    async def _music_seek_by_action(self, event, adapter, guild_id, arg, *, direction: float) -> str:
        if not hasattr(adapter, "music_seek_by"):
            return t("gateway.music.unsupported")
        delta = self._parse_music_seek_delta(arg)
        if delta is None:
            return t("gateway.music.error_bad_seek")
        result = await self._music_call(adapter.music_seek_by, guild_id, direction * delta)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        return self._music_seek_reply(result)

    async def _music_sleep_action(self, event, adapter, guild_id, arg) -> str:
        token = (arg or "").strip().split()[0].lower() if (arg or "").strip() else ""
        if not token:
            snapshot = adapter.music_status(guild_id)
            return self._music_sleep_status_line(snapshot) or t("gateway.music.sleep_status_off")
        if token in {"off", "cancel", "none", "0"}:
            if not hasattr(adapter, "music_sleep_off"):
                return t("gateway.music.unsupported")
            result = await self._music_call(adapter.music_sleep_off, guild_id)
            if not result.get("ok"):
                return self._music_error_reply(result.get("error_code"))
            return t("gateway.music.sleep_off")
        if token in {"track", "end", "current", "after"}:
            if not hasattr(adapter, "music_sleep_after_track"):
                return t("gateway.music.unsupported")
            result = await self._music_call(adapter.music_sleep_after_track, guild_id)
            if not result.get("ok"):
                return self._music_error_reply(result.get("error_code"))
            return t("gateway.music.sleep_after_track_set")
        seconds = self._parse_music_duration_token(token)
        if seconds is None:
            return t("gateway.music.error_bad_sleep")
        # A bare number is minutes; a suffixed/colon token is a duration.
        minutes = seconds / 60.0 if (":" in token or token[-1].isalpha()) else seconds
        if not hasattr(adapter, "music_sleep_minutes"):
            return t("gateway.music.unsupported")
        result = await self._music_call(adapter.music_sleep_minutes, guild_id, minutes)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        duration = self._format_track_duration(
            result.get("sleep_remaining_seconds")) or "?"
        return t("gateway.music.sleep_set", duration=duration)

    async def _music_autoplay_action(self, event, adapter, guild_id, arg) -> str:
        if not hasattr(adapter, "music_autoplay"):
            return t("gateway.music.unsupported")
        token = (arg or "").strip().split()[0].lower() if (arg or "").strip() else ""
        snapshot = adapter.music_status(guild_id)
        if token == "status":
            key = ("gateway.music.autoplay_status_on" if snapshot.get("autoplay_enabled")
                   else "gateway.music.autoplay_status_off")
            return t(key)
        if token in {"on", "true", "yes", "1"}:
            enabled: Optional[bool] = True
        elif token in {"off", "false", "no", "0"}:
            enabled = False
        elif token:
            return t("gateway.music.error_bad_autoplay")
        else:
            enabled = None  # bare /music autoplay toggles
        result = await self._music_call(adapter.music_autoplay, guild_id, enabled)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        key = ("gateway.music.autoplay_on" if result.get("autoplay_enabled")
               else "gateway.music.autoplay_off")
        return t(key)

    async def _music_preset_action(self, event, adapter, guild_id, arg) -> str:
        if not hasattr(adapter, "music_preset"):
            return t("gateway.music.unsupported")
        token = (arg or "").strip().split()[0] if (arg or "").strip() else ""
        if not token:
            snapshot = adapter.music_status(guild_id)
            return t("gateway.music.preset_status_now",
                     preset=snapshot.get("audio_preset") or "off")
        result = await self._music_call(adapter.music_preset, guild_id, token)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        return t("gateway.music.preset_set", preset=result.get("audio_preset") or token)

    async def _music_lyrics_action(self, event, adapter, guild_id, arg) -> str:
        # Synced panel lyrics only: there is deliberately no plain-text
        # full-lyrics dump (short timed excerpt in the panel instead).
        if not hasattr(adapter, "music_timed_lyrics_available"):
            return t("gateway.music.unsupported")
        token = (arg or "").strip().split()[0].lower() if (arg or "").strip() else ""
        if token in {"off", "cancel", "none"} and hasattr(adapter, "music_set_lyrics_sync"):
            result = await self._music_call(adapter.music_set_lyrics_sync, guild_id, False)
            if not result.get("ok"):
                return self._music_error_reply(result.get("error_code"))
            return t("gateway.music.lyrics_sync_off")
        timed = await self._music_call(adapter.music_timed_lyrics_available, guild_id)
        if not timed.get("ok"):
            return self._music_error_reply(timed.get("error_code"))
        if not timed.get("available"):
            return t("gateway.music.error_no_timed_lyrics")
        if not hasattr(adapter, "music_set_lyrics_sync"):
            return t("gateway.music.unsupported")
        result = await self._music_call(adapter.music_set_lyrics_sync, guild_id, True)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        return t("gateway.music.lyrics_sync_on_panel")

    async def _music_duplicates_action(self, event, adapter, guild_id, arg) -> str:
        if not hasattr(adapter, "music_set_block_duplicates"):
            return t("gateway.music.unsupported")
        token = (arg or "").strip().split()[0].lower() if (arg or "").strip() else ""
        if token in {"on", "off"}:
            result = await self._music_call(
                adapter.music_set_block_duplicates, guild_id, token == "on")
            if not result.get("ok"):
                return self._music_error_reply(result.get("error_code"))
            return t("gateway.music.duplicates_on" if result.get("block_duplicates")
                     else "gateway.music.duplicates_off")
        snapshot = adapter.music_status(guild_id)
        state = "on" if snapshot.get("block_duplicates") else "off"
        return t("gateway.music.duplicates_status", state=state)

    async def _music_recommend_action(self, event, adapter, guild_id, arg) -> str:
        if not hasattr(adapter, "music_recommend"):
            return t("gateway.music.unsupported")
        token = (arg or "").strip().split()[0] if (arg or "").strip() else ""
        limit = min(10, max(1, int(token))) if token.isdigit() else 5
        result = await self._music_call(
            adapter.music_recommend, guild_id,
            requested_by=str(event.source.user_id), limit=limit)
        if not result.get("ok"):
            return self._music_error_reply(result.get("error_code"))
        return t("gateway.music.recommend_done", count=result.get("added") or 0)

    def _format_music_stats(self, stats: dict, *, recent_only: bool = False) -> str:
        recent = stats.get("recent") or []
        if recent_only:
            if not recent:
                return t("gateway.music.stats_no_recent")
            lines = [t("gateway.music.stats_recent_header")]
            for i, track in enumerate(recent[:10], 1):
                lines.append(t("gateway.music.queue_line", position=i,
                               title=self._music_safe_title(track.get("title")))
                             + self._music_requester_suffix(track))
            return "\n".join(lines)
        lines = [t("gateway.music.stats_total", count=stats.get("total_plays", 0))]
        for i, track in enumerate((stats.get("top_tracks") or [])[:5], 1):
            lines.append(t("gateway.music.queue_line", position=i,
                           title=self._music_safe_title(track.get("title")))
                         + t("gateway.music.stats_plays", count=track.get("count", 0)))
        for entry in (stats.get("by_requester") or [])[:5]:
            name = (entry.get("requested_by_name") or entry.get("requested_by") or "?")
            safe = str(name).replace("@everyone", "@\u200beveryone").replace("@here", "@\u200bhere")
            lines.append(t("gateway.music.stats_requester", name=safe,
                           count=entry.get("count", 0)))
        if recent:
            lines.append(t("gateway.music.stats_recent_header"))
            for i, track in enumerate(recent[:5], 1):
                lines.append(t("gateway.music.queue_line", position=i,
                               title=self._music_safe_title(track.get("title")))
                             + self._music_requester_suffix(track))
        return "\n".join(lines)

    async def _music_stats_action(self, event, adapter, guild_id, arg) -> str:
        snapshot = adapter.music_status(guild_id)
        return self._format_music_stats(snapshot.get("stats") or {})

    async def _music_recent_action(self, event, adapter, guild_id, arg) -> str:
        snapshot = adapter.music_status(guild_id)
        return self._format_music_stats(snapshot.get("stats") or {}, recent_only=True)

    @staticmethod
    def _parse_music_duration_token(token: str) -> Optional[float]:
        """Duration token to seconds: ``1:30``, ``90``, ``90s``, ``2m``, ``1h``."""
        text = (token or "").strip().lower()
        if not text:
            return None
        if ":" in text:
            parts = text.split(":")
            if len(parts) not in (2, 3):
                return None
            try:
                values = [float(part) for part in parts]
            except ValueError:
                return None
            if any(value < 0 for value in values):
                return None
            if len(values) == 2:
                minutes, secs = values
                if secs >= 60:
                    return None
                return minutes * 60 + secs
            hours, minutes, secs = values
            if minutes >= 60 or secs >= 60:
                return None
            return hours * 3600 + minutes * 60 + secs
        match = re.fullmatch(r"(\d+(?:\.\d+)?)([smh])?", text)
        if match is None:
            return None
        value = float(match.group(1))
        return value * {"s": 1.0, "m": 60.0, "h": 3600.0}.get(match.group(2) or "s", 1.0)

    @classmethod
    def _parse_music_seek(cls, arg: str):
        """``seek`` argument to ("absolute"|"relative", seconds), or None."""
        token = (arg or "").strip().split()[0] if (arg or "").strip() else ""
        if not token:
            return None
        if token[0] in "+-":
            value = cls._parse_music_duration_token(token[1:])
            if value is None:
                return None
            return "relative", -value if token[0] == "-" else value
        value = cls._parse_music_duration_token(token)
        return ("absolute", value) if value is not None else None

    @classmethod
    def _parse_music_seek_delta(cls, arg: str) -> Optional[float]:
        """Optional forward/rewind amount in seconds (default 30)."""
        token = (arg or "").strip().split()[0] if (arg or "").strip() else ""
        if not token:
            return 30.0
        return cls._parse_music_duration_token(token.lstrip("+-"))

    @staticmethod
    def _parse_music_position(arg: str) -> Optional[int]:
        token = (arg or "").strip().split()[0] if (arg or "").strip() else ""
        try:
            value = int(token)
        except ValueError:
            return None
        return value if value >= 1 else None

    @staticmethod
    def _parse_music_volume(arg: str) -> Optional[int]:
        token = (arg or "").strip().split()[0].rstrip("%") if (arg or "").strip() else ""
        try:
            value = int(float(token))
        except (ValueError, OverflowError):  # float("inf") overflows int()
            return None
        return value if 0 <= value <= 100 else None

    def _voice_ack_guild_for(self, source: SessionSource) -> Optional[int]:
        """Guild whose voice call is bound to *source*'s text channel on the bot that ANSWERS it.
        Under multiplexing a secondary profile's call lives on its own adapter, never the default's
        (#139345): reading ``self.adapters`` would miss its call or borrow the primary bot's."""
        if source.platform != Platform.DISCORD:
            return None
        adapter = self._delivery_adapter_for(source)
        bound = getattr(adapter, "_voice_text_channels", None)
        if not (isinstance(bound, dict) and hasattr(adapter, "voice_mixer_active")):
            return None
        return next((gid for gid, channel in bound.items()
                     if str(channel) == str(source.chat_id) and adapter.voice_mixer_active(gid)), None)

    def _handle_voice_timeout_cleanup(self, chat_id: str, *, adapter=None) -> None:
        """Adapter callback on voice-channel timeout: clear runner-side voice_mode state.
        ``adapter`` (bound at join) is that profile's bot, not always ``self.adapters[DISCORD]``."""
        if adapter is None:
            adapter = self.adapters.get(Platform.DISCORD)
        key = self._voice_key(Platform.DISCORD, chat_id,
                              profile=getattr(adapter, "_owner_profile", None))
        self._apply_voice_mode(adapter, key, chat_id, "off")

    def _is_duplicate_voice_transcript(self, binding: tuple, user_id: int, transcript: str) -> bool:
        """Suppress repeated STT outputs for one recent utterance (voice capture can emit it twice a
        few seconds apart -> a second queued run and overlapping spoken replies). ``binding`` is
        (receiving bot's profile, guild, bound text channel): the store is runner-wide, and another
        bot's copy of the utterance, or a new binding, is a separate turn."""
        normalized = re.sub(r"[^\w\s]", "", re.sub(r"\s+", " ", transcript).strip().lower())
        if not normalized:
            return False
        now, key = time.monotonic(), (*binding, user_id)
        if not isinstance(recent_store := getattr(self, "_recent_voice_transcripts", None), dict):
            recent_store = self._recent_voice_transcripts = {}
        recent = [(ts, txt) for ts, txt in recent_store.get(key, []) if now - ts <= 12.0]
        if any(prior == normalized or (min(len(prior), len(normalized)) >= 16
                                       and SequenceMatcher(None, prior, normalized).ratio() >= 0.95)
               for _, prior in recent):
            recent_store[key] = recent
            return True
        recent_store[key] = (recent + [(now, normalized)])[-5:]
        return False

    @staticmethod
    def _cached_user_display_name(client, user_id: int) -> Optional[str]:
        """``get_member`` is cache-only; a speaker it misses may still be a cached user, whose display
        name (global name or username, no server nickname) beats a bare id."""
        get_user = getattr(client, "get_user", None)
        name = getattr(get_user(int(user_id)) if callable(get_user) else None, "display_name", None)
        return name if isinstance(name, str) and name else None

    @staticmethod
    def _voice_input_source(adapter, guild_id: int, user_id: int, text_ch_id) -> SessionSource:
        """Bound text channel's own source when available (voice shares the text conversation's
        session), else a synthetic one."""
        # The speaker's display name, as their typed messages carry it: the pinned session-context
        # prompt renders it, so a bare id here re-rendered it on every spoken/typed switch.
        client = getattr(adapter, "_client", None)
        guild = client.get_guild(guild_id) if client else None
        member = guild.get_member(int(user_id)) if guild else None
        display_name = getattr(member, "display_name", None)
        user_name = display_name if isinstance(display_name, str) and display_name else None
        channel = client.get_channel(int(text_ch_id)) if client else None
        if source_data := getattr(adapter, "_voice_sources", {}).get(guild_id):
            source = SessionSource.from_dict(source_data)
            # get_member() is cache-only: on a miss the /voice join invoker keeps the name bound at
            # join, never another participant's.
            if user_name is None and source.user_id == str(user_id):
                user_name = source.user_name
            user_name = user_name or GatewayVoiceMixin._cached_user_display_name(client, user_id)
            source.user_id, source.user_name = str(user_id), user_name or str(user_id)
            # The bound source is the `/voice join` message's; its id is not this turn's trigger
            # (run.py exports it as HERMES_SESSION_MESSAGE_ID for reply anchoring).
            source.message_id = None
        else:
            # A programmatic join binds no source: build the one a typed message in that channel carries
            # (group, or thread under its parent, with the guild), else the turn keys another session.
            user_name = user_name or GatewayVoiceMixin._cached_user_display_name(client, user_id)
            thread_id = None
            if channel is not None and callable(split := getattr(adapter, "_thread_id_and_chat_for_channel", None)):
                thread_id, _ = split(channel)
            parent_id = adapter._get_parent_channel_id(channel) if thread_id else None
            source = adapter.build_source(
                chat_id=str(text_ch_id), chat_type="thread" if thread_id else "group", user_id=str(user_id),
                user_name=user_name or str(user_id), thread_id=thread_id, guild_id=str(guild_id),
                parent_chat_id=parent_id)
        # The stored source is a join-time copy; a typed message reads the channel's current name and
        # topic, so a rename or topic edit would otherwise flip the pinned prompt on every switch.
        if channel is not None and callable(labels := getattr(adapter, "_guild_channel_labels", None)):
            if isinstance(current := labels(channel), tuple):
                source.chat_name, source.chat_topic = current
        # Serialization drops transport provenance; auth must still follow the receiving bot.
        source._transport_adapter_ref = weakref.ref(adapter)
        return source

    async def _handle_voice_channel_input(
        self, guild_id: int, user_id: int, transcript: str, *, adapter=None
    ):
        """Handle transcribed voice from a voice channel. ``adapter`` captured the audio; under
        multiplexing each profile's bot dispatches through its own adapter, never the default's."""
        if adapter is None:
            adapter = self.adapters.get(Platform.DISCORD)
        text_ch_id = adapter._voice_text_channels.get(guild_id) if adapter else None
        if not text_ch_id:
            return
        source = self._voice_input_source(adapter, guild_id, user_id, text_ch_id)
        # The cached source still carries the previous speaker's identity (per-sender routes,
        # #106019): drop the pin so the seam re-resolves for THIS speaker.
        from gateway.session_identity import clear_identity
        clear_identity(source)
        if self._canonicalize(source, transport_profile=getattr(adapter, "_owner_profile", None)) is None:
            from gateway.parked_route_refusal import drop_rejected_route
            drop_rejected_route(adapter, source)  # a parked target is refused in the voice text channel
            return
        # Validate the session owner against the current allowlist before auto-resuming. A session created
        # before TELEGRAM_ALLOWED_USERS (or equivalent) was configured, or before the owner was removed from
        # it, must not silently receive a full agent response on gateway restart just because it has a
        # resume-pending marker (issue #23778).
        # The /voice join copy never carries the per-event role grant (to_dict drops it), so a
        # role-only speaker was always refused here. Recompute it for THIS speaker against the
        # guild's current member, with the flag's message-path meaning, never the joiner's.
        if isinstance(roles := getattr(adapter, "_allowed_role_ids", None), (set, frozenset)) and roles:
            client = getattr(adapter, "_client", None)
            guild = client.get_guild(guild_id) if client else None
            source.role_authorized = guild is not None and adapter._is_allowed_user(
                str(user_id), guild=guild, is_dm=False) is True
        if not self._is_user_authorized_for_source(source):
            logger.debug("Unauthorized voice input from user %d, ignoring", user_id)
            return
        binding = (getattr(adapter, "_owner_profile", None), guild_id, text_ch_id)
        if self._is_duplicate_voice_transcript(binding, user_id, transcript):
            logger.info("Suppressing duplicate voice transcript for guild=%s user=%s (%d chars)",
                        guild_id, user_id, len(transcript))
            return
        # Echo the transcript into the text channel (after auth, with mention sanitization).
        with suppress(Exception):
            channel = adapter._client.get_channel(text_ch_id)
            if channel:
                safe_text = transcript[:2000].replace("@everyone", "@\u200beveryone")
                safe_text = safe_text.replace("@here", "@\u200bhere")
                await channel.send(t("gateway.voice.transcript_echo", user=user_id, text=safe_text))
        # Bound text channel's channel_prompt and skills: voice input gets the same per-channel
        # context, and a first spoken turn opens the session, the only point skills load.
        # A thread inherits its parent's bindings, as its typed messages do.
        channel_prompt = auto_skill = None
        parent_id = source.parent_chat_id or None
        if callable(resolver := getattr(adapter, "_resolve_channel_prompt", None)):
            with suppress(Exception):
                resolved = resolver(str(text_ch_id), parent_id)
                channel_prompt = resolved if isinstance(resolved, str) else None
        if callable(skills := getattr(adapter, "_resolve_channel_skills", None)):
            bound = skills(str(text_ch_id), parent_id)
            auto_skill = bound if isinstance(bound, list) else None
        # Synthetic MessageEvent for the normal pipeline; the SimpleNamespace raw_message lets
        # _get_guild_id() extract guild_id so _send_voice_reply() plays audio in the voice channel.
        event = MessageEvent(
            source=source, text=transcript, message_type=MessageType.VOICE,
            raw_message=SimpleNamespace(guild_id=guild_id, guild=None),
            channel_prompt=channel_prompt, auto_skill=auto_skill)
        await adapter.handle_message(event)

    def _should_send_voice_reply(
        self, event: MessageEvent, response: str, agent_messages: list, already_sent: bool = False
    ) -> bool:
        """False when voice_mode is off for this chat, the response is empty/an error, the agent
        already called text_to_speech this turn, or voice input + base adapter auto-TTS handled it
        — UNLESS streaming consumed the response (already_sent): then the runner must do it."""
        if not response or response.startswith("Error:"):
            return False
        # A2A is agent-to-agent text. The adapter has no native send_voice, so
        # global voice.auto_tts (Desktop "Read replies aloud") would synthesize
        # an MP3 and then fail delivery with "Couldn't deliver the audio
        # attachment." — the peer sees the failure instead of the text reply the
        # agent already produced (#90103). Keep /voice scoped to human platforms.
        if getattr(event.source.platform, "value", None) == "a2a":
            return False
        # A local session's speech plays in its own client: LocalSessionAdapter has no audio delivery,
        # so an owner-side synthesis would be a paid provider call nobody hears.
        if event.source.platform == Platform.LOCAL:
            return False
        chat_id = event.source.chat_id
        voice_mode = self._voice_mode.get(self._voice_key_for_source(event.source))
        is_voice_input = event.message_type == MessageType.VOICE
        adapter = self._delivery_adapter_for(event.source)
        adapter_auto_tts = False
        adapter_auto_tts_mode = "all"
        with suppress(Exception):  # adapters without the probe read as False
            adapter_auto_tts = bool(adapter._should_auto_tts_for_chat(chat_id))
            adapter_auto_tts_mode = getattr(adapter, "_auto_tts_mode", "all")
        # ``voice.auto_tts`` (synced into the adapter at startup) is the fallback only when the
        # chat has no explicit mode; the chat-level all/voice_only/off choice takes precedence.
        if not (voice_mode == "all" or (voice_mode == "voice_only" and is_voice_input)
                or (voice_mode is None and adapter_auto_tts
                    and (adapter_auto_tts_mode == "all" or is_voice_input))):
            logger.debug(
                "Auto voice reply skipped: mode=%s adapter_auto_tts=%s chat=%s platform=%s",
                voice_mode, adapter_auto_tts, chat_id, event.source.platform.value)
            return False
        # Dedup: agent already called the TTS tool in THIS turn (from the last user message on).
        start = next((i for i, m in reversed(list(enumerate(agent_messages)))
                      if m.get("role") == "user"), 0)
        # Resolved through the tool_call bridge: a deferred text_to_speech is recorded under it.
        from gateway.media_repair import tool_name_by_call_id
        if "text_to_speech" in tool_name_by_call_id(agent_messages[start:]).values():
            return False
        # Dedup: base adapter auto-TTS already handles voice input (play_tts plays in VC when
        # connected) — unless streaming consumed the text (already_sent): then the runner must.
        return not (is_voice_input and not already_sent)

    def _should_echo_stt_transcripts(self) -> bool:
        return bool(getattr(self.config, "stt_echo_transcripts", True))

    async def _send_voice_reply(self, event: MessageEvent, text: str) -> None:
        """Generate TTS audio and send as a voice message before the text reply. The TTS tool
        may return one combined file or several separately valid ones (combination unavailable /
        over a platform limit); legacy single-file results keep working."""
        audio_path, actual_paths = None, []
        try:
            from speech.synthesis.text_normalize import _strip_markdown_for_tts
            from tools.tts_tool import text_to_speech_tool
            tts_text = _strip_markdown_for_tts(text)
            if not tts_text:
                return
            # Platforms whose native voice bubbles require Ogg/Opus (OPUS_VOICE_PLATFORMS) get an
            # explicit .ogg path; the TTS tool's container repair guarantees real Ogg/Opus bytes.
            audio_path = build_auto_tts_output_path(event.source.platform)
            raw = await asyncio.to_thread(text_to_speech_tool, text=tts_text,
                                          output_path=audio_path)
            try:
                result = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                logger.warning("Auto voice reply TTS returned invalid JSON: %s",
                               raw[:200] if raw else raw)
                return
            candidates = result.get("file_paths") or [result.get("file_path", audio_path)]
            paths = [str(p) for p in candidates if p and os.path.isfile(p)]
            if not result.get("success") or not paths:
                logger.warning("Auto voice reply TTS failed: %s", result.get("error"))
                return
            actual_paths = paths
            await self._deliver_voice_reply(event, actual_paths)
        except Exception as e:
            logger.warning("Auto voice reply failed: %s", e, exc_info=True)
        finally:
            for p in ({audio_path, *actual_paths} - {None}):
                with suppress(OSError):
                    os.unlink(p)

    async def _deliver_voice_reply(self, event: MessageEvent, audio_paths: list[str]) -> None:
        """Play the files in the connected voice channel, else send them as voice messages."""
        adapter = self._delivery_adapter_for(event.source)
        guild_id = self._voice_call_guild_for(event, event.source, adapter)
        play = getattr(adapter, "play_in_voice_channel", None)
        is_in_vc = getattr(adapter, "is_in_voice_channel", None)
        if guild_id and callable(play) and callable(is_in_vc) and is_in_vc(guild_id):
            for path in audio_paths:
                await play(guild_id, path)
            return
        if not callable(send_voice := getattr(adapter, "send_voice", None)):
            return
        reply_anchor = self._reply_anchor_for_event(event)
        # notify=True mirrors the final-text path in platforms/base.py so notification-gating
        # adapters (Telegram "important" mode) deliver it. Clone: shared w/ typing-indicator state.
        thread_meta = dict(self._thread_metadata_for_source(event.source, reply_anchor) or {})
        thread_meta["notify"] = True
        for path in audio_paths:
            await send_voice(chat_id=event.source.chat_id, audio_path=path, reply_to=reply_anchor,
                             metadata=thread_meta)
