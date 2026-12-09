# Discord Music (fork branch `music-youtube`)

> **Fork-only pointer.** This branch adds a private Discord music feature to
> Hermes. Upstream `main` does not have it — this file exists only so branch
> visitors can find the docs. The upstream seam discussion is tracked in
> [NousResearch/hermes-agent#166792](https://github.com/NousResearch/hermes-agent/issues/166792).

Play music in Discord voice channels through the Hermes bot with one avatar:
per-server queue, interactive panel, search, loop/shuffle, seek/back/undo,
sleep timer, radio autoplay, audio presets, synced lyrics, duplicate guard,
recommendations, and listening stats. Playback is **stream-only** (no audio
is downloaded to disk). Sources: YouTube, SoundCloud, Bandcamp, Spotify
track/episode links (mapped to YouTube matches; albums/playlists
unsupported), direct media files, and free-text search.

## Docs

- User guide: [`website/docs/user-guide/messaging/discord.md`](website/docs/user-guide/messaging/discord.md)
  — see **Music Playback** for commands, the panel layout, and configuration.
- Voice overview: [`website/docs/user-guide/features/voice-mode.md`](website/docs/user-guide/features/voice-mode.md)

Quick start: join a voice channel, then run `/music panel` (or `/music <link
or search terms>`).

## Shareable plugin extraction

The same implementation is extracted as a standalone Hermes plugin scaffold
(inert until the upstream platform voice-extension seam exists):
[redivonaut/hermes-discord-music](https://github.com/redivonaut/hermes-discord-music).
Its `DESIGN.md` maps every current core touchpoint to the public surface a
catalog plugin would need.

## Code map (this branch)

- `plugins/platforms/discord/music_player.py` — queue/supervisor, providers,
  radio autoplay, presets, stats, recommendations, synced-lyrics fetching
- `plugins/platforms/discord/music_sources.py` — source URL validation
  (incl. loopback/link-local SSRF guard) and the playback error type
- `plugins/platforms/discord/music_lyrics.py` — pure LRC/VTT synced-lyrics parsers
- `plugins/platforms/discord/music_panel.py` — persistent panel, ephemeral
  More view, modals, radio-tuner embed
- `plugins/platforms/discord/adapter.py` — `music_*` facade, panel
  persistence (`panels.json`), voice-session records
  (`voice-sessions.json`) with restart restore/rejoin, now-playing
  display/announcements
- `gateway/run_voice.py` — `/music` command handler
- Tests: `tests/gateway/test_discord_music.py`,
  `tests/gateway/test_discord_music_panel.py`
