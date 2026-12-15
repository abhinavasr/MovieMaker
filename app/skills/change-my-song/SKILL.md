---
name: change-my-song
description: Make a new version of a song the person already has, in another style (jazz, rock, lo-fi, slower, a dance remix). Use when they ask for a cover, a remix or a version of their song in another style.
metadata:
  batiyao-asks: Make this song a jazz version; turn my song into rock; a lo-fi cover of this
  batiyao-presets: generate_music.task=cover
  batiyao-takes: one to three minutes
---
1. If they mean a song they made in Story Studio, call list_music and take its music_id; put it in `source_music_id`. If they sent the song, put it in `source_base64`.
2. Call generate_music with that source, `task` "cover" and a `style`: the new genre, instruments and mood, in their words. Set `strength` only if they asked for a small change (0.8) or a big one (0.3).
3. It returns a music_id. If status is not succeeded, call get_music with that music_id until it is. The new track is audio_url in the result.

If it fails, tell the person why in one sentence (the `error` field). Don't try again unless they ask.
