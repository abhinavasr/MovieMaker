---
name: take-the-singer-out
description: Take the singer's voice out of a song the person already has, so only the music is left to sing over (karaoke, instrumental, backing track). Use when they ask for the song without the singer, to remove the singer's voice, or for only the music.
metadata:
  batiyao-asks: Remove the singer's voice from this song; make a karaoke version of this; I want only the music, no singing
  batiyao-presets: generate_music.task=extract; generate_music.track=instrumental
  batiyao-takes: under a minute
---
1. If they mean a song they made in Story Studio, call list_music and take its music_id; put it in `source_music_id`. If they sent the song, put it in `source_base64`.
2. Call generate_music with that source, `task` "extract" and `track` "instrumental". The result is the song without any voice.
3. It returns a music_id. If status is not succeeded, call get_music with that music_id until it is. The new track is audio_url in the result.

If it fails, tell the person why in one sentence (the `error` field). Don't try again unless they ask.
