---
name: make-a-song
description: Write and sing a new song, or make instrumental music, from a one-line description. Use when they ask for a song, a jingle, a tune, a lullaby or background music.
metadata:
  batiyao-asks: Make a song about my dog; write an upbeat Hindi wedding song; make calm background music for a video
  batiyao-presets: generate_music.task=describe
  batiyao-takes: a minute or two
---
1. Call generate_music with `task` "describe" and a `description`: what the song is about, its mood, genre and language, in one sentence from the person's words. Set `instrumental` to true only if they asked for no singing. Set `duration` (seconds) only if they gave a length.
2. It returns a music_id, and the song if it was quick. If status is not succeeded, call get_music with that music_id until it is. The song is audio_url in the result, with its lyrics.

If it fails, tell the person why in one sentence (the `error` field). Don't try again unless they ask.
