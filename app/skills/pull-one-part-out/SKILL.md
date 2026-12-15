---
name: pull-one-part-out
description: Pull one part out of a song the person already has and give them only that part (only the singer's voice without the music, called a cappella, or only the drums, the guitar or the bass). Use when they ask to keep just the voice or just one instrument from their song.
metadata:
  batiyao-asks: Give me only the drums from this song; just the singer's voice, without the music; pull out the guitar
  batiyao-presets: generate_music.task=extract
  batiyao-takes: one to two minutes
---
1. If they mean a song they made in Story Studio, call list_music and take its music_id; put it in `source_music_id`. If they sent the song, put it in `source_base64`.
2. Call generate_music with that source, `task` "extract" and a `track`: the one part they want to keep. That is vocals (only the voices), drums, bass, guitar, keyboard, strings, synth or percussion.
3. It returns a music_id. If status is not succeeded, call get_music with that music_id until it is. The new track is audio_url in the result.

If it fails, tell the person why in one sentence (the `error` field). Don't try again unless they ask.
