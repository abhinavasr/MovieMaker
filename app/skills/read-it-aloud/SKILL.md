---
name: read-it-aloud
description: Turn text into natural speech in a preset voice, in English, Hindi, Burmese, Chinese, Japanese and other languages. Use when they ask to read something aloud, make a voice-over, or say something in a voice.
metadata:
  batiyao-asks: Read this aloud; make a voice-over for this text; say good morning in a warm voice
  batiyao-takes: a few seconds to a minute
---
1. Call generate_speech with the `text`: the exact words to speak, nothing added. Set `speaker` only if the person described a voice (Ryan is a man, Serena a warm woman, Meera speaks Hindi, Thiri Burmese). Set `instruct` only if they said how to say it ("slow and calm"). Set `language` only if the text could be read as another language.
2. It usually returns the finished speech: audio_url in the result. If status is not succeeded, call get_speech with its speech_id until it is.

If it fails, tell the person why in one sentence (the `error` field). Don't try again unless they ask.
