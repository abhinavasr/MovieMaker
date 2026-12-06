"""How to write lines, beats, directions and voice samples so synthesized speech is expressive.

2026-11-30, the person: "the audio outputs of all our generation are emotionless ... so robotic!",
then "do a proper analysis and research of how best to prompt or write sentences for expressive
behaviour and make sure that our local llm knows how to generate sentences and those additional
contexts". Measured on the roast's jokes (pitch movement, semitones sd): the old flat sample 3.1,
the lines cloned from it 3.3-4.2; an expressive sample + the line split into beats + short voice
directions + a pause before the punchline on VoxCPM2: 5.4 (range 22.6 st vs 10.9).

Sources behind the rules: Qwen3-TTS model card ("tone, speaking rate and emotional expression
based on instructions and text semantics"; its own expressive sample lines), VoxCPM2 README (a
parenthesised direction before the text; 1-3 takes), ElevenLabs / Gemini TTS / Hume Octave / Fish
Audio prompting guides (punctuation, one emotion per sentence, short directions, no stage
directions in the text), "Taming long-form TTS" (long inputs go flat).

One text, used everywhere the planner writes speech: PRODUCTION_RULES (agent.py), the
build_storyboard / add_lines tool descriptions, the podcast script writer, and the voice-brief
writer (VOICE_SAMPLE_RULES)."""

LINE_RULES = """\
WRITING LINES THAT ARE SPOKEN ALOUD (a voice model performs them; flat writing = robotic voice):
- The emotion must be IN THE WORDS: the voice model reads it from the text. Write for the ear:
  short sentences, a question where they would ask, "!" where they would exclaim, ellipses (...)
  for hesitation or a beat, a dash for a quick break. A spoken laugh or sound is written as a word
  ("Ha!", "Heh.", "Ugh.", "Pfft.", "Hmm..."), NEVER as a tag like [laughs] or (sarcastic) -- tags
  are read aloud. No stage directions, emoji, markdown, # or % in the text.
- At most ONE word per beat in CAPITALS, only for real stress ("That is NOT okay.").
- When the lines come from the person's story or script, keep their WORDS exactly; you may only
  split them into beats and adjust punctuation for performance. When you write the lines
  yourself (a podcast, a roast, a line the person asked for), write them this way from the start.
- BEATS: a line whose feeling changes (a setup and a punchline, calm then outraged, a list that
  builds) is given as `beats`: [{text, delivery, pause}] -- one emotion per beat, each 1-2
  sentences. `pause` is the silence in seconds BEFORE that beat: 0.5-0.8 before a punchline or a
  reveal, 0.2-0.4 between ordinary beats, 0 to run on. Never chop into 2-word fragments, except
  a short punchline that is its own beat ("Not Abhi.").
- LONG TURNS: a turn of more than 3 sentences (a podcast host's argument) is given as beats of
  1-2 sentences each, even when the feeling stays the same (reuse the same delivery, pause 0.2):
  each beat is voiced from the character's sample, so the voice cannot wander over 25 seconds.
- DELIVERY (the direction for a line or beat): 4-12 plain words a voice director would say,
  describing the VOICE: emotion + intensity + pace + loudness + emphasis.
  NEVER pitch words ("rising", "high pitch", "higher", "squeaky", "shrill", "bright"): a cloned
  voice must stay in its own range, and those words pushed a man's voice up 9-18 semitones, into
  a woman's range, on whole turns (2026-12-05, "Should Billionaires Exist?"). Excitement and fun
  are pace, emphasis, a laugh and pauses -- never a higher voice.
  Good: "Mock outrage, loud and fast." "Dry and flat, quiet, slow." "Gleeful, quick, laughing a
  little." "Incredulous, slower, stressing each word." "Whispered, tense." "Amused, brisk,
  leaning on the last word."
  Bad: comedy-craft or story words the voice cannot act ("punch on X", "callback", "building to
  the bit", "back to normal voice", "setting up the joke"), names, age, gender, accent (those
  belong to the character's voice, not the line). Leave it empty for a neutral line; reuse the
  same wording when the same delivery repeats."""

VOICE_SAMPLE_RULES = """\
THE VOICE SAMPLE: every line of this character is cloned from ONE short sample, and the sample's
delivery carries into every line -- a flat sample makes every line flat. So the description must
give their usual ATTITUDE and how lively they are (e.g. "smug and playful, animated delivery",
"gentle but animated", "gruff, clipped, impatient"), not just "calm and clear", unless the
character really is flat. Liveliness is attitude and delivery, never a higher pitch: a man's
voice stays low or medium. The sample text (8-15 seconds, 2-4 sentences) is said IN
CHARACTER, in their own attitude: one sentence at their usual energy, one question, and one
exclamation or a spoken laugh ("Ha!"). Plain words only, no stage directions."""
