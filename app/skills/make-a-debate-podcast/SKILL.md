---
name: make-a-debate-podcast
description: Make a two-host debate podcast video about a topic, researched on the web and fact-checked. Use when they ask for a podcast, a debate, or two sides of a question argued out.
metadata:
  batiyao-asks: Make a podcast debating remote work; a debate on whether billionaires should exist; two hosts arguing about electric cars
  batiyao-takes: 10 to 25 minutes to research and write; the video is made after that
---
1. Call make_podcast with the `topic`: the question the two hosts debate, in one sentence. Set `minutes` (3-30) only if they gave a length, and `language` only if they asked for one. It returns a podcast_id at once and keeps the studio busy for a long time.
2. Call get_podcast with that podcast_id until status is succeeded, telling the person what `message` says. Then editor_url in the result is the finished production: the person opens it to see the hosts and the video.

If status is failed, tell the person why in one sentence (the `error` field). Don't start again unless they ask.
