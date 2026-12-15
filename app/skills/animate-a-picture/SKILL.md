---
name: animate-a-picture
description: Turn the person's picture into a short video with sound. Use when they ask to animate a photo, bring a picture to life, or make someone in it move, wave or smile.
metadata:
  batiyao-asks: Animate this photo; bring this picture to life; make her wave
  batiyao-takes: about three to five minutes
---
1. Call make_video with the person's picture and a `prompt`: what should move, in their words; a few words are enough, and the studio adds gentle, natural movement. Set `seconds` (3-15) only if they gave a length. If they asked for a shape, set `orientation`: portrait for tall, landscape for wide, square for square.
2. It returns at once with a project_id. Call get_status with that project_id until status is succeeded. The video is video_url in the result.

If it fails, tell the person why in one sentence (the `error` field). Don't start again unless they ask.
