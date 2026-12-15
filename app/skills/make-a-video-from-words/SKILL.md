---
name: make-a-video-from-words
description: Make a short video with sound from the person's words alone; no picture is needed. Use when they ask for a video of something, a clip of a scene, or an animation of something they describe.
metadata:
  batiyao-asks: Make a 10 second video of a boat at sunset; a video of a cat chasing butterflies; animate a dragon flying over mountains
  batiyao-takes: about three to five minutes
---
1. Call make_video with a `prompt`: what is seen, what moves, how the camera moves and what is heard, in one paragraph, from the person's words. Set `seconds` (3-15) only if they gave a length. If they asked for a shape, set `orientation`: portrait for tall, landscape for wide, square for square. The studio draws the starting picture itself first.
2. It returns at once with a project_id. Call get_status with that project_id until status is succeeded. The video is video_url in the result.

If it fails, tell the person why in one sentence (the `error` field). Don't start again unless they ask.
