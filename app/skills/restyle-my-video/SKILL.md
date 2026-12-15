---
name: restyle-my-video
description: Change the look of the person's own video (a cartoon, a watercolour, snow, night) while keeping its action and sound. Use when they ask, with a video, to turn it into a cartoon, make it look like a painting, or change how it looks.
metadata:
  batiyao-asks: Make this video look like a cartoon; turn my video into a watercolour painting; make it snow in this video
  batiyao-takes: about five to ten minutes
---
1. Call make_video with the person's video and a `prompt`: the new look (a style, the weather, a time of day), in their words. Set `filename` to the video's file name so it is read as a video. If they asked for a shape, set `orientation`: portrait for tall, landscape for wide, square for square. Only the first 14 seconds are restyled; its action and sound are kept.
2. It returns at once with a project_id. Call get_status with that project_id until status is succeeded. Near the end it says "mixing the sound into the film". The restyled video is video_url in the result.

If it fails, tell the person why in one sentence (the `error` field). Don't start again unless they ask.
