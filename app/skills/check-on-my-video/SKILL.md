---
name: check-on-my-video
description: Say how one of the person's existing videos is going, and give its link once it is finished. Use when they ask whether their video is ready, how their video is going, or where their animation is.
metadata:
  batiyao-asks: Is my video ready?; how is my video going; is my animation finished yet
  batiyao-takes: a few seconds
---
1. Call list_projects. Take the newest project, or the one whose title matches what the person named. Its project_id is the one to check.
2. Call get_status with that project_id. Tell the person its status and message in one sentence. When status is succeeded, give them video_url: that is the finished video.

If status is failed, say why in one sentence (the `error` field). Don't start it again unless they ask.
