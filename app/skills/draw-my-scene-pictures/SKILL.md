---
name: draw-my-scene-pictures
description: Draw the scene pictures for one of the person's existing projects from its characters and places; no video is made. Use when they ask to draw the scenes, make the pictures for their story, or redraw their scene pictures.
metadata:
  batiyao-asks: Draw the scene pictures for my project; make the pictures for my story; redraw my scenes
  batiyao-takes: about a minute per scene
---
1. Call list_projects. Take the project whose title matches what the person named. Its project_id is the one to use.
2. Call draw_scene_pictures with that project_id. Set `redraw` to true only if they asked to draw pictures again that already exist. It starts at once and runs in the background.
3. Call get_status with that project_id until status is no longer running; while it draws, the message says how many scenes are done. Then call review_scenes with that project_id: it gives one contact sheet of every scene picture to show the person.

If a call fails, tell the person why in one sentence (the `error` field or the refusal). If it says the characters' looks are not chosen yet, tell them to choose them in the editor first.
