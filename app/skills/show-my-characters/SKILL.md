---
name: show-my-characters
description: Show the characters, places and props in one of the person's existing projects, with each one's picture. Use when they ask who is in their project, to see their characters, or what their characters look like.
metadata:
  batiyao-asks: Show me the characters in my project; who is in my story; what do my characters look like
  batiyao-takes: a few seconds
---
1. Call list_projects. Take the project whose title matches what the person named, or the newest one with characters. Its project_id is the one to use.
2. Call list_characters with that project_id. It changes nothing. Each one has a name, a kind (character, location or prop), a description and a picture_url.

Tell the person the names, with each picture. If the project has none, say so and that they can add characters in the editor.
