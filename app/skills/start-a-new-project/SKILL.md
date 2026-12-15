---
name: start-a-new-project
description: Start a new, empty video project with a name, to fill in later in the studio's editor; no video is made. Use when they ask to start, create or open a new project, often with a name for it.
metadata:
  batiyao-asks: Start a new project called Holi; create a project named Bruno's birthday; make a new empty project
  batiyao-takes: a few seconds
---
1. Call create_project with `title`: the name they gave (or a short one from their words), `mode` "storyboard" and `format` "free". If they asked for a shape, set `orientation`: portrait for tall, landscape for wide, square for square. It makes nothing yet and returns a project_id.
2. Tell the person the project is ready and give them editor_url from the result, where they add pictures, scenes and characters.

If create_project says the person already has this production, give them the editor_url it names instead of making another.
