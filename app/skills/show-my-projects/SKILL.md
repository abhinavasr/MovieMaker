---
name: show-my-projects
description: List the person's video projects, newest first, each with its title, status and link. Use when they ask to see their projects, what videos they have made, or what they have in Story Studio.
metadata:
  batiyao-asks: Show me my projects; what videos have I made; list my projects
  batiyao-takes: a few seconds
---
1. Call list_projects. It changes nothing. Each project has a project_id, a title, its status and a url: the finished video when there is one, otherwise the project's page.

Tell the person the titles and statuses of the newest few. If they then ask about one, that project's project_id is in this list.
