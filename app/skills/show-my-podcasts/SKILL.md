---
name: show-my-podcasts
description: List the debate podcasts the person has made or started, newest first, each with its title, status and link. Use when they ask to see their podcasts, what podcasts they have made, or how their podcast is going.
metadata:
  batiyao-asks: Show my podcasts; what podcasts have I made; list my podcasts
  batiyao-takes: a few seconds
---
1. Call list_podcasts. It changes nothing and makes no podcast. Each podcast has a podcast_id, a title, its status and message, and a url: the podcast's page. A finished one also has editor_url, the production itself.

Tell the person the titles and statuses of the newest few. If they ask about one, its podcast_id is in this list.
