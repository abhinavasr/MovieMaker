---
name: show-my-songs
description: List the songs and music the person has made in Story Studio, newest first, each with its link and lyrics. Use when they ask to see their songs, what music they have made, for a song they made earlier, or what the words of their song are.
metadata:
  batiyao-asks: Show me my songs; what music have I made; what are the words of my song
  batiyao-takes: a few seconds
---
1. Call list_music. It changes nothing. Each song has a music_id, a title, its status, a url (the song itself) and its lyrics once it is finished.

Tell the person the titles of the newest few. For the one they ask about, give its url, or its lyrics if they asked for the words.
