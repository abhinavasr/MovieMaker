---
name: show-my-pictures
description: List the pictures the person has made in Story Studio, newest first, each with its link. Use when they ask to see their pictures, what pictures they have made, or for a picture they made earlier.
metadata:
  batiyao-asks: Show me my pictures; what pictures have I made; find the picture I made yesterday
  batiyao-takes: a few seconds
---
1. Call list_images. It changes nothing. Each picture has an image_id, a title (the start of its prompt), its status and a url: the picture itself.

Tell the person the titles of the newest few. If they want one changed, its image_id is in this list.
