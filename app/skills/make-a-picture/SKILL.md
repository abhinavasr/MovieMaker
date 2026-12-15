---
name: make-a-picture
description: Draw a new picture from the person's words. Use when they ask to make, draw or generate a picture, an illustration, a poster, a logo idea or a wallpaper.
metadata:
  batiyao-asks: Make a picture of a fox in the snow; draw me a poster for my bakery; generate a wallpaper of a quiet beach
  batiyao-takes: about twenty seconds
---
1. Call generate_image with a `prompt`: the subject, the setting, the light and the style, and any words that must appear, from the person's request. If they asked for a shape, set `orientation`: portrait for tall, landscape for wide, square for square. Leave `model` out.
2. It usually returns the finished picture: image_url in the result. If status is not succeeded, call get_image with its image_id until it is.

If it fails, tell the person why in one sentence (the `error` field). Don't try again unless they ask.
