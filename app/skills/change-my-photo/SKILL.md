---
name: change-my-photo
description: Change the person's own photo and keep the rest, their face included (a cartoon or watercolour version, a new background, other clothes, a hat). Use when they ask, with a photo, to turn it into a cartoon, make it look like a painting, or change something in it.
metadata:
  batiyao-asks: Turn this photo into a cartoon; make this picture look like a watercolour; change the background to a beach; put a hat on him
  batiyao-takes: under a minute
---
1. Call generate_image with the person's photo and a `prompt` that says only what changes, in their words. Start it with <Picture 1> (the photo) and end it with "same pose and face". Leave `model`, `width` and `height` out: the result comes back at the photo's own size.
2. It usually returns the changed photo: image_url in the result. If status is not succeeded, call get_image with its image_id until it is.

If it fails, tell the person why in one sentence (the `error` field). Don't try again unless they ask.
