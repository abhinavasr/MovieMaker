# Studio graphics: the rules

Distilled 2026-12-08 from the HyperFrames skills (hyperframes 0.10.21, Apache 2.0, HeyGen;
`reference/` holds the parts we kept). Stripped out: the usage beacon and plan-usage checks,
the desktop app / "Framey" prompts, `media-use` (HeyGen avatars, voices, cloud), the global
skill install and self-update. Telemetry is off in the container (HYPERFRAMES_NO_TELEMETRY=1).

Templates are written by a person or Claude Code and reviewed; the studio's planner only fills
in their data (text, numbers, names). It never writes HTML: `hyperframes check` passed a scene
whose bars were missing and whose rows overlapped the title (measured 2026-12-08), so a
template is trusted only after its frames have been looked at.

## The render contract (a template that breaks one renders wrong or not at all)

1. Every timed element has `class="clip"`, `data-start`, `data-duration` (seconds). A clip is
   positioned absolutely: put a template's layout inside ONE full-frame clip (`#scene`).
2. The root's `data-duration` is the video's length; overrun is cut.
3. One paused GSAP timeline, registered after its tweens: `window.__timelines["main"] = tl`.
4. Nothing from the clock or the network: no `Date.now()`, unseeded `Math.random()`, fetches,
   timers, `repeat: -1`. Everything visible is a function of timeline time. GSAP is served
   locally from `assets/gsap.min.js`.
5. Never tween `display`/`visibility`/`autoAlpha` on a `.clip`; animate a child.
6. No CSS `transform` on an element GSAP transforms; animate transforms, never left/top/width/height.
7. Fonts: Inter, Outfit, Montserrat, Oswald, Playfair Display, EB Garamond (bundled, Latin).
   Burmese, Devanagari and other scripts fall back to the image's Noto fonts.
8. An overlay (lower third) has a transparent page and renders to ProRes 4444 with alpha.

## Motion (measured from their films)

- Arrive slow, leave clean: arrivals on a long tail (`expo.out`, `power4.out`); exits 40-50%
  shorter, accelerating (`power3.in`), one smooth motion.
- Not `power2.out` 0.5 s on everything. Overlap: the next element starts when the previous is
  30-50% done. Stagger: letters ~1 frame, words 60-120 ms, list items 40-80 ms.
- Titles: a landed title is dead still. Vary entrances between cards: per word blur 6px->0 in
  0.13 s 0.067 s apart; per word grey->ink; whole line blur 8px->0 in 0.13-0.2 s; per letter
  for a name 0.1 s apart, opacity 0.3->1 with a slight blur.
- Holds: a line to read holds 0.5 s + 0.3 s a word; the film's last line at least 2 s.
- Title size 4-9% of the frame height; quiet lines 2.5-4%. One accent word, meaningful.
- Looks generated (banned): breathing/floating/pulsing loops on titles, titles still moving after
  they land, a slow creeping scale, every card entering the same way, everything fading and
  sliding up. Continuous motion that works: a slow drift of the background (3-5 deg/s orbit).

## Cards over talking heads (overlays.md)

- A lower third lives in the bottom 30%; everything inside the 90% action-safe box, text inside
  the 80% title-safe box. Never over the face.
- Cards fade in 0.4 s (`power2.out`), out 0.35 s (`power2.in`). A static card goes dead after
  ~8 s. Density: one card per 8-12 s up to 3 min, 12-20 s up to 10 min.
- Over bright footage use a dark base (about rgba(15,16,22,.78)), not glass.

## Review (review.md), before a template is used

Render it, pull frames at its beats, and ask: does each frame read as what it is; is any text at
an edge, cropped or colliding; is every line on screen long enough to read; can every line be
read at 360 px wide (phone); which "looks generated" items are on screen?
