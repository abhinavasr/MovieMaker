# Story Studio — complete API specification

**Version:** 2.0 · **Date:** 2026-10-25 · **Owner:** Abhinava · **Base URL:** `https://studio.abhinava.xyz`

Story Studio is a single-GPU media studio. Everything below is **live**, unless it is marked **[not built]**.

| Capability | What it makes | Engine | Ways in |
|---|---|---|---|
| **Video projects** | A film from pictures + a story: a *storyboard* of animated scenes, or a *single* ~15 s clip with generated sound | MiniMax H3 (`minimax-h3-i2v`, `minimax-h3-ref2v`) via WIS | MCP · web pages |
| **Pictures** | Text-to-image and image-to-image (edit / combine up to 4 pictures) | MiniMax H3-Image via WIS (since 2026-12-05) | MCP |
| **Speech** | Text read aloud by 9 preset speakers, or a quick clone of a short voice clip; Burmese by 4 Burmese speakers or a clone; Hindi by 4 native Hindi speakers, the 9 presets (accented) or a clone | Qwen3-TTS (+ Whisper on the CPU for transcripts); VoxCPM2 for Burmese and native Hindi | MCP · web pages |
| **Songs** | Full songs with vocals, plus cover / repaint / extract / add-a-layer / extend / accompany on an existing track | ACE-Step 1.5 XL | MCP · web pages |
| **Personal voices** | A person's own trained voice (layers 1–2) and singing style (layer 3), used to re-sing songs, sing new ones and speak | RVC v2 + ACE-Step LoKr | MCP · **REST `/v1`** · web pages |

**Which interface to build on**

- **MCP** (`/mcp`) is the complete public API today. Every capability above is a tool. Part B documents every tool,
  generated from the live server's own schemas.
- **REST `/v1`** exists today **only for voices** (Part C). Plain-REST mirrors of the other tools
  (`/v1/projects`, `/v1/images`, `/v1/speech`, `/v1/music`) are **[not built]**. When built, they will take the
  same arguments and return the same objects as the MCP tools.
- `/api/*` routes are the web pages' private, cookie-only API. **Don't build on them.**

An app can call MCP directly: it is JSON-RPC over HTTPS (§A.2).

---

## Part A — How it all works

### A.1 Authentication (all interfaces)

OAuth 2.1: the authorization-code flow with PKCE, **device sign-in (RFC 8628)** for apps that can't redirect,
and dynamic client registration. Accounts are issued by the studio admin; there is no
public sign-up.

| Endpoint | Purpose |
|---|---|
| `GET /.well-known/oauth-protected-resource` (and `/mcp` suffix) | Resource metadata (RFC 9728) |
| `GET /.well-known/oauth-authorization-server` | Server metadata (RFC 8414) |
| `POST /oauth/register` | Dynamic client registration (RFC 7591) |
| `GET /oauth/authorize` | Sign-in page (studio username + password) |
| `POST /oauth/token` | Code → access + refresh tokens; refresh; device-code polling |
| `POST /oauth/device_authorization` | Device sign-in: get a code for the person to approve (below) |
| `GET/POST /activate` | Device sign-in: the page where the person enters the code and taps Allow |

- **Header:** send `Authorization: Bearer <access_token>` to `/mcp` and to `/v1/*`.
- **Missing or expired token:** `/mcp` answers `401` with a `WWW-Authenticate: Bearer resource_metadata=…`
  header, which is how clients discover where to sign in. `/v1` answers JSON `{"error","code":"unauthorized"}`.
- **Revocation:** disabling, expiring or deleting an account revokes its tokens on the next call.
- **Mobile apps:** register a custom-scheme redirect (`myapp://oauth`) and use PKCE S256. Embed no secret.
- **Sign-in inside a mini app, TV or script: device sign-in (RFC 8628).** Use this when the app can't
  redirect or open a pop-up. It needs no redirect address, and the person's password never passes through the
  app.

  ```http
  POST /oauth/register              {"client_name":"My mini app",
                                     "grant_types":["urn:ietf:params:oauth:grant-type:device_code","refresh_token"]}
                                    → {"client_id":"mcp_…"}             (once, then store it)
  POST /oauth/device_authorization  client_id=mcp_…                      (form-encoded)
                                    → {"device_code":"ssd_…","user_code":"WWVJ-NNHS",
                                       "verification_uri":"https://studio.abhinava.xyz/activate",
                                       "verification_uri_complete":"https://studio.abhinava.xyz/activate?code=WWVJ-NNHS",
                                       "expires_in":900,"interval":5}
  ```

  1. **Show the code.** The app shows "Go to studio.abhinava.xyz/activate and enter **WWVJ-NNHS**". Where
     links open outside the app, make `verification_uri_complete` a button or a QR code.
  2. **Approve.** The person signs in there, in any browser, and taps **Allow**.
  3. **Poll for the token.** Every `interval` seconds, the app sends
     `POST /oauth/token grant_type=urn:ietf:params:oauth:grant-type:device_code&device_code=ssd_…&client_id=mcp_…`.

  | Answer | Meaning | What to do |
  |---|---|---|
  | `authorization_pending` | Not approved yet | Keep polling |
  | `slow_down` | Polled too fast | Add 5 s to the interval |
  | `access_denied` | The person tapped **Cancel** | Stop |
  | `expired_token` | 15 minutes passed | Start again |
  | Tokens (`access_token`, `refresh_token`) | Approved | Use them |

  After that it is the normal token life: a 1 h access token, refreshed with `grant_type=refresh_token`.
- **Browser and mini apps (CORS):** `/mcp`, `/v1/*`, `/oauth/*`, `/.well-known/*`, `/dev` and the signed media
  links answer cross-origin calls from **any origin**, sandboxed `Origin: null` included. `OPTIONS` preflights
  get `204` with `Access-Control-Allow-Origin: *`, the requested headers allowed, and `WWW-Authenticate` exposed.
  Credentials (cookies) are **never** allowed cross-origin: send `Authorization: Bearer …` with
  `credentials: "omit"`, the browser default. Register as a public client (`token_endpoint_auth_method: "none"`)
  and use PKCE. The pages' cookie API `/api/*` has no CORS.

### A.2 Calling MCP from an app

`POST /mcp` takes JSON-RPC 2.0 over stateless Streamable HTTP (one request, one response, no session).

```http
POST /mcp
Authorization: Bearer <token>
Content-Type: application/json
Accept: application/json, text/event-stream

{"jsonrpc":"2.0","id":1,"method":"tools/call",
 "params":{"name":"generate_image","arguments":{"prompt":"a lighthouse at dusk","orientation":"landscape"}}}
```

- **Result:** `result.content[0].text` holds the tool's JSON result, as a string. `generate_image` adds an
  `image` content item, a small JPEG preview.
- **Errors:** a tool error comes back as `result.isError: true`, with a plain-English message in `content[0].text`.
- **Discovery:** `initialize` → `tools/list` returns the authoritative JSON Schema of every tool (Part B is
  generated from it). The server's `instructions` string, in the `initialize` result, is the usage guide that
  assistants read.
- **Assistants:** Claude / ChatGPT users just say "install studio.abhinava.xyz/install".

### A.3 Shared rules

- **One GPU.** Pictures and videos run through WIS's queue. Speech, songs and voice work run through the studio's
  own queue, which starts a job only when WIS is idle and enough VRAM is free. So any generation can wait.
  Every result reports where it is (`status`, `queue_position`, `message`).
- **Waiting within a call.** Calls that usually finish in time wait up to about 70 s and return the finished
  result. These are pictures, speech, songs and voice jobs. Otherwise they return the object still `queued` or
  `generating`, and you poll its `get_*` tool every ~10–20 s. Cloudflare cuts any request at ~100 s.
  Video renders never wait: poll `get_status` every 20–30 s.
- **Signed links.** Results carry download links that work without a token, so they can go straight into
  `<audio>`, `<img>` or `<video>`. They expire, and a fresh `get_*` call returns a fresh link.

| Link | Lifetime |
|---|---|
| Pictures, speech, songs, videos | **24 h** |
| Voice results | 7 days |
| Upload links | 1 h |

- **Retention.** Everything made or uploaded is **deleted 90 days after it last changed**. Every object carries
  `deleted_on` (a UTC date) and `days_left`. Apps should tell people to download what they want to keep.
  **Exception:** trained voices, voice profiles and singing-style models are kept until the owner deletes them.
- **Ownership.** Every object belongs to the account that made it. Another account gets "not found", never
  "forbidden".
- **Hourly limits** per account (the admin can mark an account unlimited):

| Kind | Limit per hour |
|---|---|
| Video renders | 10 |
| Pictures | 20 |
| Speech | 30, shared with voice speech |
| Songs | 12, shared with voice re-sing and voice songs |

  Separately, the studio's whole WIS key allows 60 picture/video jobs an hour across all users.
- **Uploads into projects:** up to 16 MB per file.

### A.4 Video projects

A **project** holds a story, pictures and optional audio. A **render** turns it into a video. There are two
modes, and `update_project(mode=…)` switches between them:

| | `storyboard` (with scenes) | `single` (without scenes) |
|---|---|---|
| Model | `minimax-h3-i2v`: animates one picture per scene | `minimax-h3-ref2v`: one clip from the story with reference pictures |
| Length | One clip per scene, 5 s by default (`seconds`), up to **12** scenes, joined into one film | One clip, up to ~15 s |
| Pictures | One per scene, 12 slots | Up to **9** references, named `<Picture 1>`, `<Picture 2>`… in the story |
| Audio | **Silent**, unless you add a soundtrack (1 audio slot: a song, speech, or an upload) | **Generated stereo sound**; up to 3 reference audio clips |
| Prompts | Each scene's prompt should describe **what moves and how the camera moves**; the model already has the picture | The story is the prompt |
| Match cuts | `match_cuts: true` uses scene *N*'s last frame as the start of scene *N+1*, so clips join without a jump | n/a |

**Sizes** (`orientation`): landscape 864×480, portrait 480×864, square 640×640.

**Upscale 2× (experimental, added 2026-11-21, off by default):** `update_project(upscale=…)` or the
project page. The video is made at the size above and delivered at twice it, with its sound, by an H3
latent upscaler in WIS. `latent` takes about 2.4× the render time and is sharper, but can invent fine
texture. `refine` takes about 2.7× and adds a short second sampling pass, giving the cleanest detail.
Measured on one 5 s portrait clip: 105 s plain, 250 s latent, 280 s refine.

**Typical flow, storyboard:**
1. `create_project(title, mode:"storyboard", story)`.
2. Add pictures with `add_file(image_id=…)` for pictures made with `generate_image`. Alternatives: `add_file(file=…)`
   for a file in the chat, `add_media(urls=[…])` for public URLs, or `get_upload_link` for a curl or browser upload.
3. `plan_scenes`. The studio's planner splits the story into one prompt per scene. When the planner is busy with
   a render it falls back to an even sentence split and says so, so you can rewrite with `set_scenes`.
4. Optionally `set_scenes([{scene, prompt, title?, seconds?}])`.
5. `render_video`. It returns at once, then you poll `get_status` until `succeeded` and use `video_url`.
6. **Re-render part of it:** `render_video(scenes:[2,4])` regenerates only those scenes and reuses the others.
   Measured: 100 s for one of two scenes, against 190 s for both.

**Single clip:** `create_project(mode:"single", story:"<Picture 1> walks into <Picture 2>…")`, add up to 9
pictures (and up to 3 audio clips), `render_video`, then poll.

**Timing:** about 2 minutes per 5 seconds of video. One project renders at a time; `renders_waiting` shows the
queue. `cancel_render` also stops the job in WIS.

**`get_status` result (real):**
```json
{"project_id":"prj_b139…","status":"succeeded","progress":100,"message":"done","renders_waiting":0,
 "scenes":[{"scene":1,"status":"done"},{"scene":2,"status":"done"}],
 "video_url":"https://studio.abhinava.xyz/v/prj_b139…/<exp>/<sig>/video.mp4","video_has_sound":false}
```

`get_project` returns the full project: settings, pictures, audio, scenes with prompts, status, `page_url`,
and `deleted_on` / `days_left`.

### A.4b The person's own footage (added 2026-11-30)

A video made from the person's **own** videos and photos, cut to music: a montage, a product video, a recipe
video or a travel vlog. Nothing is generated by a picture
or video model unless asked; the footage is watched by the person's thinking model (the 27B or Flash-Next,
their Settings choice) and cut on the CPU.

1. **Files in.** `add_footage(project_id, urls:[…])`: public URLs, up to 20 per call, 500 MB each. In the
   editor, the **Footage** tab takes files up to **2 GB** each (videos, photos, a song), up to 80 per
   production, uploaded in 32 MB pieces that resume after a dropped connection.
2. **Watched.** Each file gets a 540p preview copy. Videos are split into **moments**: at their own camera
   cuts, and long takes every ~4.5 s. Each moment is described (what, who, shot size), scored for quality and
   interest out of 10, and has its best part and where its subject is (for vertical crops). Photos are
   described and scored; near-duplicates are marked. A song gets its beats, bar lines and parts.
   Measured: 17 moments of video watched in ~35 s on the 27B.
3. **`footage(project_id)`** returns every file with its moments (`V<n>.<k>`) and photos (`P<n>`), and the
   studio's suggested length, shape and pace **with the reasons**, and the state of the cut.
4. **`make_cut(project_id, kind?, theme?, answers?, brief?, seconds?, pace?, music?, song_id?, mood?, aspect?, keep_sound?)`.**
   `kind` (added 2026-12-01) is the kind of video:
   - `montage` (default): the best moments cut to music, one scene per part of the song.
   - `product`: hook (under 2 s), hero shot with the product's name, one shot per feature with the feature as
     its caption, in use / unboxing, a spoken line if the seller talks about it, and an end card with name,
     offer and call to action. `answers`: `{name, features: [up to 3], offer, cta, where}`; `where` =
     `social` (9:16, ~20 s), `store` (1:1, ~30 s) or `marketplace` (16:9, ~45 s) sets the shape and length.
     **Captions and the end card use only the seller's words**: with no features given, a caption may only
     name what is visible, and any price, number or claim the model writes is dropped.
   - `recipe`: the finished dish first with its name, the ingredients (from the pasted recipe, or what is
     visible), the cooking as numbered steps **in the order it was filmed** (capture time; file order when the
     files have none), long stirring or simmering sped up 2-6× (silent; never someone talking), the plated
     dish last. `answers`: `{dish, style: quick|talk, recipe}`; with a recipe, the step captions use its words
     and never a quantity or time it does not have. `seconds`: 30, 60 or 90.
   - `travel`: a fast cold open, the trip title over a wide view, then day by day and place by place with a
     place card ("Day 2 · Kyoto") from each file's **capture time and GPS** (read with exiftool; places
     looked up offline from GeoNames, city level, so locations never leave the box; times converted to the
     place's local time), talking kept whole with its own sound, subtitles, and the music ducked under it, and
     a calm ending. `answers`: `{title, talk}`; the title defaults to the places and month. `seconds`: 60,
     180 or 300.

   `theme` is the look: `auto`, `natural`, `energetic`, `cinematic`, `nostalgic`, `dreamy`, `chill`, `fun`,
   `clean`, `adventure` or `fresh`. A look sets the pace, transitions, colour grade, fonts, the written
   music's mood and the opening/ending; it never changes which moments are chosen. `auto` = `clean` for
   products, `fresh` for recipes, `adventure` for travel, and from the brief for a montage.
   `music`: `song` (their uploaded song), `write` (ACE-Step writes one to fit the look; `mood` optional) or
   `none` (the clips' own sound). For a montage, `seconds` is 15, 30, 60, `"song"` or `"auto"`. The planner
   (the person's thinking model) fills named slots; code enforces the structure, order, captions and timing,
   and fills what the model leaves out, so the result follows the kind even when the model is unavailable.
   Every cut is snapped to the beat (a montage: every cut within 2 ms of a beat in the plan, under a frame in
   the export; the other kinds: within a third of the shot's length, and never inside someone's sentence).
   It **replaces** the production's shots with shots of make `footage` / `photo`, one scene per part, and
   puts the music on the music lane (played again under its own end when the film is longer than the song).
   About 10 s with an uploaded song, ~90 s when the music is written; a cut that keeps talking first waits
   for the listening (Whisper on the CPU, about twice each clip's length, done in the background after upload).
5. **Framing.** In a shape narrower than the footage, each shot is cropped around its subject; when the
   subjects do not fit (two people at either side), the whole picture is shown over a soft blurred fill.
6. **`swap_footage(project_id, shot_id, item?, in?, out?, move?, sound?, seconds?, frame?, caption?, speed?, subs_on?)`**
   changes one shot: another moment (`V<n>.<k>`, a piece of talk `V<n>.t<k>`, or a photo `P<n>`; if it is in
   another shot, the two trade), the part used, a photo's movement (`in`, `out`, `left`, `right`, `still`),
   framing `{x: 0-100, fit}`, the clip's own sound, the **caption** (empty removes it), **speed** (1-6×, silent)
   or the talking's subtitles.
7. **`footage_library(project_id, import_ids?)`** (added 2026-12-01) lists what the person made or uploaded
   before in their other productions: footage (with what the studio saw in it), songs (studio-written or
   uploaded) and clips the studio rendered. With `import_ids` it brings the chosen ones in: footage arrives
   **already watched and listened to** (files are linked, not copied; nothing is computed again), a song
   becomes one of this production's songs (`make_cut music=song song_id=…`), a rendered clip is watched like
   an upload. Nothing is reused unless the person picks it. `make_cut music=last` keeps the last cut's song;
   `music=write` always writes a new one.
8. **`set_cut_look(project_id, theme)`** changes the look of a finished cut without re-cutting: same moments,
   same music, the shots re-rendered on the CPU in seconds.
9. Export as usual. Productions with footage export at 1080×1920 (9:16), 1920×1080 or 1080×1080. Captions
   stay out of the strips the apps cover (about the bottom 20% and top 9% of a vertical video).

### A.5 Pictures

- **`generate_image(prompt)`** draws from the prompt alone. Pass `orientation` (square 1024², portrait
  864×1536, landscape 1536×864) or an explicit `width`/`height`.
- **`model`** (added 2026-11-22): `minimax-h3-image` (default since 2026-12-05; was `flux-2-klein-9b`), `nemotron-image`, `qwen-image-2.1-turbo` (~10 s) or
  `qwen-image-2.1` (base, 25 steps, ~15-46 s). Qwen-Image-2.1 is one 7B model that draws and edits and is
  notably good at lettering. Its weights are under the Qwen research licence; check it before any
  commercial use.
- **Image-to-image:** add up to **4 source pictures** to edit or combine them, saying in the prompt what to
  change. Sources are numbered in this order, and that order is what "picture 1" means in a prompt:
  1. `file` (attached in the chat)
  2. `base64`
  3. `image_ids` (earlier results)
  4. `pictures` (a project's pictures, with `project_id`)
  5. `urls`
- **Framing:** an edit with no size given is drawn at the first source's size, which keeps the framing.
- **Speed:** usually 8–30 s, inside the call. If it's still generating, poll `get_image`.
- **Editing a result:** pass its `image_id` as a source.
- **Using one in a video:** `add_file(image_id=…)`.
- **History:** `list_images` returns the 30 most recent pictures.

**Result (real):**
```json
{"image_id":"img_8025…","status":"succeeded","prompt":"…","made_from":"1 source picture(s)",
 "size":"1536x864","seed":3317594126108643,"deleted_on":"2027-01-22","days_left":89,
 "image_url":"https://studio.abhinava.xyz/i/img_8025…/<exp>/<sig>/image.png","link_expires_in_hours":24}
```

### A.6 Speech

- **`generate_speech(text)`** reads text with one of **9 preset speakers**, steered by `instruct` (e.g.
  "calm and slow"). The speakers:

| Speaker | Voice |
|---|---|
| Vivian | female, Chinese-native, bright young voice |
| Serena | female, Chinese-native, warm and gentle |
| Ono_Anna | female, Japanese-native, light and playful |
| Sohee | female, Korean-native, warm and emotional |
| Ryan | male, English-native, dynamic and energetic (default) |
| Aiden | male, American English, sunny and clear |
| Uncle_Fu | male, Chinese-native, low and mellow, older |
| Dylan | male, Beijing Chinese, youthful and natural |
| Eric | male, Sichuan Chinese, lively and slightly husky |

- **Quick clone, no training:** give a reference clip (`file`, `reference_base64` or `reference_url`) of
  8–20 s of clean speech, ≤ 30 s.
  - `match:"style"` (the default) copies accent, rhythm and delivery. It needs the clip's words: give
    `reference_text`, or they are transcribed automatically by Whisper on the CPU.
  - `match:"timbre"` copies only the colour of the voice.
  - `temperature` sets expressiveness (clones default to 0.7). `seed` repeats a result. `takes` makes 1–3
    variants.
- **Burmese (Myanmar), added 2026-11-20:** spoken by **VoxCPM2** (OpenBMB, Apache-2.0) in its own container.
  - Text that is mostly Burmese script, or `language:"Burmese"`, goes there. Auto detects it.
  - It has its own speakers: **Thiri** (default; female, warm and gentle, calm storyteller), **Nandar**
    (female, bright and cheerful), **Kyaw** (male, clear and confident) and **U_Ba** (male, deep and slow,
    older). They speak only Burmese, and the nine speakers above cannot speak Burmese; a mismatch is a 400.
  - `instruct` works. A clone can speak Burmese whatever language its clip is in. Burmese clones use the
    audio alone, so `reference_text`, `match` and `temperature` do not apply.
  - Text is spoken sentence by sentence and joined. Digits are read as numbers.
  - Chosen by a measured comparison of five open models. With a Burmese ASR as judge it scored about 5%
    syllable errors on news sentences; real human recordings scored 5.0%.
- **Hindi, added 2026-11-21:** two choices of voice.
  - Text that is mostly Devanagari, or `language:"Hindi"`, is Hindi. Auto detects it.
  - **Native Hindi voices on VoxCPM2** (the default): **Meera** (default; female, warm and gentle, calm
    storyteller), **Anaya** (female, bright and cheerful), **Arjun** (male, clear and confident) and
    **Vikram** (male, deep and slow, older). They speak only Hindi; a mismatch is a 400.
  - **The nine Qwen speakers** can also be chosen for Hindi. They are clear but carry a foreign accent.
  - Measured with Whisper as judge: on two test sentences the native voices made 0-6% character errors, the Qwen
    voices 2-10%. The gap is mostly accent (श said as स); Whisper writes Vikram's Hindi in Urdu script.
  - `instruct` works with both. Hindi clones run on VoxCPM2 and use the audio alone, as Burmese ones do.
- **Sanskrit śloka chant, added 2026-11-21:** `language:"Sanskrit"` (or `speaker:"Vagdhenu"`) CHANTS the
  text with **Vāgdhenu** (IISc, Apache-2.0), a metre-aware śloka-to-chant model with one voice. It is
  never auto-detected, because Hindi and Sanskrit share Devanagari.
  - Any Indian script or IAST. Several ślokas (each ending in ॥) are chanted one at a time and joined
    with a short pause.
  - `meter` picks the chandas (anuṣṭubh, vasantatilakā, mālinī, …) or `auto` (default) detects it per
    śloka. The clip's message names the metre used and says when detection fell back.
  - No cloning, no `instruct`, and not available in `speak_as_voice`.
- **Speed:** usually inside the call. If not, poll `get_speech`. `list_speech` lists recent clips.
- **As a soundtrack:** `add_file(speech_id=…)` puts a clip into a project.

**Result (real):**
```json
{"speech_id":"spk_23f4…","status":"succeeded","text":"…","voice":"cloned from a reference clip",
 "language":"Auto","match":"style","temperature":0.95,"seed":392707305,
 "reference_transcript_used":"…","duration_s":9.9,"deleted_on":"2027-01-23","days_left":89,
 "audio_url":"https://studio.abhinava.xyz/s/spk_23f4…/<exp>/<sig>/speech.mp3","link_expires_in_hours":24}
```

For a person's own **trained** voice, use Part C (`speak_as_voice`), not a quick clone.

### A.7 Songs

- **`generate_music`** makes songs with real vocals (ACE-Step 1.5 XL). `task` picks what it does:

| `task` | Give | What it does | Model |
|---|---|---|---|
| `describe` | `description` ("an upbeat Hindi wedding song about the monsoon") | Writes the lyrics, style and structure, and sings it | XL turbo + 4B composer |
| `custom` (default) | `lyrics` with `[Verse]`/`[Chorus]` tags + `style`, or `instrumental:true` | Your words in your style; a `reference_*` track can steer the sound | XL turbo |
| `cover` | a `source_*` + `style` (**required**) [+ new `lyrics`] | Re-performs the song in a new style; `strength` 0–1 (default 0.5; 0.3 = big genre change, 0.8 = subtle) | XL turbo |
| `repaint` | a `source_*` + `start`/`end` (3–90 s) | Regenerates only that stretch; the rest stays identical | XL turbo |
| `extend` | a `source_*` + `add_seconds` (10–120, default 30) | Continues past the end | XL turbo |
| `extract` | a `source_*` + `track` (vocals, drums, bass…) | Pulls out one stem | XL base |
| `add_layer` | a `source_*` + `track` + `style` describing the new part (**required**) | Generates a new stem that fits | XL base |
| `accompany` | a `source_*` + `instruments` + `style` (**required**) | Builds a band around a single part (e.g. an a-cappella vocal) | XL base |
| `my_voice` | a `source_*` of the person singing [+ `band_style`, `style`, `band`, `tuning`] | Cleans and gently tunes **their own** voice (never replaced by a model's) and plays a whole band round it; three takes to choose from | DiffSynth-Music |

- **Sources:** give exactly one of `source_music_id`, `source_speech_id`, `source_file`, `source_base64` or
  `source_url`; the same forms work for `reference_*`.
- **Lyrics for source tasks:** for cover, repaint and extend, if you give no lyrics the source's own are used.
  For a song made here they are reused; for an upload they are transcribed. Empty lyrics make the model mumble.
- **Options:** `language` (code, or `unknown` = auto), `duration` (10–360 s), `bpm`, `key`, `time_signature`,
  `seed`, `title`.
- **Speed:** a 40 s song takes about 60 s once it starts; stem tasks take 15–30 s. It waits in-call up to ~70 s,
  then poll `get_music`. `list_music` lists recent songs.
- **In a video:** `add_file(music_id=…)` uses a song as a storyboard soundtrack.

**Result (real):**
```json
{"music_id":"mus_6bc2…","status":"succeeded","task":"extract","title":"Pull out one stem",
 "requested_track":"vocals","duration_s":45.7,"seed":"2658947028","deleted_on":"2027-01-23","days_left":89,
 "audio_url":"https://studio.abhinava.xyz/m/mus_6bc2…/<exp>/<sig>/song.mp3","link_expires_in_hours":24}
```

### A.8 Personal voices (summary; full detail in Part C)

A person trains **their own** voice from their recordings in the browser (consent required, owner-only). Then
assistants and apps can use it:

- `resing_song`: change a song's singer to them, mixed back onto the original music.
- `sing_song`: a new song in their range and manner, optionally performed with their trained singing style.
- `speak_as_voice`: speech in their voice.

Creating a voice and uploading recordings are browser-only on purpose; `get_voice_upload_link` gives the page.

### A.9 Errors (MCP)

Tool errors come back as `isError: true` with a plain-English message that says what to fix. Examples:

- "describe the new sound for the cover, e.g. …"
- "repaint a stretch of 3–90 seconds; for longer changes use a cover"
- "you have made 12 songs in the last hour, which is the limit for this account"

Show the message to the person as it is. A job that fails later has `status:"failed"` and an `error` in the
same style.

### A.10 Not built yet

- **REST mirrors** for projects, pictures, speech and songs (`/v1/projects`, `/v1/images`, `/v1/speech`,
  `/v1/music`).
- **Voice extras:** webhooks, pagination, `Idempotency-Key`, `/v1/uploads`, `/v1/voices/{id}/convert`,
  adding a voice result straight into a project, `preview_url`, and rejecting recordings that contain two
  voices. See Part C for the voice parts.

---

## Part B — MCP tool reference (generated from the live server)

62 tools. Each one is `tools/call` with `{"name": …, "arguments": {…}}`. Arguments not listed are rejected (`additionalProperties: false`).

### Video projects

#### `list_projects` — List projects *(read-only)*

List the signed-in person's video projects, newest first, with each one's mode (storyboard = with scenes, single = without) and whether it has a finished video.

*No arguments.*

#### `get_project` — Get a project *(read-only)*

Everything about one project: story, settings, pictures, each scene's prompt, render status, and a download link for the finished video. Read this before regenerating.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |

#### `create_project` — Create a project

Starts a new, empty project: no video is made by this call. It returns project_id; nothing is made until render_video. Next: add_file a picture (or a video to restyle), or for a clip from words alone call render_video straight away -- it draws the starting picture. Choose its shape HERE, first, and draw every picture for it in that same shape (generate_image orientation = this orientation) -- a picture of another shape is cropped to fit.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `title` | string | **yes** |  |
| `mode` | string — one of: `storyboard`, `single` | **yes** | storyboard = WITH scenes (one picture per scene, joined). single = WITHOUT scenes (one clip, pictures are references, has sound). |
| `format` | string — one of: `film`, `episode`, `short`, `explainer`, `music`, `free` |  | What kind of production (storyboard only; a podcast is make_podcast instead). The result's format_basics says how that kind is structured and shot: follow it. |
| `answers` | object |  | The person's choices for that kind, e.g. {"minutes": 3, "genre": "drama"}. |
| `aspect` | string — one of: `9:16`, `16:9`, `1:1`, `2.39:1` |  | The film's shape, as in the New production form: 9:16 vertical, 16:9 widescreen, 1:1 square, 2.39:1 cinema (rendered 16:9, cropped to scope on export). Overrides orientation. Draw pictures in the matching orientation (2.39:1 -> landscape). |
| `orientation` | string — one of: `portrait`, `landscape`, `square` |  | The film's shape: landscape 864x480 (16:9, most films and storybooks), portrait 480x864 (9:16, phone videos), square 640x640. If the person did not say, pick what suits the request. |
| `story` | string |  | Storyboard: the story to split into scenes. Single: the prompt itself — motion, camera and sound. |
| `new_version` | boolean |  | Only when the person explicitly asked for a SEPARATE new production next to an existing one with the same title or story. Otherwise fix the existing one in place. |

#### `update_project` — Change story or settings

Change a project's title, story or settings; anything left out is kept. Setting `mode` switches the same pictures and story between WITH scenes (storyboard) and WITHOUT scenes (single) — then call render_video to regenerate it that way. Nothing is rendered by this call.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `title` | string |  |  |
| `story` | string |  | Storyboard: raw material for plan_scenes. Single: the prompt sent to the model; refer to pictures as <Picture 1>, <Picture 2>… |
| `mode` | string — one of: `storyboard`, `single` |  | storyboard = WITH scenes (one picture per scene, joined). single = WITHOUT scenes (one clip, pictures are references, has sound). |
| `orientation` | string — one of: `portrait`, `landscape`, `square` |  | portrait 480x864, landscape 864x480, square 640x640 |
| `seconds` | integer (≥ 1, ≤ 15) |  | Single: clip length, up to 15. Storyboard: length given to newly planned scenes, up to 11 (existing scenes keep theirs). Longer values are cut to the limit. |
| `match_cuts` | boolean |  | Storyboard only: each scene ends on the next scene's picture, so clips join without a jump. |
| `reference_fidelity` | string — one of: `match`, `max` |  | Single only: max = stronger likeness, much slower. |
| `upscale` | string — one of: `off`, `latent`, `refine` |  | Experimental 2x upscale, both modes (default off). The video is made at the normal size and delivered at twice it (portrait 960x1728), sound kept. latent: about 2.4x the render time, sharper but can invent fine texture. refine: about 2.7x, adds a short second pass and gives the cleanest detail. Applies to the next render. |

#### `add_media` — Add pictures or audio by URL

Add pictures (PNG/JPEG/WebP) or audio to a project from public http(s) URLs, in order. In a storyboard each picture becomes a scene; in a single clip each is a numbered reference. For a file in this chat use add_file instead.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `urls` | array of string | **yes** |  |

#### `add_file` — Add an attached or generated file

Add ONE picture (PNG/JPEG/WebP), audio file (WAV/MP3/M4A) or video (MP4/MOV/WebM) to a project -- one you generated or the person attached. Pictures and audio up to 16 MB; a video up to 95 MB goes into a storyboard project as a new scene whose look is changed as `change` says (restyle), keeping its action and sound. Pass it as `file` (or `base64` with `filename`), or pass `image_id` for a picture made with generate_image, `speech_id` for spoken audio from generate_speech, or `music_id` for a song from generate_music. Call once per file, in the order the pictures should be numbered. Use this instead of get_upload_link whenever the file lives in the chat.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `image_id` | string |  | A finished picture from generate_image, e.g. img_1a2b… |
| `speech_id` | string |  | Finished spoken audio from generate_speech, e.g. spk_1a2b… — added as audio (a storyboard soundtrack). |
| `music_id` | string |  | A finished song from generate_music, e.g. mus_1a2b… — added as audio (a storyboard soundtrack). |
| `file` | object {download_url, file_id} |  | The conversation file to add. |
| `base64` | string |  | Alternative to `file`: the file's bytes, base64 encoded. Only practical for small files. |
| `filename` | string |  | Optional name; its extension decides picture, audio or video (.mp4/.mov/.webm); without one the bytes decide. |
| `change` | string |  | Video only: what to change in it, e.g. "a hand-drawn cartoon" or "it is snowing". Its action and sound are kept; up to the first 14 s are restyled. |

#### `get_upload_link` — Get an upload link *(read-only)*

A one-hour link that accepts picture and audio files (not video) for one project by HTTP POST, with a ready curl command — for files on a disk you can reach with a shell. For a file in this conversation (generated or attached), use add_file instead.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |

#### `plan_scenes` — Plan scenes from the story *(destructive)*

In an existing project: split its story into one scene prompt per picture, REPLACING the current scenes (storyboard projects only). Skip this if you would rather write the prompts yourself with set_scenes.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |

#### `set_scenes` — Write scene prompts

In an existing project: set the prompt, title, length or use_case of scenes by number (storyboard projects only; scene 1 is the first picture). Only the scenes listed change. A prompt should say what moves and how the camera moves — not describe the still picture. use_case picks the model: animate (default), perform, longtalk, talk2, motion, recast, restyle; then give the scene its video (set_scene_video) or voices (set_scene_voice) when that use case needs them.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `scenes` | array of object | **yes** |  |

#### `render_video` — Generate or regenerate the video

Makes the project's video: queues it and returns at once (poll get_status); uses the studio's GPU and counts toward the hourly render limit. A single clip with no picture gets one first: the studio draws the starting picture from the story (about 20 s), so a video from words is create_project + render_video. It replaces the project's previous video. Storyboard: renders every scene and joins them, or pass `scenes` to regenerate only those and keep the other clips. Single: renders the one clip.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `scenes` | array of integer |  | Storyboard only: scene numbers to regenerate. Omit to regenerate the whole video. |

#### `get_status` — Check a render *(read-only)*

Render progress for a project, per scene, and the video download link once it has succeeded.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |

#### `cancel_render` — Cancel a render

Stops a project's queued or running render and frees the GPU; the previous video, if any, is kept.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |

### Pictures

#### `generate_image` — Generate a picture

Makes a picture from words, or changes the person's photo (a cartoon, a new background), on the studio's GPU. With only a prompt it is text-to-image. With source pictures it is image-to-image: the prompt says what to change, or how to combine them ("the person in picture 1 standing in the room from picture 2"). Up to 4 sources, from any mix of `file`, `base64`, `image_ids`, project `pictures` and `urls` — numbered in THAT order, which is what "picture 1" in the prompt refers to. An edit with no size given comes back at the first source's size. `model`: leave it out -- minimax-h3-image (the default) does text-to-image, edits and pictures from references (refer to them as <Picture 1>, <Picture 2>...), keeping a person's identity. nemotron-image composes crowded, many-subject scenes best but takes no source pictures. Use a qwen-image model ONLY when the person explicitly asks for Qwen. Usually returns the finished picture within the call; if `status` is not `succeeded`, call get_image. Counts against the account's hourly image limit.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `prompt` | string | **yes** | What to draw, or for image-to-image, what to change. |
| `model` | string — one of: `minimax-h3-image`, `nemotron-image`, `qwen-image-2.1-turbo`, `qwen-image-2.1`, `qwen-image-edit-2511` |  | minimax-h3-image: MiniMax H3-Image — the default for everything: text-to-image, edits and pictures from up to 16 references (<Picture 1>...) keeping a character's identity; ~15 s up to 2048x2048; nemotron-image: Nemotron-Labs-Image — for BUSY scenes (crowds, markets, many subjects); text only (no source pictures), ~30 s; the studio's planner picks it per shot; qwen-image-2.1-turbo: Qwen-Image-2.1 turbo — ONLY when the person explicitly asks for Qwen; ~10 s; qwen-image-2.1: Qwen-Image-2.1 base — ONLY when the person explicitly asks for Qwen; slower (25 steps); qwen-image-edit-2511: Qwen-Image-Edit 2511 — ONLY when the person explicitly asks for Qwen; up to 3 source pictures |
| `orientation` | string — one of: `square`, `portrait`, `landscape` |  | square 1024x1024, portrait 864x1536, landscape 1536x864. For a storyboard scene, match the project's orientation. |
| `width` | integer (≥ 256, ≤ 2048) |  | Exact size instead of orientation; give height too. |
| `height` | integer (≥ 256, ≤ 2048) |  |  |
| `seed` | integer (≥ 0) |  | Repeat a result exactly with the same prompt and seed. |
| `file` | object {download_url, file_id} |  | Image-to-image: a picture in this conversation. |
| `base64` | string |  | Image-to-image: a picture's bytes, base64 encoded. |
| `image_ids` | array of string |  | Image-to-image: earlier results from generate_image — pass the last one to refine it. |
| `urls` | array of string |  | Image-to-image: public http(s) links to pictures. |
| `project_id` | string |  | Only with `pictures`: the project they are in. |
| `pictures` | array of integer |  | Image-to-image: picture numbers in project_id. |

#### `get_image` — Check a picture *(read-only)*

Status of a picture from generate_image; once it has succeeded, the picture itself and a download link.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `image_id` | string | **yes** | e.g. img_1a2b… |

#### `list_images` — List pictures *(read-only)*

Lists the pictures the person has made with generate_image: the 30 most recent, newest first, with prompts and download links.

*No arguments.*

### Speech

#### `generate_speech` — Speak text aloud

Turn text into speech with Qwen3-TTS on the studio's GPU. By default a preset `speaker` reads it (Ryan if none given), optionally steered with `instruct`. To speak in someone else's voice instead, pass ONE reference audio clip (`file`, `reference_base64` or `reference_url`, 5-30 s of clear speech). BURMESE: text in Burmese script (or language=Burmese) is spoken by a separate engine, VoxCPM2, with its own speakers Thiri (default), Nandar, Kyaw and U_Ba; the other speakers cannot speak Burmese and these four speak only Burmese. A clone can speak Burmese whatever language the clip is in; for Burmese the clone uses the audio only, so reference_text, match and temperature have no effect. HINDI: text in Devanagari (or language=Hindi): native VoxCPM2 speakers Meera (default), Anaya, Arjun, Vikram (Hindi only), or any Qwen speaker with a foreign accent; Hindi clones run on VoxCPM2. SANSKRIT ŚLOKA CHANT: language=Sanskrit (or speaker=Vagdhenu) CHANTS the text as a traditional recitation with Vāgdhenu, a metre-aware model with one voice. It is never auto-detected, because Hindi and Sanskrit share Devanagari. Pass the verse in any Indian script or IAST; several ślokas (each ending in ॥) are chanted one by one and joined. The metre is detected unless `meter` is given; the result's message names the metre used; no cloning or `instruct`. By default (match=style) the clone copies the speaker's accent, pace and delivery: that needs the clip's exact words, which are transcribed automatically if `reference_text` is not given (pass it when you know it — accuracy matters). match=timbre copies only the voice colour. `takes` (1-3) makes variations to choose from; `seed` repeats one. Up to 1200 characters per clip — split longer text. Usually finishes within the call; otherwise poll get_speech (it may wait in a queue behind pictures/videos; the reply gives its position).

| Argument | Type | Required | Notes |
|---|---|---|---|
| `text` | string (max length 1200) | **yes** | The words to speak. |
| `speaker` | string — one of: `Vivian`, `Serena`, `Ono_Anna`, `Sohee`, `Ryan`, `Aiden`, `Uncle_Fu`, `Dylan`, `Eric`, `Thiri`, `Nandar`, `Kyaw`, `U_Ba`, `Meera`, `Anaya`, `Arjun`, `Vikram`, `Vagdhenu` |  | Preset voice. Vivian (female, Chinese-native, bright young voice); Serena (female, Chinese-native, warm and gentle); Ono_Anna (female, Japanese-native, light and playful); Sohee (female, Korean-native, warm and emotional); Ryan (male, English-native, dynamic and energetic); Aiden (male, American English, sunny and clear); Uncle_Fu (male, Chinese-native, low and mellow, older); Dylan (male, Beijing Chinese, youthful and natural); Eric (male, Sichuan Chinese, lively and slightly husky); Thiri (female, Burmese-native, warm and gentle, calm storyteller); Nandar (female, Burmese-native, bright and cheerful, lively); Kyaw (male, Burmese-native, clear and confident, friendly); U_Ba (male, Burmese-native, deep and slow, older and wise); Meera (female, Hindi-native, warm and gentle, calm storyteller); Anaya (female, Hindi-native, bright and cheerful, lively); Arjun (male, Hindi-native, clear and confident, friendly); Vikram (male, Hindi-native, deep and slow, older and wise); Vagdhenu (Sanskrit śloka CHANT (traditional metre-aware recitation, Vāgdhenu); Sanskrit only). The first nine (Qwen) speak every language except Burmese, Hindi with a foreign accent; Thiri, Nandar, Kyaw and U_Ba speak only Burmese; Meera, Anaya, Arjun and Vikram speak only Hindi, natively; Vagdhenu chants Sanskrit ślokas only. |
| `meter` | string — one of: `auto`, `anuṣṭubh`, `pramāṇikā`, `vasantatilakā`, `upajāti`, `indravajrā`, `upendravajrā`, `vaṃśastha`, `rathoddhatā`, `śālinī`, `indravaṃśā`, `drutavilambita`, `bhujaṅgaprayāta`, `mālinī`, `śārdūlavikrīḍita`, `sragdharā`, `gadya` |  | Sanskrit chant only: the chandas to chant in. auto (default) detects it from the verse; anuṣṭubh is the common śloka metre (e.g. the Gītā). |
| `language` | string — one of: `Auto`, `English`, `Chinese`, `Japanese`, `Korean`, `German`, `French`, `Russian`, `Portuguese`, `Spanish`, `Italian`, `Hindi`, `Burmese`, `Sanskrit` |  | Language of the text; Auto detects it (Burmese script goes to the Burmese voices; Devanagari is Hindi, spoken by Meera unless a speaker is given). |
| `instruct` | string (max length 500) |  | Preset speakers only: how to say it, e.g. "warm and slow, like a bedtime story" or "angry, shouting". |
| `file` | object {download_url, file_id} |  | Voice clone: an audio clip in this conversation. |
| `reference_base64` | string |  | Voice clone: an audio clip's bytes, base64. |
| `reference_url` | string |  | Voice clone: a public http(s) link to an audio clip. |
| `reference_text` | string |  | Voice clone: the exact words spoken in the reference clip. Transcribed automatically when omitted. |
| `match` | string — one of: `style`, `timbre` |  | Voice clone: style (default) = accent, pace and delivery too; timbre = voice colour only. |
| `temperature` | number (≥ 0.1, ≤ 1.5) |  | Expressiveness / variation. Clones default to 0.7; lower is flatter, higher is livelier. |
| `seed` | integer (≥ 0) |  | Repeat a take exactly (same text, voice and settings). |
| `takes` | integer (≥ 1, ≤ 3) |  | How many variations to make (each counts toward the hourly limit). |

#### `get_speech` — Check spoken audio *(read-only)*

Status of spoken audio from generate_speech (sound only, no video), and its audio link once it has succeeded.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `speech_id` | string | **yes** | e.g. spk_1a2b… |

#### `list_speech` — List spoken audio *(read-only)*

The signed-in person's 30 most recent audio clips from generate_speech, newest first, with their text and audio links.

*No arguments.*

### Songs

#### `generate_music` — Make a song

Make a song or music on the studio's GPU (ACE-Step 1.5 by default). `task` picks what to do:
- describe: one sentence in `description`; the studio writes family-safe lyrics about it in the song's language and checks them before singing, plus the style.
- custom (default): your `lyrics` — use [Verse], [Chorus], [Bridge], [Intro], [Outro] tags on their own lines — plus a `style` (genre, instruments, mood, vocal type, tempo: "female vocal, acoustic folk, fingerpicked guitar, warm, 90 bpm"). Set instrumental=true for no vocals. A reference_* track steers the sound.
- cover: re-perform source_* in a new `style` (required) — the original words are kept unless you give new `lyrics`; `strength` 0-1 = how closely to follow the source (default 0.5; 0.3 = big genre change, 0.8 = subtle).
- repaint: regenerate seconds `start`..`end` (3-90 s) of source_*; the rest is kept. `style`/`lyrics` default to the source song's.
- extract: pull one stem (`track`) out of source_*.
- add_layer: generate a new stem (`track`) that fits source_*; `style` describes only that new part (required).
- extend: make source_* longer by `add_seconds` (10-120, default 30); optional `lyrics` are sung in the new part.
- accompany: build `instruments` around a single track (e.g. a band under an a-cappella vocal); `style` describes the arrangement (required).
- my_voice: the person SINGS in source_* (no music needed, 8 s to 5 min); their own voice is cleaned and gently tuned (`tuning`), never replaced, and a whole band is played round it, three takes to choose from. `band_style` auto, indian or filmi; `band` and `style` (mood, instruments wanted or not wanted) are requests; give `bpm` only if they sang to a known beat. Takes 2-4 minutes; get_music returns every take's link.
For an uploaded source with no `lyrics`, the words are transcribed from it.
`model`: ace-step (default) or flash = ACE Music V1 Flash, faster and strong on English songs and instrumentals; new songs (describe/custom) only, and it cannot sing Hindi -- Hindi, languages Flash lacks, a reference_* track and every edit task are made with ACE-Step (the result's model_used and model_note say so). Flash's engine starts for the job, so a Flash song takes up to a minute longer to begin.
Usually 20-90 s once it starts. While the GPU is busy with pictures or videos it waits in a queue; the reply gives queue_position — then poll get_music every ~20 s. Give the person the audio_url. Counts against the account's hourly music limit.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `task` | string — one of: `describe`, `custom`, `cover`, `repaint`, `extract`, `add_layer`, `extend`, `accompany`, `my_voice` |  |  |
| `model` | string — one of: `ace-step`, `flash` |  | ace-step (default) or flash (optional: faster; English and instrumental new songs; not Hindi). |
| `description` | string (max length 1000) |  | describe: what the song should be, e.g. "an upbeat Hindi wedding song about the monsoon". |
| `lyrics` | string (max length 4000) |  | The words to sing, with [Verse]/[Chorus] section tags. |
| `style` | string (max length 1000) |  | Genre, instruments, mood, vocal type, tempo. |
| `instrumental` | boolean |  | No vocals. |
| `language` | string — one of: `en`, `hi`, `zh`, `ja`, `ko`, `es`, `fr`, `de`, `pt`, `it`, `ru`, `ar`, `bn`, `ta`, `te`, `mr`, `pa`, `ur`, `sa`, `unknown` |  | Language the lyrics are sung in (code). unknown = auto. |
| `duration` | number (≥ 10, ≤ 360) |  | Length in seconds; omit to let the model choose. |
| `bpm` | integer (≥ 30, ≤ 300) |  |  |
| `key` | string |  | e.g. "C major", "A minor". |
| `time_signature` | string — one of: `2`, `3`, `4`, `6` |  | Beats per bar: 2, 3, 4, or 6 (6/8). |
| `seed` | integer (≥ 0) |  | Repeat a result with the same inputs and seed. |
| `strength` | number (≥ 0, ≤ 1) |  | cover: how closely to follow the source (default 0.5). |
| `start` | number (≥ 0) |  | repaint: from (s). |
| `end` | number (≥ 0) |  | repaint: to (s). |
| `add_seconds` | number (≥ 10, ≤ 120) |  | extend: how many seconds to add (default 30). |
| `track` | string — one of: `vocals`, `backing_vocals`, `drums`, `bass`, `guitar`, `keyboard`, `strings`, `synth`, `percussion`, `brass`, `woodwinds`, `fx`, `instrumental` |  | extract / add_layer: which stem. vocals = only the voices; instrumental (extract only) = everything but the voices: the song without its singer, karaoke; drums, bass, guitar ... = only that instrument. |
| `instruments` | array of string (vocals, backing_vocals, drums, bass, guitar, keyboard, strings, synth, percussion, brass, woodwinds, fx) |  | accompany: instruments to build around the track. |
| `band` | array of string (tabla, mridangam, dholak, dhol, manjira, harmonium, tanpura, santoor, sitar, sarod, veena, sarangi, carnatic_violin, bansuri, shehnai, acoustic_guitar, piano, strings, synth_pad, bass, drums, lofi_beat, electric_guitar, flute, cello, saxophone) |  | my_voice: instruments to ask the band for; omit for auto. |
| `band_style` | string — one of: `auto`, `indian`, `filmi` |  | my_voice: auto (default), indian = harmonium, tabla, bansuri; filmi = piano, guitar, strings, bansuri. |
| `tuning` | string — one of: `light`, `natural`, `strong`, `off` |  | my_voice: how much to correct the pitch (default natural). |
| `title` | string |  | Optional name for the song. |
| `source_music_id` | string |  | source track for cover/repaint/extract/add_layer/extend/accompany/my_voice: an earlier song from generate_music. |
| `source_speech_id` | string |  | source track for cover/repaint/extract/add_layer/extend/accompany/my_voice: a clip from generate_speech. |
| `source_file` | object {download_url, file_id} |  | source track for cover/repaint/extract/add_layer/extend/accompany/my_voice: an audio file in this conversation. |
| `source_base64` | string |  | source track for cover/repaint/extract/add_layer/extend/accompany/my_voice: audio bytes, base64. |
| `source_url` | string |  | source track for cover/repaint/extract/add_layer/extend/accompany/my_voice: a public http(s) link to audio. |
| `reference_music_id` | string |  | Style reference (custom/describe): an earlier song from generate_music. |
| `reference_speech_id` | string |  | Style reference (custom/describe): a clip from generate_speech. |
| `reference_file` | object {download_url, file_id} |  | Style reference (custom/describe): an audio file in this conversation. |
| `reference_base64` | string |  | Style reference (custom/describe): audio bytes, base64. |
| `reference_url` | string |  | Style reference (custom/describe): a public http(s) link to audio. |

#### `get_music` — Check a song *(read-only)*

Status of a song from generate_music — queue position while waiting; once it has succeeded, the audio link, the final lyrics and the bpm/key it was made in.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `music_id` | string | **yes** | e.g. mus_1a2b… |

#### `list_music` — List songs *(read-only)*

The signed-in person's 30 most recent songs from generate_music, newest first.

*No arguments.*

### Personal voices

#### `list_voices` — List my voices *(read-only)*

The person's own trained voices (made from their own recordings), with status, how much audio they have, and the measured voice profile (range, vibrato, tone). Voices are private to their owner and are kept until deleted.

*No arguments.*

#### `get_voice` — Get a voice *(read-only)*

One voice: status, training progress, profile.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `voice_id` | string | **yes** |  |

#### `get_voice_upload_link` — Link to add recordings *(read-only)*

A page where the PERSON creates a voice and uploads or records their own voice in their browser. Give them the URL. Never upload someone's voice for them.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `voice_id` | string |  | omit to create a new voice |

#### `train_voice` — Train a voice

Start training once the person has uploaded at least 5 minutes of singing (10-30 sounds fuller). Runs in slices on the shared GPU (20-40 min). Poll get_voice.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `voice_id` | string | **yes** |  |
| `quality` | string — one of: `standard`, `high` |  |  |

#### `resing_song` — Change the singer to my voice

Re-sing a song's lead vocal in the person's trained voice and mix it back onto the original music. key=auto moves the vocal by octaves into their range. It keeps the original melody and phrasing. Give the song as one source_*.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `voice_id` | string | **yes** |  |
| `key` | string |  | auto, or semitones -24..24 |
| `keep_backing_vocals` | boolean |  |  |
| `source_music_id` | string |  | a song from generate_music |
| `source_file` | object {download_url, file_id} |  |  |
| `source_url` | string |  | public http(s) audio link |
| `source_base64` | string |  |  |

#### `sing_song` — Sing a new song in my voice

Sings a song in the person's own trained voice, from a `description` or `lyrics` + optional `style`. Needs a voice they have trained; for any other song use generate_music. It is performed in their range and manner from their voice profile. About 1-2 minutes when the GPU is free.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `voice_id` | string | **yes** |  |
| `description` | string (max length 1000) |  |  |
| `lyrics` | string (max length 4000) |  |  |
| `style` | string (max length 1000) |  |  |
| `language` | string |  |  |
| `duration_s` | number (≥ 10, ≤ 360) |  |  |
| `seed` | integer (≥ 0) |  |  |
| `use_style_model` | boolean |  | perform it with the person's trained singing style when they have one (default true) |
| `style_strength` | number (≥ 0, ≤ 1) |  | how strongly (default 0.8) |

#### `speak_as_voice` — Speak text in my voice

Say text in the person's trained voice. Burmese (Myanmar) and Hindi text work too: they are detected automatically (or pass language=Burmese / language=Hindi) and spoken by the VoxCPM2 engine before the person's timbre is applied.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `voice_id` | string | **yes** |  |
| `text` | string (max length 2000) | **yes** |  |
| `language` | string |  |  |
| `delivery` | string |  | e.g. calm and slow |

#### `get_voice_job` — Check a voice job *(read-only)*

A resing/song/speech job: when it has succeeded, audio_url and stems (links work for 7 days; files are deleted after 90 days).

| Argument | Type | Required | Notes |
|---|---|---|---|
| `job_id` | string | **yes** |  |

### Other

#### `get_guide` — How to use Story Studio *(read-only)*

The step-by-step recipe for a job, with the rules that keep the person's work safe. Call it BEFORE starting an episode, podcast or footage cut. topic: characters, sound, episode, podcast, footage, media, use_cases, editor (omit for the list).

| Argument | Type | Required | Notes |
|---|---|---|---|
| `topic` | string — one of: `characters`, `sound`, `episode`, `podcast`, `footage`, `media`, `use_cases`, `editor` |  |  |

#### `add_footage` — Add the person's own videos and photos

Add the person's OWN footage -- videos, photos, or a song -- to a production (made with create_project + the editor, or any storyboard project) by public URL, for a video cut from their footage with make_cut. The studio prepares and watches each file: the moments in every video, what is in them, quality and interest. Up to 20 URLs, 500 MB each here (the editor's Footage tab takes 2 GB files, uploaded in pieces).

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** |  |
| `urls` | array of string | **yes** |  |

#### `footage` — See the person's footage *(read-only)*

What the studio found in the person's own footage in a production: each file's status, its moments (V<n>.<k>) and photos (P<n>) with descriptions and scores, the studio's suggested length / shape / pace with the reasons, and the state of the cut.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** |  |

#### `make_cut` — Cut the person's footage into a video

Make a video from the person's own footage, every cut on the beat. kind: montage (best moments to music), product (hook, hero with the name, one shot per feature with its caption, in use, end card with name/offer/call to action), recipe (finished dish first, ingredients, steps in filming order with numbered captions, long cooking sped up) or travel (cold open, trip title, day/place cards from the files' time and GPS, talking kept with subtitles). answers: product {name, features[], offer, cta, where: social|store|marketplace}; recipe {dish, style: quick|talk, recipe}; travel {title, talk}. theme: auto or a look (natural, energetic, cinematic, nostalgic, dreamy, chill, fun, clean, adventure, fresh). music: song (their uploaded song), write (the studio writes one to fit) or none. seconds: montage 15/30/60/song/auto; recipe 30/60/90; travel 60/180/300; product follows where. REPLACES the production's shots. Ask the person first (one short round, with the suggestions from `footage`); poll `footage` for the cut, then export with render_video or send them to editor_url.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** |  |
| `brief` | string |  |  |
| `kind` | string — one of: `montage`, `product`, `recipe`, `travel` |  |  |
| `theme` | string — one of: `auto`, `natural`, `energetic`, `cinematic`, `nostalgic`, `dreamy`, `chill`, `fun`, `clean`, `adventure`, `fresh` |  |  |
| `answers` | object |  |  |
| `seconds` | string |  | 15, 30, 60, song or auto |
| `pace` | string — one of: `auto`, `calm`, `upbeat`, `energetic` |  |  |
| `music` | string — one of: `song`, `write`, `last`, `none` |  |  |
| `song_id` | string |  |  |
| `mood` | string |  |  |
| `aspect` | string — one of: `9:16`, `16:9`, `1:1` |  |  |
| `keep_sound` | boolean |  |  |

#### `footage_library` — Reuse the person's earlier footage and songs

In an existing project: bring in footage, songs or clips from the person's other productions, or list them to choose from. That is footage (already watched), songs (studio-written or uploaded) and clips the studio rendered; with import_ids the chosen ones come into this production (no upload, no re-watching, no music writing). Offer it; import only what the person picks. An imported song is used with make_cut music=song song_id.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** |  |
| `import_ids` | array of string |  |  |

#### `swap_footage` — Change one shot of a footage cut

Change one shot made from the person's footage: another moment (item V<n>.<k> or P<n>; if it is already in another shot the two trade), the part used (in/out seconds), the photo's movement, framing {x 0-100, fit}, the clip's own sound, the caption on screen (empty removes it), speed (1-6, silent when sped up; never on talking) or subs_on.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** |  |
| `shot_id` | string | **yes** |  |
| `caption` | string |  |  |
| `speed` | number |  |  |
| `subs_on` | boolean |  |  |
| `item` | string |  |  |
| `in` | number |  |  |
| `out` | number |  |  |
| `move` | string — one of: `in`, `out`, `left`, `right`, `still` |  |  |
| `sound` | boolean |  |  |
| `seconds` | number |  |  |
| `frame` | object |  |  |

#### `set_cut_look` — Put a template on a footage cut

Put a TEMPLATE on a finished footage cut without re-cutting -- colour, effects tied to the music (flash, zoom punch, glitch, zap, speed ramps...), transitions, text style, overlays and sound effects -- the same moments and music, re-rendered on the CPU in seconds. theme = a template id from list_templates.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** |  |
| `theme` | string | **yes** |  |
| `sfx` | boolean |  |  |

#### `list_templates` — List templates for a footage cut *(read-only)*

The templates for a footage cut: built-in (velocity, glitch_drop, photo_dump, cinematic, ...), the person's own and shared ones, what each does, and which is in use.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** |  |

#### `design_template` — Design new templates with the studio's AI

Have the studio's thinking model design NEW templates for a cut from a vibe in the person's words, a trend they describe (style only, never a song), or a change to an existing template (base_template). They appear in the person's Templates gallery to preview and use.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** |  |
| `vibe` | string |  |  |
| `trend` | string |  |  |
| `base_template` | string |  |  |
| `count` | integer |  |  |

#### `set_scene_video` — Give a scene its video

In an existing project: give a scene the video it works from (storyboard projects only), for use_case motion (copy its movements), recast (replace a person in it), restyle (change its look) or perform (a loose motion/camera guide). Either another scene's rendered clip (from_scene) or a public video URL (video_url, up to 95 MB).

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `scene` | integer (≥ 1) | **yes** |  |
| `from_scene` | integer (≥ 1) |  |  |
| `video_url` | string |  |  |

#### `set_scene_voice` — Give a scene its voice or song

In an existing project: give a scene its voice or song (storyboard projects only), for use_case longtalk (one voice or song, up to 60 s) or talk2 (speaker 1, then speaker 2). From a finished generate_speech result (speech_id), a generate_music result (music_id) or a public audio URL. The scene's length follows the voices.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `scene` | integer (≥ 1) | **yes** |  |
| `speaker` | integer — one of: `1`, `2` |  | talk2: 1 or 2 |
| `speech_id` | string |  |  |
| `music_id` | string |  |  |
| `audio_url` | string |  |  |

#### `make_video` — Make a video

Makes a short video in one call from words, a picture or the person's own video (restyled). It uses the studio's GPU (counts toward the hourly render limit) and returns at once with project_id; poll get_status. A picture comes as `file`, `base64` or `image_id`; a video file is restyled with `prompt` as the new look. For films with scenes, characters and lines use create_project and the scene tools instead.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `prompt` | string | **yes** | Words or picture: what is seen, what moves, how the camera moves and what is heard, one paragraph (a picture with just "animate this" is fine: the studio adds gentle, natural movement). Video file only: the new look, e.g. a hand-drawn cartoon. |
| `file` | object {download_url, file_id} |  | The person's picture (PNG/JPEG/WebP, up to 16 MB) or video (MP4/MOV/WebM, up to 95 MB) as a conversation file. |
| `base64` | string |  | Alternative to `file`: the picture's or video's bytes. |
| `filename` | string |  | The file's name; its extension decides picture or video (.mp4/.mov/.webm = video); without one the bytes decide. |
| `image_id` | string |  | A picture made with generate_image, as the first frame. |
| `orientation` | string — one of: `portrait`, `landscape`, `square` |  | portrait = 9:16 (phones), landscape = 16:9, square = 1:1. Default portrait. |
| `seconds` | integer (≥ 3, ≤ 15) |  | Length from words or a picture (default 10). A restyled video keeps its own length, up to 14 s. |
| `title` | string |  | Optional; the prompt's start by default. |

#### `my_library` — My library *(read-only)*

The person's Library of characters, places, props, styles and voices, kept for every project (then those in their other productions): name, kind, description, picture. Use one in a project with set_characters (same name) or add it by from_ref_id.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `query` | string |  |  |

#### `list_characters` — List characters *(read-only)*

Lists an existing project's characters, places, props (outfits, objects) and styles (storyboard projects only): description, picture (picture_url), what goes with them, their voice, and whether the person has chosen the look.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |

#### `set_characters` — Add or change characters

In an existing project: add or change characters, places, props and styles by name (storyboard projects only). Give each character the story's own description (age, skin, hair, clothes), a `voice` brief (gender, age, pitch, timbre, pace, accent) -- their own voice is designed from it -- and `goes_with`: the props (outfit, objects) and style that always come with them. A picture the person gives (image_id or picture_url) is their look; a character sheet (several views side by side) is cut into views automatically.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `characters` | array of object |  |  |
| `remove` | array of string |  |  |

#### `draw_characters` — Draw characters

In an existing project: draw pictures for the characters, places, props and styles that have none (or `names`, or `again` to redraw; storyboard projects only). Then show them to the person and ask them to choose: nothing else is made with a character until choose_looks.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `names` | array of string |  |  |
| `again` | boolean |  |  |
| `prompt` | string |  |  |
| `model` | string |  |  |

#### `choose_looks` — Choose characters' looks

In an existing project: record that the person has chosen these characters' looks (omit `characters` for all of them). Call it ONLY after showing the person the pictures and hearing their choice. Until then no scene picture, voice or video is made with a character.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `characters` | array of string |  |  |
| `person_chose` | boolean | **yes** | true = the person saw the pictures and chose. Never set it on your own judgement. |

#### `design_voice` — Design a character's voice

In an existing project: design (or redesign) a character's own voice from a voice brief (or their description). expressive=true keeps the same voice but makes it livelier (a new sample in their own attitude) -- use it when their lines sound flat or robotic. Their lines are voiced again in it.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `character` | string | **yes** |  |
| `voice` | string |  |  |
| `expressive` | boolean |  |  |

#### `edit_picture` — Edit a picture

Change something in a scene's picture (scene) or a character's picture (character) and keep everything else: say only what changes ('she is not smiling', 'evening light'). Returns options; use_picture puts the chosen one in place.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `scene` | integer (≥ 1) |  |  |
| `character` | string |  |  |
| `instruction` | string | **yes** |  |
| `count` | integer (≥ 1, ≤ 3) |  |  |
| `model` | string |  |  |

#### `use_picture` — Use a picture

Put a picture in as a scene's picture (it becomes that scene's first frame) or a character's picture (that also chooses the character's look). PREFERRED: draw scene pictures with YOUR OWN image tool and pass them here as `file` (or base64 / picture_url); the studio turns them into video. No image tool? Use a studio picture (generate_image, edit_picture) as image_id, or draw_scene_pictures.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `image_id` | string |  |  |
| `file` | object {download_url, file_id} |  | A picture in this conversation (one you generated or the person attached). |
| `base64` | string |  |  |
| `picture_url` | string |  |  |
| `scene` | integer (≥ 1) |  |  |
| `character` | string |  |  |

#### `add_character_sheet` — Add a character or place from one picture

In an existing project: make a character or place from ONE reference-sheet picture (the best way). Draw the sheet with your own image tool, or with generate_image if you have none (a turnaround on a plain background: front, three-quarter, side, back and a face close-up; for a place: the main view plus wide / reverse / detail / aerial views) and pass it here. The studio's own model cuts it into views, says which is which, writes the description and (for a character) a voice brief, and makes the asset every scene draws from. One plain picture also works: the studio then draws the other views itself. Same name again = replace that look. person_chose=true only if the person approved this look; else show them and call choose_looks after.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `file` | object {download_url, file_id} |  | A picture in this conversation (one you generated or the person attached). |
| `base64` | string |  | Alternative: the picture's bytes, base64. |
| `picture_url` | string |  | Alternative: a public picture URL. |
| `image_id` | string |  | Alternative: a studio picture. |
| `name` | string |  | The character's or place's name. |
| `kind` | string — one of: `character`, `location`, `prop` |  | Leave out to let the studio decide from the picture. |
| `description` | string |  | Optional: what the story says about them. |
| `voice` | string |  | Optional voice brief (characters), e.g. "warm older woman, slow, Burmese". |
| `person_chose` | boolean |  |  |

#### `review_scenes` — Review the scene pictures *(read-only)*

Shows an existing project's scene pictures as ONE contact sheet (a single image) plus the studio's own judge verdict per scene (score, problems, suggested fix) and a continuity check of the whole sequence against the character sheets. Look at it and critique: does each scene show the story moment, with the right characters in their approved looks and the film's style? Then send ALL fixes in one revise_scenes call. Pictures without a verdict are judged in the background (call again in a few minutes). Cheap: use it instead of get_image on each scene.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `sheet` | boolean |  | include the contact sheet (default true) |

#### `revise_scenes` — Fix scene pictures from notes

Fix many scenes in ONE call: [{scene, note, redraw?}]. Each note is a plain instruction for that scene's picture ("the turtle bites the middle of the stick; the geese hold the ends in their beaks"). The studio edits the picture (or draws it again when redraw=true -- for a wrong composition), judges the new one against the current one and keeps the better. Runs in the background, one scene at a time (~30-60 s each); then call review_scenes.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `notes` | array of object | **yes** |  |

#### `set_lines` — Add spoken lines

What is SAID in an editor production: dialogue and narration under scenes, each line voiced automatically in its speaker's own voice (designed from the character's voice brief, a preset, or a cloned sample). speaker = a character's name, or a narrator added with set_characters(kind=voice); leave it out for an unassigned line. Lip-sync (longtalk/talk2) scenes speak the lines under them; other scenes play them over the picture. delivery = how to say it ("whispering, scared").

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `lines` | array of object | **yes** |  |

#### `draw_scene_pictures` — Draw scene pictures

In an existing project: draw each scene's picture (or `scenes`; storyboard projects only) from its characters, their outfits and its place, keeping each character the same person; scenes of one camera set-up are made from its first picture, and a reviewer checks faces, text and the room and fixes or redraws by itself. redraw=true draws pictures again (e.g. when characters look different from scene to scene). Runs in the background; get_status shows progress. No video is made.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `project_id` | string | **yes** | A project id, e.g. prj_1a2b… |
| `scenes` | array of integer |  |  |
| `redraw` | boolean |  |  |

#### `share_to_batiyao` — Share to Batiyao

Posts a finished item to the person's Batiyao (a post COSTS them 1.0 BuckBuck; a story is free): kind project (its film), image, speech or music. mode post (text up to 500 characters, no #hashtags; COSTS the person 1.0 BuckBuck -- confirm_spend only after they agreed) or story (free; a picture or a video up to 30 s; safe for everyone).

| Argument | Type | Required | Notes |
|---|---|---|---|
| `kind` | string — one of: `project`, `image`, `speech`, `music` | **yes** |  |
| `id` | string | **yes** |  |
| `mode` | string — one of: `post`, `story` | **yes** |  |
| `text` | string |  |  |
| `rating` | string — one of: `sfw`, `suggestive`, `nsfw` |  |  |
| `confirm_spend` | boolean |  |  |

#### `make_podcast` — Make a podcast

Make a two-host DEBATE PODCAST about a topic, end to end: research agents read the web for each side, fact-checkers check every claim against fresh sources, a neutral orchestrator keeps the points where the hosts really collide, and the script is written segment by segment. It lands in the studio's editor as a new production: the two hosts as characters (the person chooses their looks; voices designed from the description), a scene per segment, and InfiniteTalk talking shots with every line under them. Takes ~10-25 minutes; returns podcast_id at once. Use it whenever the person asks for a podcast, debate, discussion show or two-person conversation episode. FIT THE SIDES TO THE TOPIC with hosts[].lens: a comparison (X vs Y) gets one host arguing for X and one for Y; a yes/no question one for and one against; left vs right (the default, hosts Elena Vance and Marcus Sterling) only for political policy questions. Give each host a name, look and voice that suit their side (e.g. an Indian host arguing for India). Leave hosts out and the podcast's own research planner draws two fitting sides and hosts from the topic. When the person names their OWN characters as hosts (e.g. "with Mahira and Abhay"), pass hosts:[{name}] with the full names only: their look, views and voice come from the person's character library as they are, and the shot pictures start at once. Defaults: about 8 minutes, 16:9.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `topic` | string | **yes** | The question or topic they debate. |
| `title` | string |  |  |
| `minutes` | number |  | 3-30, default 8. |
| `lenses` | string — one of: `left_right`, `optimist_skeptic`, `reform_tradition` |  | Only if the person asked for exactly these sides; otherwise leave it out (the sides are drawn from the topic). |
| `hosts` | array of object |  |  |
| `aspect` | string — one of: `16:9`, `9:16`, `1:1` |  |  |
| `language` | string |  | Language of the script, default English. |
| `focus` | string |  | Research focus or constraints. |
| `review` | array of string (research, points) |  | Stop for the person to review these first (default: none). |

#### `get_podcast` — Check a podcast *(read-only)*

Where a podcast run stands (status, progress, message); at a review gate the research or debate points; when done, project_id and editor_url. full=true adds the fact-checks, debate points and script.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `podcast_id` | string | **yes** |  |
| `full` | boolean |  |  |

#### `list_podcasts` — List podcasts *(read-only)*

The person's podcast runs, newest first.

*No arguments.*

#### `continue_podcast` — Continue a podcast

Continue a podcast waiting for review (status review_research or review_points). At review_points, `points` replaces the debate points (each: title, debateQuestion, aPosition, bPosition, factualGround, philosophicalVulnerability).

| Argument | Type | Required | Notes |
|---|---|---|---|
| `podcast_id` | string | **yes** |  |
| `points` | array of object |  |  |

#### `cancel_podcast` — Cancel a podcast *(destructive)*

Stop a podcast run now (frees the GPU). Use it the moment the person says stop or changes their mind about the topic.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `podcast_id` | string | **yes** |  |

#### `recast_podcast_hosts` — Change a podcast's hosts

Make the person's own characters (by name, e.g. from their Library) the two hosts of a podcast that is not built yet -- even while it runs. The research and fact-checks are kept; the script is written again with them, and their looks and voices are used. Use it when the person names the hosts they want after make_podcast started.

| Argument | Type | Required | Notes |
|---|---|---|---|
| `podcast_id` | string | **yes** |  |
| `hosts` | array of string | **yes** | the two names, host A first |

#### `retry_podcast` — Retry a podcast

Continue a failed or cancelled podcast from where it stopped (finished steps are kept).

| Argument | Type | Required | Notes |
|---|---|---|---|
| `podcast_id` | string | **yes** |  |

---

## Part C — Personal voices: REST `/v1` API (layers 1–3)

This is the full voice specification (source: `docs/VOICE_API_SPEC.md`). Its §-numbers are its own.


### Contents

1. [What the product does](#1-what-the-product-does)
2. [Conventions](#2-conventions)
3. [Authentication](#3-authentication)
4. [Jobs: the async model every endpoint uses](#4-jobs-the-async-model-every-endpoint-uses)
5. [Voices — training a personal voice (layers 1 + 2)](#5-voices--training-a-personal-voice-layers-1--2)
6. [Style models — learning how a person sings (layer 3)](#6-style-models--learning-how-a-person-sings-layer-3)
7. [Using a voice](#7-using-a-voice)
8. [MCP tools](#8-mcp-tools)
9. [Limits, errors, privacy](#9-limits-errors-privacy)
10. [Backend implementation notes](#10-backend-implementation-notes)
11. [Acceptance tests](#11-acceptance-tests)
12. [Open questions](#12-open-questions)

---

### 1. What the product does

A person uploads recordings of **their own voice** — speaking and, more importantly, singing.
The studio trains three things from them:

| Layer | Name in API | What it captures | Needs from the person | Built on |
|---|---|---|---|---|
| 1 | `voice` (model) | How their voice **sounds** (timbre), in the singing register | ≥ 5 min of singing (10–30 sounds fuller; speech optional) | RVC v2 |
| 2 | `voice.profile` | Their **range**, vibrato, tone (breathy/bright), typical dynamics | nothing extra — measured from layer-1 uploads | analysis |
| 3 | `style_model` | How they **sing** — phrasing, ornamentation, delivery | ≥ 3 full songs (8+ min) of them singing, with lyrics; 10–20 is better | ACE-Step 1.5 LoKr adapter |

Then the voice can be used to:

| Use | Endpoint | What happens |
|---|---|---|
| Change the singer | `POST /v1/voices/{id}/resing` | An existing song is separated, its lead vocal is re-sung in the voice — moved into the person's range — and mixed back onto the **original** music. |
| Sing a new song | `POST /v1/voices/{id}/songs` | A new song is composed and performed in the person's manner (profile + reference clip, plus style model if trained), then rendered in their exact voice. |
| Speak text | `POST /v1/voices/{id}/speech` | Text-to-speech, converted to their voice. |
| Video soundtracks | `POST /v1/projects/{id}/audio` | Any result above goes into a storyboard / single-clip video project. |

**Important honesty rule for the UI:** layer 1 alone changes *how it sounds*, not *how it is sung*.
Without layer 3, a re-sung song keeps the original singer's melody and phrasing. Layer 2 moves it into the
person's range and steers new songs toward their manner. The UI must not promise "sings exactly like you"
unless a style model is attached.

---

### 2. Conventions

- **Transport:** HTTPS only. JSON request and response bodies (`Content-Type: application/json`), except
  file uploads, which are `multipart/form-data`.
- **Prefix:** all new endpoints live under `/v1/`. The existing `/api/*` routes are the web page's private API
  (cookie-only) and are **not** for third-party apps.
- **IDs:** opaque strings with a type prefix: `voi_…` voice, `clip_…` clip, `sty_…` style model,
  `vjob_…` voice job, `mus_…` song, `spk_…` speech, `prj_…` project. Treat them as opaque.
- **Times:** Unix seconds (float) in JSON fields ending `_at`.
- **Durations:** seconds, as numbers, in fields ending `_s`.
- **Audio in:** mp3, wav, flac, m4a, ogg, webm, or a video file (its soundtrack is used). Anything is decoded
  server-side. Max **100 MB** per file; longer files are cut to the limits in §9.
- **Audio out:** mp3 (44.1 kHz stereo, 320 kbps) by default; `?format=wav` on any `audio_url` gives WAV.
- **Media links:** results carry **signed URLs** (`/a/<id>/<exp>/<sig>/<name>`), valid **7 days**, that work
  without auth (so they can be put in an `<audio>` tag or shared). Re-fetch the object for a fresh link.
- **Pagination:** list endpoints take `?limit=` (default 30, max 100) and `?before=<created_at>`; responses
  have `{"items": [...], "next_before": <float|null>}`.
- **Idempotency:** every `POST` that creates something accepts an `Idempotency-Key` header (any string ≤ 64
  chars). The same key within 24 h returns the original response instead of creating a duplicate.

---

### 3. Authentication

**[exists]** The studio is an OAuth 2.1 authorization server: authorization-code + PKCE, **device sign-in
(RFC 8628)**, dynamic client registration and refresh tokens. It is what the MCP server already uses. Accounts are issued by the
studio admin; there is no public sign-up.

| Endpoint | Purpose |
|---|---|
| `GET /.well-known/oauth-authorization-server` | Server metadata (RFC 8414) |
| `GET /.well-known/oauth-protected-resource` | Resource metadata (RFC 9728) |
| `POST /oauth/register` | Dynamic client registration (RFC 7591) |
| `GET /oauth/authorize` | Sign-in + consent page (user enters studio username/password) |
| `POST /oauth/token` | Code → tokens; refresh; device-code polling |
| `POST /oauth/device_authorization` | Device sign-in: get a `user_code` for the person to approve |
| `GET/POST /activate` | Device sign-in: the page where the person enters the code and approves |

**[exists]** Every `/v1/*` endpoint accepts `Authorization: Bearer <access_token>` from that same server.

- Scope: `studio` (the only scope; all endpoints).
- A disabled, expired or deleted account gets `401` on the next call (tokens are revoked server-side).
- A mobile app registers itself once with `redirect_uris: ["myapp://oauth"]` and uses PKCE (S256).
  It must not embed any secret.
- **A sandboxed mini app, TV or script** that can't redirect or open a pop-up uses **device sign-in**. It
  registers with `grant_types` containing `urn:ietf:params:oauth:grant-type:device_code` (no redirect needed),
  shows the person a code to approve at `/activate`, and polls `/oauth/token`. The full call sequence and
  answers are in the complete spec, §A.1.
- **Browser and mini apps (CORS):** `/v1/*`, `/mcp` and `/oauth/*` accept cross-origin calls from any origin,
  `Origin: null` included. Preflights get `204`. Cookies are never accepted cross-origin: send the bearer token.

---

### 4. Jobs: the async model every endpoint uses

Everything that touches the GPU is **asynchronous**. The single GPU (RTX 4090, 24 GB) is shared with
the studio's picture/video service, songs and speech. Work waits in **one queue**. A create call returns
immediately with a job; the client polls, or registers a webhook.

#### 4.1 Job object

```json
{
  "id": "vjob_8f2c…",
  "kind": "resing",                 // see table below
  "status": "queued",               // queued | running | succeeded | failed | cancelled
  "message": "waiting for pictures/videos ahead of it to finish",
  "queue_position": 3,              // 1 = next; null unless queued
  "progress": 0.0,                  // 0..1, best effort; null when unknown
  "stage": "separating",            // human-readable step, see each endpoint
  "eta_s": 95,                      // best-effort estimate; null when unknown
  "error": null,                    // plain-English reason when failed
  "created_at": 1792950000.1,
  "updated_at": 1792950012.4,
  "result": null,                   // filled when succeeded; shape per kind
  "voice_id": "voi_…"
}
```

| `kind` | Created by | `result` shape |
|---|---|---|
| `voice_training` | `POST /v1/voices/{id}/train` | `{"voice": Voice}` |
| `style_training` | `POST /v1/style-models/{id}/train` | `{"style_model": StyleModel}` |
| `resing` | `POST /v1/voices/{id}/resing` | `Audio` + `stems` |
| `song` | `POST /v1/voices/{id}/songs` | `Audio` + `lyrics`, `style`, `bpm`, `key` |
| `speech` | `POST /v1/voices/{id}/speech` | `Audio` |
| `transcribe` | `POST /v1/style-models/{id}/songs` (auto) | `{"lyrics": "…"}` |

`Audio`:
```json
{ "audio_url": "https://studio.abhinava.xyz/a/…/song.mp3", "duration_s": 42.3,
  "expires_at": 1793554800.0 }
```

#### 4.2 Endpoints

| Method & path | Description |
|---|---|
| `GET /v1/jobs/{job_id}` | One job. Poll every **5 s** while `running`, every **20 s** while `queued`. |
| `GET /v1/jobs?status=&kind=&voice_id=` | The caller's jobs, newest first. |
| `POST /v1/jobs/{job_id}/cancel` | Cancel. `queued` → `cancelled` at once. `running` stops at the next safe point (training stops after the current slice and keeps its progress). Returns the job. |

#### 4.3 Webhooks (optional)

Any create call may include `"callback_url": "https://…"`. On every status change the server POSTs the
job object there. The body is signed: header `X-Studio-Signature: t=<unix>,v1=<hex HMAC-SHA256 of
"<t>.<body>">`, keyed by a per-client webhook secret **[new]**, returned as `webhook_secret` by
`POST /oauth/register`. Expect retries
(1 m, 5 m, 30 m); respond 2xx within 10 s. Polling must still work — webhooks are a convenience.

#### 4.4 Typical times (measured on this GPU when it is free)

| Job | Time |
|---|---|
| Re-sing a 3-min song | ~60–90 s |
| Speech, 1 paragraph | ~10–20 s |
| New 40 s song in a voice | ~80–120 s |
| Voice training, 15 min of audio | ~20–40 min of GPU, in ~5-min slices (wall-clock longer when busy) |
| Style model (LoKr), 15 songs | ~30–90 min of GPU, in slices |

When the card is busy, a job's wait is unbounded up to **45 min** for generation jobs (then
`failed` with a "GPU stayed busy" error) and **72 h** for training jobs.

---

### 5. Voices — training a personal voice (layers 1 + 2)

#### 5.1 Lifecycle

```
 create ──► collecting ──(upload clips, ≥ minimum)──► ready_to_train ──train──► training
                ▲                                                            │
                └────────────── add more clips / retrain ◄── ready ◄─────────┘
                                                       (failed ◄─┘)
```

| `status` | Meaning |
|---|---|
| `collecting` | Accepting clips; minimum not met yet. |
| `ready_to_train` | Enough usable audio; `train` allowed. |
| `training` | A `voice_training` job is queued or running. |
| `ready` | Model trained; usable by every §7 endpoint. |
| `failed` | Last training failed; `last_error` says why; clips are kept; `train` again allowed. |

#### 5.2 Voice object

```json
{
  "id": "voi_3a91…",
  "name": "My voice",
  "status": "ready",
  "created_at": 1792950000.0,
  "consent": {                       // see §9.3
    "attested": true,
    "statement_version": "2026-10-25",
    "attested_at": 1792950000.0
  },
  "dataset": {
    "clips": 9,
    "total_s": 1260.4,               // after cleaning
    "singing_s": 840.2,
    "speech_s": 420.2,
    "usable": true,
    "warnings": ["2 clips have background music; vocals were separated automatically"]
  },
  "training": {
    "epochs_done": 300, "epochs_target": 300,
    "slices_done": 7,
    "trained_at": 1792960000.0,
    "quality": "good"                // good | fair | poor — from held-out loss, see §10.4
  },
  "profile": Profile,                // null until trained (§5.6)
  "style_model_id": "sty_…",         // null if none attached (§6)
  "preview_url": "https://…/preview.mp3",  // a fixed test phrase sung in the voice
  "last_error": null
}
```

#### 5.3 Endpoints

| Method & path | Body | Returns | Notes |
|---|---|---|---|
| `POST /v1/voices` | `{"name": str, "consent": {"attest": true, "statement_version": "2026-10-25"}}` | `201` Voice | `consent.attest` must be `true` or `400`. Max **3** voices per account. |
| `GET /v1/voices` | – | list of Voice | Only the caller's. |
| `GET /v1/voices/{id}` | – | Voice | |
| `PATCH /v1/voices/{id}` | `{"name": str}` | Voice | |
| `DELETE /v1/voices/{id}` | – | `204` | Deletes clips, model, profile, style model and all intermediate files. Results already made (songs/speech) are kept. Irreversible. |
| `POST /v1/voices/{id}/clips` | multipart: `file`, `kind` = `singing` \| `speech` \| `auto` (default `auto`), optional `lyrics` (str) | `201` Clip | Upload one recording. Analysed synchronously on the CPU (≤ 30 s for a 5-min clip). |
| `GET /v1/voices/{id}/clips` | – | list of Clip | |
| `DELETE /v1/voices/{id}/clips/{clip_id}` | – | `204` | Not allowed while `training`. |
| `GET /v1/voices/{id}/clips/{clip_id}/audio` | – | audio | The cleaned clip as it will be trained on, for the person to check. |
| `POST /v1/voices/{id}/train` | `{"quality": "standard" \| "high"}` (default `standard`) | `202` Job (`voice_training`) | Allowed in `ready_to_train`, `ready`, `failed`. Retraining replaces the model when it succeeds. |
| `GET /v1/voices/{id}/profile` | – | Profile | `404` until trained. |

#### 5.4 Clip object

```json
{
  "id": "clip_77b0…",
  "name": "chorus-take-2.m4a",
  "kind": "singing",                // detected or given
  "duration_s": 182.0,              // original
  "usable_s": 164.5,                // after removing silence, music, noise
  "status": "ok",                   // ok | rejected
  "checks": {
    "music_removed": true,          // accompaniment was separated out
    "reverb_removed": false,
    "noise_db": -52.1,              // noise floor; < -45 is good
    "clipping": false,
    "single_speaker": true
  },
  "warnings": [],
  "rejected_reason": null           // e.g. "more than one voice in this recording"
}
```

**Clip rules the server enforces (the app should explain them before upload):**

- Only the uploader's own voice. One person per clip. A recording with two voices is **rejected**.
- Background music is fine — it is separated out automatically — but clean a-cappella is best.
- Each clip: 5 s – 10 min. Per voice: up to 60 min total; up to 40 clips.
- **Minimum to train:** **5 min usable singing** (`singing_s ≥ 300`); under 10 min the voice trains with a warning that more songs sound fuller. Duplicating clips does not help: it is the same as training longer. Speech-only voices are allowed but
  flagged `"warnings": ["trained mostly on speech — singing will sound thin"]`, and their minimum is 10 min
  of usable speech.
- Recommended: 15–30 min, covering the person's low and high notes, soft and loud.

#### 5.5 Recording guidance (show this in the app)

- Quiet room, no echo; phone 20–30 cm from the mouth; no auto-tune or effects.
- Sing songs you know well, across your range: low, middle, high, soft and loud.
- 10 short songs beat one long one. Include some speaking if you'll use speech.

#### 5.6 Profile object (layer 2)

Measured from the training clips when training finishes. Read-only.

```json
{
  "range": {
    "low_hz": 174.6,  "low_note": "F3",     // 5th percentile of sung pitch
    "mid_hz": 261.6,  "mid_note": "C4",     // median
    "high_hz": 523.3, "high_note": "C5",    // 95th percentile
    "comfortable": ["A3", "A4"]             // 25th–75th percentile
  },
  "voice_type": "alto",                     // bass | baritone | tenor | alto | mezzo | soprano (by range)
  "vibrato": { "rate_hz": 5.6, "extent_cents": 38, "share_of_long_notes": 0.62 },
  "tone": { "breathiness": 0.41, "brightness": 0.57, "dynamics_db": 14.2 },  // 0..1 scales
  "style_caption": "warm breathy alto, light quick vibrato on held notes, gentle dynamics",
  "reference_clip_id": "clip_77b0…"         // best clean singing excerpt; used to steer new songs
}
```

---

### 6. Style models — learning how a person sings (layer 3)

A style model is a small adapter for the song model (ACE-Step 1.5, LoKr) trained on **full songs the person
sang, with their lyrics**. With it attached, new songs are *performed* with their phrasing and
ornamentation before the voice model gives them their exact sound.

It belongs to one voice. Creating a style model does not change the voice.

#### 6.1 Lifecycle

`collecting` → (≥ **3** songs with confirmed lyrics and ≥ **8 minutes**; 10–20 songs recommended) → `ready_to_train` → `training` → `ready` | `failed`

**As built:** training runs **whole, not in slices**. It starts as soon as WIS is idle and 21 GB of the card is free, at any hour (the box is dedicated; `STUDIO_STYLE_TRAIN_WINDOW` can restrict start hours if ever needed), on the separate `music-train` engine. Epochs are sized to a ~90-minute run, from 80 to 300. A `style_train` job may wait up to 72 h. Drafted lyrics come from Whisper on the CPU; a draft that loops ("hmm, hmm…") is discarded and the person is asked to type the words. The trained adapter (~15 MB) is kept; the uploaded songs expire after 90 days.

#### 6.2 StyleModel object

```json
{
  "id": "sty_51de…",
  "voice_id": "voi_3a91…",
  "status": "ready",
  "songs": 14,
  "songs_with_lyrics": 14,
  "total_s": 2710.0,
  "training": { "epochs_done": 500, "epochs_target": 500, "trained_at": 1793000000.0 },
  "strength_default": 0.8,
  "last_error": null
}
```

#### 6.3 Endpoints

| Method & path | Body | Returns | Notes |
|---|---|---|---|
| `POST /v1/voices/{voice_id}/style-model` | `{}` | `201` StyleModel | One per voice. Voice must exist; it need not be trained yet. |
| `GET /v1/style-models/{id}` | – | StyleModel | |
| `DELETE /v1/style-models/{id}` | – | `204` | Detaches from the voice and deletes everything. |
| `POST /v1/style-models/{id}/songs` | multipart: `file`, optional `lyrics`, optional `title` | `201` StyleSong | A full song the person sang (with or without music). If `lyrics` is missing, a `transcribe` job drafts them; the song is `needs_review` until confirmed. |
| `GET /v1/style-models/{id}/songs` | – | list of StyleSong | |
| `PATCH /v1/style-models/{id}/songs/{song_id}` | `{"lyrics": str, "confirmed": true}` | StyleSong | The person corrects and confirms the lyrics. |
| `DELETE /v1/style-models/{id}/songs/{song_id}` | – | `204` | |
| `POST /v1/style-models/{id}/train` | `{}` | `202` Job (`style_training`) | Needs ≥ 10 confirmed songs. |

StyleSong:
```json
{ "id": "ssong_…", "title": "Tum Hi Ho", "duration_s": 241.0,
  "lyrics": "[Verse]\n…", "lyrics_source": "transcribed",   // given | transcribed
  "status": "needs_review",                                   // needs_review | ok | rejected
  "language": "hi", "bpm": 94, "key": "F minor", "caption": "…" }   // caption/bpm/key auto-labelled
```

Rules: 3–40 songs, each 30 s – 6 min (only the first 240 s of each is used), solo lead vocal by the person (backing music fine). Lyrics must be
confirmed by the person — wrong lyrics teach wrong pronunciation.

---

### 7. Using a voice

Every endpoint in §7 requires the voice's `status` to be `ready` and the caller to **own** it (`404`
otherwise — never `403`, so voice IDs don't leak). Each creates a Job (§4). Each counts toward the hourly
limits in §9.

#### 7.1 Change the singer — `POST /v1/voices/{id}/resing`

Re-sing an existing song's lead vocal in the voice and mix it back on the original music.

**As built:** `multipart/form-data` with these fields:

| Field | Value |
|---|---|
| `file` **or** `music_id` | the song: an upload (≤ 100 MB), or a studio song id |
| `key` | `auto` (default), or whole semitones `-24..24` |
| `keep_backing_vocals` | `true` (default) / `false` |
| `reverb` | `0..1`, default `0.2` |
| `vocal_db`, `music_db`, `backing_db` | optional whole-dB gains |
| `title` | optional |

(`url`/`upload_id` sources and `style_strength` are planned; MCP `resing_song` already accepts
`source_url`, `source_file`, `source_base64`.)

- `key: "auto"` moves the **converted vocal only, by whole octaves**, toward the voice's
  `profile.range.mid_hz`: no move when the original singer's median is within 5 semitones, otherwise the
  nearest whole octave (at least one). The music never changes key. Measured: converting a male lead at its
  own pitch still sounded more like the original singer; one octave up made it sound like the trained voice.
  An integer `key` that is a multiple of 12 moves the vocal only; any other integer moves the whole song
  (vocal, music and backing). The applied shift is reported as `key_shift_semitones`.
- `style_strength > 0` (needs a style model): the lead line is first re-performed by the song model with the
  style adapter, then converted. Melody changes slightly toward the person's phrasing; the music is
  untouched. `0` = pure voice swap.
- Stages: `fetching` → `separating` → `converting` → `mixing`.

`result`:
```json
{ "audio_url": "…/resing.mp3", "duration_s": 213.4, "expires_at": …,
  "key_shift_semitones": 12,
  "stems": { "vocal_url": "…", "music_url": "…", "backing_url": "…" } }
```

#### 7.2 Sing a new song — `POST /v1/voices/{id}/songs`

```json
{
  "description": "a gentle monsoon love song in Hindi",   // EITHER description …
  "lyrics": "[Verse]\n…", "style": "acoustic pop, …",    // … OR lyrics (+ optional style)
  "language": "hi",                                       // optional; default auto
  "duration_s": 60,                                       // 10..360, optional
  "bpm": 90, "key": "A minor",                            // optional
  "use_style_model": true,                                // default true if one is ready
  "style_strength": 0.8,                                  // 0..1, adapter scale
  "seed": 1234,                                           // optional
  "callback_url": "optional"
}
```

What the server does (the app needn't care, but it explains the stages):
`composing` (writes lyrics if only a description was given) → `performing` (song model; the voice's
`style_caption` is merged into the style, its reference clip steers timbre, the style adapter is
applied when used, and the key is chosen to fit the voice's range) → `separating` → `converting`
(voice model) → `mixing`.

`result`: `Audio` + `{"lyrics", "style", "bpm", "key", "seed", "stems": {...}}`.

#### 7.3 Speak text — `POST /v1/voices/{id}/speech`

```json
{ "text": "Once upon a time…",                 // 1..2000 chars
  "language": "en",                             // optional; default auto
  "delivery": "calm and slow",                  // optional speaking-style hint
  "callback_url": "optional" }
```

Stages: `speaking` → `converting`. `result`: `Audio`.

#### 7.4 Re-sing / convert a short vocal — `POST /v1/voices/{id}/convert`

For apps that already have a dry vocal (e.g. the person hums a melody, or another singer's a-cappella).
No separation and no mixing.

```json
{ "source": { "upload_id": "upl_…" }, "key": "auto", "content": "singing" }  // singing | speech
```

#### 7.5 Put a result in a video project — `POST /v1/projects/{project_id}/audio`

**[new; uses the existing project model]**

```json
{ "job_id": "vjob_…" }   // or "music_id" / "speech_id" [exists]
```

Returns `{"project_id": "prj_…", "files": n}`. In a storyboard it becomes the soundtrack. In single-clip
mode it becomes a reference audio (the clip model takes up to 3).

#### 7.6 Uploads — `POST /v1/uploads`

multipart `file` → `201 {"upload_id": "upl_…", "duration_s": 213.4, "expires_at": …}`. Kept 24 h. Use
for any `source.upload_id`. Up to 100 MB.

#### 7.7 Existing endpoints a voice app will also want **[exists, via MCP today; to be mirrored at `/v1`]**

| Capability | MCP tool | Mirror at |
|---|---|---|
| Make a song (describe / lyrics / cover / repaint / extract / add_layer / extend / accompany) | `generate_music`, `get_music`, `list_music` | `POST /v1/music`, `GET /v1/music/{id}`, `GET /v1/music` |
| Speech with preset speakers or a quick clone (no training) | `generate_speech`, `get_speech`, `list_speech` | `POST /v1/speech`, … |
| Pictures | `generate_image`, `get_image`, `list_images` | `POST /v1/images`, … |
| Video projects | `create_project`, `update_project`, `add_file`, `render_video`, `get_status`, … | `/v1/projects/…` |

`/v1` mirrors take the same arguments as the MCP tool's input schema (`GET /mcp` → `tools/list` gives the
authoritative JSON Schema for each) and return the same objects.

---

### 8. MCP tools

**[exists]** `https://studio.abhinava.xyz/mcp` — stateless Streamable HTTP, same OAuth (§3). Users add it to
Claude / ChatGPT with "install studio.abhinava.xyz/install". Current tools:

`list_projects, get_project, create_project, update_project, add_media, add_file, get_upload_link,
plan_scenes, set_scenes, render_video, get_status, cancel_render, generate_image, get_image,
list_images, generate_speech, get_speech, list_speech, generate_music, get_music, list_music`

**[new]** voice tools. Each is a thin wrapper over the `/v1` endpoint shown, with the same arguments and
results.

| Tool | Wraps | Notes for the tool description |
|---|---|---|
| `list_voices` | `GET /v1/voices` | read-only |
| `get_voice` | `GET /v1/voices/{id}` | read-only; includes profile and training progress |
| `get_voice_upload_link` | creates a one-time page where the person uploads clips **in their browser** | Assistants must never upload someone's voice on their behalf; returns a URL to give the person. |
| `train_voice` | `POST /v1/voices/{id}/train` | only after the person uploaded and attested |
| `resing_song` | `POST /v1/voices/{id}/resing` | "change the singer of a song to my voice" |
| `sing_song` | `POST /v1/voices/{id}/songs` | "write and sing a song in my voice" |
| `speak_as_voice` | `POST /v1/voices/{id}/speech` | |
| `get_voice_job` | `GET /v1/jobs/{id}` | poll every ~20 s |

Voice creation, consent and clip upload are deliberately **not** exposed as MCP tools. A person attests and
uploads in a browser page (`get_voice_upload_link`), not an assistant acting for them.

Calls that can finish within ~70 s wait in-call and return the finished result. Otherwise they return the
job with `status: queued|running` and the assistant polls (Cloudflare cuts requests at ~100 s).

---

### 9. Limits, errors, privacy

#### 9.1 Limits (per account; admin can mark an account unlimited)

| Thing | Limit |
|---|---|
| Voices | 3 |
| Minimum to train a voice | **5 min** of usable singing (a warning below 10 min) |
| Clips per voice | 40, total ≤ 60 min, each 5 s – 10 min, ≤ 100 MB |
| Voice trainings | 3 per voice per day |
| Style model songs | 3–40 (≥ 8 min total), each 30 s – 6 min |
| Style trainings | 1 per voice per day |
| Re-sing / songs / convert | 12 per hour (shared with `generate_music`) |
| Voice speech | 30 per hour (shared with `generate_speech`) |
| Source length for re-sing | 6 min |
| Everything made or uploaded (clips, results, songs, speech, pictures, projects) | **90 days** after it last changed, then deleted — every object carries `deleted_on` / `days_left`; tell people to keep their own copies |
| Trained voice model + voice profile | **kept until the owner deletes the voice** (never expires) |

Over a limit → `429` with `Retry-After` (seconds).

#### 9.2 Errors

All errors are JSON: `{"error": "<plain English the app may show to the user>", "code": "<machine code>"}`.

| HTTP | `code` | When |
|---|---|---|
| 400 | `invalid_request` | Bad or missing field; `error` says which and how to fix it. |
| 400 | `not_enough_audio` | `train` before minimums; `error` says how many more minutes. |
| 400 | `bad_audio` | Unreadable, silent, or too short. |
| 401 | `unauthorized` | Missing/expired token, or account disabled/expired. |
| 404 | `not_found` | No such object **or not yours**. |
| 409 | `wrong_state` | E.g. deleting a clip while `training`; `error` names the state. |
| 413 | `too_large` | File over 100 MB. |
| 422 | `rejected_clip` | Clip refused (two voices, no voice found…). |
| 429 | `rate_limited` | See §9.1; `Retry-After` set. |
| 503 | `unavailable` | The voice engine is down; retry later. Jobs are never lost — they wait. |

A job that fails has `status: "failed"` and `error` in the same plain style, for example "the GPU stayed busy
for 45 minutes; please try again later".

#### 9.3 Consent and privacy (product rules — the backend enforces them)

- **Attestation:** creating a voice requires `consent.attest: true`. The app must show this statement and
  require a tick box (unticked by default):
  > "This is my own voice, or I have the explicit permission of the person whose voice it is. I won't use it
  > to impersonate anyone or to deceive. I can delete it at any time."
  The server stores the statement version, time, account and client IP with the voice.
- **Owner-only:** a voice and its style model are usable only by the account that created it — in the web app,
  `/v1`, and MCP. They are never listed or usable by other accounts. The admin can see and delete voices.
- **Retention:** clips and job results are deleted 90 days after they last changed; the trained model and its profile never expire. After the clips expire, the voice still works, but retraining needs new recordings.
- **Deletion:** `DELETE /v1/voices/{id}` removes clips, model files, the profile, the style model, training data
  and caches within 1 minute. Deleting the account deletes all of its voices.
- **No export:** model files (`.pth`, `.index`, adapters) are never downloadable through the API.
- **Disclosure:** the app should label voice outputs as AI-generated where it shares them.

---

### 10. Backend implementation notes

For the person building the server side. Everything here was checked against this box on 2026-10-25.

#### 10.1 Topology

```
app / MCP client ──HTTPS──► Cloudflare tunnel ──► web (FastAPI, :8120)  ── DB: sqlite /data/studio.db
                                                   │  app/gpuqueue.py  (one FIFO for all studio GPU work)
               ┌───────────────────┬───────────────┼──────────────────┬───────────────────────┐
               ▼                   ▼               ▼                  ▼                       ▼
        rvc  [new] :8098     music :8001       tts :8097         wis-api :8090        (shared RTX 4090)
        Ultimate RVC 0.6     ACE-Step 1.5      Qwen3-TTS +        pictures/videos
        separate/convert/    songs, LoKr       Whisper (CPU)      (own queue; the
        train                train/load                           studio waits for it)
```

- **`rvc` service:** compose service in `~/story-studio`, container `story-studio-rvc`, studio network only, no
  host port. It **reuses the existing image `rvc-docker-ultimate-rvc` and its venv read-only**
  (`~/Documents/RVC-Docker/venv:/app/venv:ro`). The user's own `ultimate-rvc` container on :8550 must not be
  touched. The 8.6 GB venv and the 4 GB of base models are mounted, not duplicated. Two package directories write at runtime, so they get writable copies mounted over them: `static_sox` (a lock file) and `ultimate_rvc/rvc/train/models/mute` (a spectrogram cache).
- Mounts (verified working as uid 1000):
  - `~/story-studio/rvc-data/models:/models` (writable: `rvc/voice_models`, `rvc/training`,
    `audio_separator` — a 178 MB copy)
  - `~/Documents/RVC-Docker/models/rvc/{embedders,predictors,pretraineds}` → `/models/rvc/…` **read-only**
  - `rvc-data/logs:/app/logs` (the package writes `/app/logs/ultimate_rvc.log` unconditionally)
  - `rvc-data/{audio,temp,cache,datasets}`
- Env: `URVC_MODELS_DIR=/models URVC_AUDIO_DIR=/data/audio URVC_TEMP_DIR=/data/temp
  URVC_CONFIG_DIR=/cache/config HOME=/cache XDG_CACHE_HOME=/cache NUMBA_CACHE_DIR=/cache/numba
  MPLCONFIGDIR=/cache/mpl`; working dir `/cache`; entrypoint `/app/venv/bin/python -m uvicorn server:app`.
- **Run every GPU operation in a child process** and exit it, so VRAM is fully returned between jobs. The
  trainer itself ends with `os._exit(0)`, so it must be a subprocess anyway.

#### 10.2 GPU queue rules (extend `app/gpuqueue.py`)

- Add kinds with `NEED_MB` (measure; starting values): `rvc_convert` 6000, `rvc_train` 10000,
  `style_train` 20000 (upstream says ~17 GB), `song` 14000 (the existing music value).
- A job starts only when WIS reports an empty queue, no studio video render is running, and free VRAM ≥ NEED.
  Already implemented for speech/music; reuse it.
- **Training is sliced:** each slice is one queue job of about 5 minutes; then the GPU is released and the next
  slice re-queues **behind** anything that arrived meanwhile. Never hold the GPU for a whole training run.
- An out-of-memory error → requeue (max 4), never fail someone else's job.
- Multi-stage generation jobs (`song` = ACE-Step then RVC) hold their place: stage 2 runs as the same queue
  job right after stage 1.

#### 10.3 Voice training pipeline (Ultimate RVC 0.6 core API)

```python
from ultimate_rvc.core.train.prepare import populate_dataset, preprocess_dataset
from ultimate_rvc.core.train.extract import extract_features
from ultimate_rvc.core.train.train   import run_training
```

1. **Clean each clip** on upload (CPU or a short GPU job):
   - separate with `UVR-MDX-NET-Voc_FT` (vocals) when music is detected;
   - dereverb with `Reverb_HQ_By_FoxJoy`;
   - drop silence;
   - reject when two voices are found (speaker-embedding clustering).
2. `populate_dataset(voice_id, cleaned_files)`, then `preprocess_dataset(voice_id, path, sample_rate=40k,
   filter_audio=True, split_method=AUTOMATIC, chunk_len=3.0, overlap_len=0.3)`.
3. `extract_features(voice_id, f0_method=RMVPE, embedder_model=CONTENTVEC, include_mutes=2)` — GPU, a few
   minutes.
4. **Sliced training:**
   - Call `run_training(voice_id, num_epochs=<slice end>, save_interval=<slice size>, batch_size=8,
     vocoder=HIFI_GAN, pretrained_type=DEFAULT, detect_overtraining=True, overtraining_threshold=50)`
     repeatedly, each in a fresh process.
   - The trainer resumes from `G_2333333.pth`/`D_2333333.pth` ("Resumed from epoch N").
   - It saves a checkpoint only when `epoch % save_interval == 0`, so **slice size must equal
     `save_interval`**.
   - Size the first slice at 10 epochs, time it, then pick each slice to last about 5 minutes.
   - Targets: `standard` 300 epochs, `high` 500, with overtraining detection allowed to stop early.
5. On completion, copy `<voice>_best.pth` + `added_*.index` to `voice_models/<voice_id>/` and **delete the G/D
   checkpoints** (~0.5 GB per voice). Keep the preprocessed dataset only until the next retrain decision
   (disk is tight).
6. Compute the **profile** (§5.6) from the cleaned singing clips:
   - **Pitch:** RMVPE f0, voiced frames only. Range = 5/25/50/75/95th percentiles.
   - **Vibrato:** take notes held at least 400 ms with a stable pitch; find the 4–8 Hz peak of
     detrended f0 (rate) and its depth in cents (extent).
   - **Breathiness:** a harmonic-to-noise ratio proxy.
   - **Brightness:** spectral centroid, normalised.
   - **Dynamics:** 10th–90th percentile of RMS in dB.
   - **`style_caption`:** a fixed template filled from these numbers.
   - **`reference_clip_id`:** the cleanest 20–40 s singing excerpt.
7. Render `preview_url`: the same 10-s melody sung through the voice, for a quick check.
8. **Classify singing vs speech** per clip: share of voiced frames on stable pitch plateaus, together with the
   fraction of f0 inside musical semitone bins. Thresholds to be tuned on real clips.

#### 10.4 Conversion pipeline

- **Re-sing:** `ultimate_rvc.core.generate.song_cover.run_pipeline(source=<local file>, model_name=voice_id,
  n_semitones=…, f0_method=RMVPE, index_rate=0.3, rms_mix_rate=1.0, protect_rate=0.33,
  embedder_model=CONTENTVEC, main_gain/inst_gain/backup_gain=…, room_size/wet/dry/damping from mix.reverb,
  output_format=MP3)`.
  - It separates the main vocal, backing vocals and instrumental (MDX Voc_FT + KARA_2), dereverbs,
    converts, and mixes.
  - Note: its `n_semitones` shifts the **music too**. Use `n_octaves` for octave moves, which shift only the
    vocal. For a non-octave `key` shift, shift the vocal only, or move the whole song, and say which one in
    the result.
- **Single vocal / speech:** `ultimate_rvc.core.generate.common.convert(audio_track, directory, model_name,
  n_octaves, n_semitones, f0_method=RMVPE, content_type=SPEECH|AUDIO)`.
- **Speech:** Qwen3-TTS (the `tts` service, a preset speaker of the voice's gender and range) → `convert`.
- **New song:** ACE-Step `custom` render. Caption = user style + `profile.style_caption`. The voice's
  reference clip goes in as `reference_audio`. Choose a key whose melody range fits `profile.range` →
  separate → `convert` the lead → remix. Follow the ACE-Step rules in §10.5.

#### 10.5 ACE-Step rules learned the hard way (all verified)

These apply to every ACE-Step call, including the existing music features:

- For source-audio tasks (cover, repaint, extract, lego, complete) the language model is skipped. **Caption
  and lyrics reach the model only from the request.** Empty lyrics on a sung source make it mumble.
- `audio_cover_strength` is the fraction of steps that look at the source. Use 1.0 for everything except
  cover; cover defaults to 0.5.
- Repaint needs `chunk_mask_mode=explicit`, or the whole song is regenerated. To extend a song, use repaint
  with the window past the end.
- Extract, lego and complete run only on the **XL base** model (50 steps, guidance 7, shift 3). Turbo runs
  8 steps at shift 3. The engine **silently falls back to turbo** if base isn't loaded: compare the result's
  `dit_model` with the requested model and fail on a mismatch.
- `track_classes` must be repeated form keys, not a JSON string.
- A style adapter: `POST /v1/lora/load {"lora_path": …, "adapter_name": voice_id}`, then
  `POST /v1/lora/scale`.
  - Only one adapter is active per engine, so songs that use different style models must be serialised.
    The queue already does this.
  - Unload after use.
- Host RAM is tight: with offload, the music engine holds about 34 GB when all its models are loaded, and it
  exits itself after 10 min idle. LoKr training will need the same care.

#### 10.6 Style model training (LoKr)

**Findings from reading ACE-Step @ ca1e85f (2026-10-25). These change the plan below:**

- **No resume.** LoKr training always starts at epoch 0, with a fresh optimizer. Slicing needs a patch
  that adds `resume_from` (load `lokr_weights.safetensors` + `training_state.pt`).
- **It runs inside the music server as a thread.** Nothing stops `/release_task` running during training,
  and that would move the decoder off the card mid-training. The studio queue must hold all music jobs
  (and WIS) for the whole run.
- **Training is never cleaned up.** The half-trained adapter stays on the live decoder, so the engine must
  be restarted after every run.
- **The idle watcher kills it.** `music/studio_entry.py` exits the engine after 10 idle minutes and doesn't
  count training as busy; it must be taught to.
- **Paths must sit under `/app`.** Mount a writable `./music-training:/app/training`.
- **Memory is unmeasured.** The trainer casts the whole XL decoder to fp32 (≈16–18 GB of weights alone),
  so it may not fit in 24 GB. Gradient checkpointing is always on; there is no fp8 option. A pilot
  measurement is in progress.
- **Turbo only.** Training and adapter loading work only on the primary model (xl-turbo); `/release_task`
  has no per-request adapter, so `/v1/lora/load` is engine-wide state.
- **Data handling.** Audio is truncated at 240 s, and lyrics are capped at 512 tokens.

Upstream's training API in the music container (`acestep/api/train_api_*`):

1. **Build the dataset:** the songs plus `{name}.lyrics.txt` holding the confirmed lyrics. Auto-label caption,
   BPM and key with `/v1/dataset/auto_label`, and keep the person's lyrics.
2. **Preprocess to tensors:** `/v1/dataset/preprocess_async`.
3. **Train:** `/v1/training/start_lokr` with `tensor_dir`, `train_epochs` (≈800 for 10–20 songs per upstream
   guidance; tune), `save_every_n_epochs`, `gradient_checkpointing=true` to stay well under 24 GB, and the
   default `lokr_linear_dim` 64 / alpha 128 / lr 0.03.
   - **Slice it like voice training**: stop after N epochs and resume from the last save. Confirm the
     resume behaviour before relying on it.
   - **Unconfirmed:** whether the training API can stop cleanly between epochs.
4. **Export** with `/v1/training/export` to `style_models/<id>/adapter.safetensors`, then delete the tensors
   and checkpoints.

#### 10.7 Data model (sqlite, new tables)

```
voices(id, user_id, name, status, consent_version, consent_at, consent_ip,
       epochs_done, epochs_target, slices_done, profile_json, style_model_id,
       last_error, created_at, updated_at)
voice_clips(id, voice_id, name, kind, duration_s, usable_s, status, checks_json,
            rejected_reason, path, created_at)
style_models(id, voice_id, status, epochs_done, epochs_target, adapter_path,
             last_error, created_at, updated_at)
style_songs(id, style_model_id, title, duration_s, lyrics, lyrics_source, status,
            language, bpm, key, caption, path, created_at)
voice_jobs(id, user_id, voice_id, kind, status, params_json, result_json, message,
           progress, stage, attempts, error, callback_url, idempotency_key,
           created_at, updated_at)
```

`voice_jobs` joins `gpuqueue.TABLES`, so queue positions are shared with speech and music.

#### 10.8 House rules for this codebase

- Put business rules in a module (`app/voices.py`) that both the `/v1` handlers and the MCP tools call, never
  in a handler. Otherwise one front door skips a rule.
- Test changes on a throwaway web container (`-p 127.0.0.1:8121:8120 --network story-studio_default`,
  then `docker network connect wis_default <name>`; `STUDIO_COOKIE_SECURE=0`, a scratch `/data` holding a
  `sqlite3 .backup` copy of the DB). Then run `docker compose up -d --build web`, but only when no
  project render is running, because the render worker runs inside the web process.
- Don't touch other services on the box. Containers are `restart: unless-stopped` and run as `user: 1000:1000`.

---

### 11. Acceptance tests

Run each against a voice trained from a **synthetic** singer (a voice generated by the song model, extracted
as a stem), never a real person without consent.

| # | Test | Pass when |
|---|---|---|
| 1 | Create a voice without `consent.attest` | `400 invalid_request` |
| 2 | Upload a 2-voice duet clip | `422 rejected_clip` |
| 3 | `train` with 5 min of singing | `400 not_enough_audio`, saying 5 more minutes are needed |
| 4 | Train with 12 min of singing | `ready`; training ran in ≥ 3 slices; a WIS picture job submitted mid-training finished without waiting for the training to end |
| 5 | Profile | `range.mid_hz` within 1 semitone of the f0 median measured independently on the dataset |
| 6 | Re-sing a male-sung 40 s song with `key:auto` into a female voice | Output length = source; the music stem correlates ≥ 0.95 with the original instrumental; the vocal's median f0 is within 2 semitones of the voice's `mid_hz`; speaker similarity to the voice > similarity to the original singer |
| 7 | `speech` | Whisper transcript of the output matches the text with WER < 10% |
| 8 | Another account calls `GET /v1/voices/{id}` | `404` |
| 9 | `DELETE` voice | All files gone from `rvc-data` within 1 min; jobs using it fail with "the voice was deleted" |
| 10 | Style model on 10 synthetic songs, then `songs` with `style_strength` 0 vs 0.8 | 0.8 is measurably closer in vibrato rate/extent and phrase timing to the training songs |
| 11 | Kill the web container mid-slice | On restart the job resumes from the last saved epoch; nothing is lost |
| 12 | Disk | Steady-state disk per trained voice ≤ 150 MB (model + index + profile + kept clips excluded) |

---

### 12. Open questions

1. ~~Clip retention~~ **Decided:** clips are deleted 90 days after upload, like everything else; the trained
   model and profile are kept until the voice is deleted.
2. **Shift on re-sing:** for a non-octave key shift, move only the vocal (it may clash with the music)
   or the whole song (the music changes key)? Proposed: an octave move only by default; a non-octave
   shift moves the whole song and is opt-in.
3. **LoKr slicing:** **answered: it can't resume** (§10.6). Choose between patching upstream for resume and
   an exclusive overnight window, once the pilot has measured GPU memory and time.
4. **Disk:** 844 GB free after the 2026-10-25 cleanup. A trained voice takes about 120 MB, and its cleaned
   clips about 75 MB until they expire.
