"""How outside agents should drive Story Studio -- ONE source for every place they read it.

2026-12-05, the owner: "can we expose a skill md kind of thing so the agents (external like
claude and chatgpt) know how to call our tools?" Evidence that it was needed:
  * the MCP `instructions` were 7,616 characters and claude.ai kept ~4,195 of them; "never copy a
    production" sat at character 2,377 and the whole use_case list after the cut;
  * Codex copied a person's production twice instead of fixing it; ChatGPT made three
    Panchatantra episodes without characters (consistency by prompt alone); looks were approved
    three minutes after being drawn.

So the same text is served four ways, and changes are made HERE only:
  SHORT        -> the MCP `instructions` (kept under ~2,000 characters: clients truncate);
  get_guide    -> the MCP tool that returns any section (topic=...);
  /skills/story-studio/SKILL.md (+ /.well-known/agent-skills/index.json) -> Agent Skills format;
  /llms.txt    -> the plain-text map for crawlers and coding agents.
"""
from __future__ import annotations

import hashlib

NAME = "story-studio"
DESCRIPTION = ("Make films, episodes, podcasts and cuts of your own footage with Story Studio's MCP "
               "tools (characters, scenes, pictures, voices, music, rendering). Use whenever a "
               "person asks to create or fix a video, episode, podcast, song or voice in Story Studio.")

# The MCP `instructions`. Hard rules first: a client that keeps only the first 1,000 characters
# still gets all of them. Everything else is one get_guide call away.
SHORT = """Story Studio makes films, episodes, podcasts and cuts of a person's own footage on one GPU.

HARD RULES
1. Fix a production IN PLACE. If a project has in_editor true, change it there; never copy it \
into a new project (create_project refuses near-duplicates and returns the existing one).
2. Pictures: if you can generate images, draw characters, places and scene pictures with YOUR \
image tool; the studio turns them into video. If you can't, use the studio's: generate_image, \
or draw_characters / draw_scene_pictures. A character or place = ONE reference sheet -> \
add_character_sheet (get_guide("characters")). Scenes first (set_scenes), then each scene's \
picture (use_picture).
3. Characters before scenes; choose_looks only after the person approves (person_chose=true).
4. Sound: lines go in with set_lines, voiced in each character's own voice. Most video models \
are silent (get_guide("sound")). No add_file soundtracks in editor productions.
5. Before rendering: review_scenes (one contact sheet), then ONE revise_scenes call. Long jobs return at once. Poll: renders get_status every 20-30 s; podcasts get_podcast every \
1-2 min; pictures/speech/music get_* . Don't start a render while one is running.
6. Links: give only editor_url / video_url / *_url values a tool returned, copied exactly.
7. Ask the person ONE short round of questions at most, then start.

RECIPES (call get_guide(topic) for the full steps before starting one):
- characters and places from one picture: get_guide("characters")
- voices, lines, music, which models make sound: get_guide("sound")
- episode/film/short: get_guide("episode")
- podcast, debate, interview: make_podcast -> get_guide("podcast")
- video from their own clips/photos: get_guide("footage")
- single pictures, speech, songs, personal voices: get_guide("media")
- scene use cases (talking, lip-sync, motion copy, recast): get_guide("use_cases")

Everything is deleted 90 days after it last changed; tell people to download what they keep."""

SECTIONS: dict[str, tuple[str, str]] = {
    "characters": ("Characters and places from one picture", """\
PREFERRED: you draw, the studio animates. Make each character's look with YOUR OWN image tool as
ONE reference sheet, then hand it over with add_character_sheet(project_id, file, name).
NO IMAGE TOOL (e.g. you can't generate pictures)? Fall back to the studio, in either way:
  a) generate_image(prompt = the sheet described below, orientation=landscape) -> wait for it
     (get_image) -> add_character_sheet(project_id, image_id=..., name); or
  b) set_characters (description, voice brief, goes_with) -> draw_characters: the studio draws the
     main picture and its turnaround views itself.
Either way the result is the same kind of asset.
What a good character sheet looks like: one wide picture, plain light background, the SAME
character shown 4-5 times side by side -- front (full body), three-quarter, side profile, back --
plus a head-and-shoulders face close-up; same outfit, same lighting, no props blocking the body,
labels optional. For a place: the clearest main view plus wide, reverse (looking the other way),
detail and aerial views of the SAME place, in a grid or a row.
What the studio does with it: cuts the sheet into its views (any layout: row, grid, column), its
own vision model (qwen4) says which crop is which view, writes a drawing-ready description and,
for a character, a voice brief; the front (or main) view becomes the asset's main picture and the
others its own views, which are never redrawn. Every scene picture and video of that character is
made from these views, so the character stays the same person.
One plain picture also works (a portrait or a single full-body shot): the studio draws the other
views from it. A real person's photo: same tool; the studio keeps their face.
Same name again replaces the look. kind: character | location | prop (left out = decided from the
picture). Ages: one sheet per age stage, each its own name ("Rama (child)", "Rama (adult)").
Approval: the person must see and approve each look; pass person_chose=true only when they did,
otherwise call choose_looks(person_chose=true) after they approve."""),

    "sound": ("Voices, lines, music -- and which video models make sound", """\
HOW A CHARACTER GETS A VOICE: every character has ONE voice, used for all their lines:
- designed (default): from the character's voice brief (add_character_sheet `voice`, or
  set_characters `voice`); made automatically before their first line. design_voice redesigns it;
  expressive=true keeps the voice but makes it livelier.
- preset: set_characters speaker = one of the nine Qwen speakers (or the Burmese/Hindi ones).
- clone: a voice sample (the person's own trained voice, or a clip).
A narrator is a character of kind voice (set_characters kind=voice): one unseen narrator = one voice.
Burmese lines need a Burmese voice (Thiri, Nandar, Kyaw, U_Ba or a designed Burmese voice); Hindi
uses Meera, Anaya, Arjun, Vikram or a designed voice.
LINES: set_lines([{scene, speaker, text, delivery}]) puts each line under its scene on the
editor's dialogue track and voices it in the speaker's voice. The person can retake or edit lines in
the editor; mixing (levels, ducking, music) happens at export, never by re-rendering video.
MUSIC: generate_music, then the person places it on the music track in the editor (or the studio's
assistant does). Footage cuts choose music in make_cut.
WHICH VIDEO MODELS MAKE SOUND (use_case per scene):
- animate (MiniMax H3, picture -> video): SILENT. Sound comes only from lines and music.
- perform (H3 with references): makes its own sound, guided by the audio under the scene;
  not exact lip-sync.
- longtalk / talk2 (InfiniteTalk) and lip-sync: the mouth follows the voiced line under the scene;
  the sound IS that line. Voice the line first (set_lines), then render.
- motion (Wan Animate: copy a video's movement): SILENT.
- recast / restyle (Viggle): keep the source video's own sound.
- single clips (no scenes, up to ~15 s): generate their own sound from the prompt.
- the person's own footage: keeps its sound when they ask; talk in it ducks the music.
So: a silent scene with dialogue = animate + a line over it; a scene where we SEE someone speak =
longtalk/talk2 with the line under it."""),

    "episode": ("Make a film, episode or short (storyboard)", """\
1. Look first: list_projects / my_library. If the person means an existing production, work IN it.
   Reuse Library characters the person names (my_library) instead of inventing new ones.
2. create_project(mode="storyboard", format=film|episode|short|explainer|music|free, aspect,
   story, answers). Follow the returned format_basics. It opens in the editor (editor_url).
3. Cast: for each recurring person/creature and each important place, draw ONE reference sheet
   with your own image tool and pass it to add_character_sheet (get_guide("characters")). No image
   tool? Use the studio's: generate_image the sheet, then add_character_sheet(image_id=...), or
   set_characters + draw_characters. A character seen at several ages gets a SEPARATE character
   per age stage.
4. SHOW the person the looks and wait for their choice; then choose_looks(person_chose=true).
   Nothing is drawn, voiced or rendered with a character before their look is chosen.
5. set_scenes FIRST -- it creates the scenes; no pictures are needed yet. One entry per scene,
   numbered 1..n: prompt (what happens and how the CAMERA moves), characters (names), wear where
   an outfit changes, use_case when it is not plain animation (get_guide("use_cases")). Call it
   again any time to change scenes; numbers past the end add new scenes.
6. Scene pictures, one per scene: if you can generate images, draw each with your own tool,
   keeping the cast's looks, and set it with use_picture(scene=n, file=...). No image tool? Let
   the studio draw them: draw_scene_pictures (from each scene's prompt and characters; keeps each
   character the same person), or generate_image + use_picture(scene=n, image_id=...). Fix one
   part with edit_picture.
7. REVIEW before any video: review_scenes gives ONE contact sheet + the studio's own verdicts
   (it has already checked and fixed what it could). Critique it yourself -- the story moment,
   the characters' approved looks, the film's style, continuity between scenes -- and send ALL
   fixes in ONE revise_scenes call; review again. Never get_image scene by scene.
8. Lines: set_lines(scene, speaker, text, delivery) -- see get_guide("sound"). Then render_video;
   re-render only changed scenes with render_video(scenes=[2, 5]).
9. Poll get_status every 20-30 s until succeeded; give the person video_url and editor_url."""),

    "podcast": ("Make a podcast, debate or interview", """\
1. If the person gave only a broad subject, ask ONE round: their angle or question, length,
   language. Never more.
2. make_podcast(topic in the person's own words + their angle). Leave hosts and lenses out unless
   the person named them (then reuse those Library characters); the showrunner picks format, central
   question, tone and two hosts.
3. Poll get_podcast every 1-2 minutes. It researches the web, fact-checks, writes the script and
   builds an editor production with InfiniteTalk talking shots. Do NOT lay out scenes yourself while
   it is researching or writing -- wait for the finished script.
4. When done, give the person editor_url. Stop on request with cancel_podcast; retry_podcast after a
   failure; recast_podcast_hosts to change hosts.
A fixed-camera podcast draws the two-shot master once and cuts each host's close-up from it."""),

    "footage": ("Cut a video from the person's own clips and photos", """\
1. Files in: add_footage(public URLs), or send the person to the editor's Footage tab (editor_url,
   files up to 2 GB). The studio watches them.
2. footage: what it found, the suggested kind, look, length and shape.
3. Ask ONE short round: the kind's answers -- montage (moments cut to music); product (name, up to 3
   features, offer, cta, where); recipe (dish, style quick|talk, the recipe); travel (title, talk) --
   and music: their song / write one / keep the last cut's song / none.
4. make_cut(kind, answers, music). Offer footage_library when earlier footage or songs fit; reuse
   only what the person picks. Never invent product claims or prices.
5. Fix one shot with swap_footage (moment, caption, speed). Restyle the finished cut without
   re-cutting with list_templates + set_cut_look; design_template writes a new one from a vibe."""),

    "media": ("Pictures, speech, songs and personal voices", """\
PICTURES generate_image: from a prompt, or up to 4 sources + a prompt saying what to change.
model: leave it out -- MiniMax H3-Image does text, edits and up to 8 sources (<Picture 1>...), keeping
a person's identity (edit from the original, not a previous result). nemotron-image for crowded,
many-subject scenes (no source pictures; the studio's own planner already sends busy scene pictures
to it). Qwen-Image only when the person explicitly asks for Qwen. Usually
finishes in the call; else get_image. Use one in a video with add_file(image_id). Draw in the
project's orientation.
SPEECH generate_speech (Qwen3-TTS): nine preset speakers, optional instruct ("calm and slow"), or a
clone of a supplied clip. Sanskrit ślokas can be CHANTED (language=Sanskrit). Burmese is spoken by
VoxCPM2 (Thiri, Nandar, Kyaw, U_Ba or a clone; detected automatically). Hindi: native VoxCPM2 voices
(Meera default, Anaya, Arjun, Vikram) or the Qwen voices. Poll get_speech; give audio_url.
SONGS generate_music (ACE-Step 1.5): a one-sentence description (lyrics written for you) or your own
lyrics with [Verse]/[Chorus] and a style, optional reference track; also cover, repaint, stem,
add a layer, extend, accompany. THEIR OWN SINGING -> task my_voice: tunes their real voice and plays a
band round it, three takes to choose from (band_style auto/indian/filmi; style = mood, instruments). Described songs get their words from the studio's own writer,
checked family-safe and on the subject before singing. Karaoke (the song without its singer):
task extract + track instrumental. Queued behind pictures/videos; poll get_music.
PERSONAL VOICES: the person trains their own voice in the browser (get_voice_upload_link); then
resing_song, sing_song, speak_as_voice; poll get_voice_job. Voices are private and kept until
deleted. Files: a picture in the chat -> add_file; a local file reachable from a shell ->
get_upload_link; public URLs -> add_media.
ONE SHORT VIDEO: make_video in one call -> poll get_status. From words alone (the studio draws the
starting picture first, ~20 s), from a picture (`file`/`base64`/`image_id`), or by restyling the
person's own video (a video file up to 95 MB; prompt = the new look; action and sound kept, first
14 s). The long way, for control: create_project(mode single) -> add_file -> render_video, or for a
video create_project(mode storyboard, format free) -> add_file(video, `change`) -> render_video.
Editor productions: get_status mixes the sound in after the render ("mixing the sound into the
film") before it gives video_url."""),

    "use_cases": ("Scene use cases (set_scenes use_case)", """\
animate  (default) the picture comes to life (MiniMax H3). SILENT. Many people prefer perform.
perform  references guide the motion (picture + reference pictures). Makes its own sound.
longtalk a person talks or sings up to 60 s (InfiniteTalk), mouth following the line under the
         scene (set_lines, or set_scene_voice with a finished clip).
talk2    two people in the picture talk, speaker 1 then 2; a line/voice each.
motion   the person copies a video's movements exactly (Wan Animate 2; set_scene_video). SILENT.
recast   the person in the scene picture replaces someone in a video, keeping its motion, place
         and sound (Viggle Remake; opts.who).
restyle  change a video's look, keeping its sound (opts.change). A video file given to add_file
         with `change` becomes a new restyle scene by itself.
Keep the camera medium or wide unless a close-up is asked for. See get_guide("sound")."""),

    "editor": ("The editor and fixing productions", """\
Every storyboard opens in the editor at editor_url: scenes, shots, characters, voices, music, the
mix and the studio's own assistant. A project with in_editor true IS the person's production: make
every fix in it (set_scenes, set_characters, edit_picture, render_video(scenes=[...])). Never copy it
into a new project -- that leaves the person several half-versions and none in their editor.
storyboard = WITH scenes (one picture per scene, animated, joined). single = WITHOUT scenes (one clip
up to ~15 s from the story, up to 9 reference pictures called <Picture 1>..., generated sound);
update_project switches. update_project(upscale="refine"|"latent") doubles the size (~2.5x time).
Rendering is ~2 min per 5 s of video, one project at a time."""),
}

TOPICS = tuple(SECTIONS)


def guide(topic: str = "") -> dict:
    """What get_guide returns: one section, or the table of contents."""
    topic = (topic or "").strip().lower().replace("-", "_")
    if topic in SECTIONS:
        title, body = SECTIONS[topic]
        return {"topic": topic, "title": title, "guide": body,
                "other_topics": [t for t in TOPICS if t != topic]}
    return {"rules": SHORT, "topics": {t: SECTIONS[t][0] for t in TOPICS},
            "note": "call get_guide(topic) for the steps of one recipe"}


def skill_md(base: str) -> str:
    """The Agent Skills SKILL.md (frontmatter + body) for clients that install skills."""
    parts = [f"---\nname: {NAME}\ndescription: {DESCRIPTION}\n---\n",
             "# Story Studio\n",
             f"Story Studio's tools come from its MCP server at `{base}/mcp` (sign in when asked). "
             "This skill says how to use them well.\n",
             "## Hard rules\n", SHORT.split("HARD RULES", 1)[1].split("RECIPES")[0].strip(), "\n"]
    for t in TOPICS:
        title, body = SECTIONS[t]
        parts += [f"\n## {title}\n", body, "\n"]
    parts.append("\nEverything is deleted 90 days after it last changed; tell people to download "
                 "what they want to keep.\n")
    return "\n".join(parts)


def llms_txt(base: str) -> str:
    return "\n".join([
        "# Story Studio", "",
        "> " + DESCRIPTION, "",
        f"- MCP server: {base}/mcp (OAuth sign-in; ChatGPT and Claude connectors)",
        f"- Agent skills: {base}/.well-known/agent-skills/index.json (the general guide is "
        f"{base}/.well-known/agent-skills/{NAME}/SKILL.md; one skill per job beside it)",
        f"- Connect instructions: {base}/install",
        f"- API reference: {base}/dev", "",
        "## Rules for agents", "", SHORT, ""])
