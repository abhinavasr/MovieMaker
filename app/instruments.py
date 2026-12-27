"""The instruments a person can put behind their own voice (music task my_voice).

Each is one ACE-Step "lego" layer: a track family the model knows, plus wording that makes it
play that instrument. The wording matters more than the family -- "sitar, plucked melody" came out
as a guitar, "solo sitar, ... jawari strings, meend" as a sitar (2026-12-26, judged by CLAP on a
real recording). `hears` is what CLAP is asked to recognise when the best take is chosen.

role: bed (chords, drone) is laid first, then rhythm, then melody; the later players hear the first
bed. base_db is the level against the voice.
"""
from __future__ import annotations

ROLES = {"bed": 0, "rhythm": 1, "melody": 2}


def _i(label, group, track, role, base_db, prompt, hears):
    return {"label": label, "group": group, "track": track, "role": role, "base_db": base_db,
            "prompt": prompt, "hears": hears}


IN, WE = "Indian", "Western"
INSTRUMENTS = {
    "tabla": _i("Tabla", IN, "percussion", "rhythm", -8, "tabla solo, Indian hand drums, deep bayan and ringing dayan strokes, keherwa", "tabla"),
    "mridangam": _i("Mridangam", IN, "percussion", "rhythm", -8, "mridangam solo, Carnatic double-headed drum, crisp finger strokes, adi tala", "mridangam"),
    "dholak": _i("Dholak", IN, "percussion", "rhythm", -8, "dholak solo, Indian folk hand drum, lively bouncing groove", "dholak"),
    "dhol": _i("Dhol", IN, "percussion", "rhythm", -8, "dhol solo, loud Punjabi bhangra barrel drum played with sticks", "dhol drum"),
    "manjira": _i("Manjira", IN, "percussion", "rhythm", -15, "manjira solo, small Indian hand cymbals, bright bhajan pulse", "small hand cymbals"),
    "harmonium": _i("Harmonium", IN, "keyboard", "bed", -10, "solo harmonium, Indian reed organ, sustained chords", "harmonium"),
    "tanpura": _i("Tanpura", IN, "strings", "bed", -13, "solo tanpura, continuous Indian drone, shimmering buzzing open strings, Sa and Pa, no melody", "tanpura drone"),
    "santoor": _i("Santoor", IN, "strings", "melody", -10, "solo santoor, Indian hammered dulcimer, shimmering ringing struck strings", "santoor"),
    "sitar": _i("Sitar", IN, "strings", "melody", -9, "solo sitar, Indian classical, twangy buzzing jawari strings, meend, sympathetic strings", "sitar"),
    "sarod": _i("Sarod", IN, "strings", "melody", -9, "solo sarod, Indian classical fretless lute, deep metallic plucked strings, long slides", "sarod"),
    "veena": _i("Veena", IN, "strings", "melody", -9, "solo Saraswati veena, Carnatic plucked lute, round deep notes with gamaka", "veena"),
    "sarangi": _i("Sarangi", IN, "strings", "melody", -10, "solo sarangi, bowed Indian string instrument, weeping vocal-like melody", "sarangi"),
    "carnatic_violin": _i("Carnatic violin", IN, "strings", "melody", -10, "solo Carnatic violin, South Indian style, sliding gamaka ornaments", "violin"),
    "bansuri": _i("Bansuri", IN, "woodwinds", "melody", -10, "solo bansuri, Indian bamboo flute, breathy, slow gliding notes", "bansuri bamboo flute"),
    "shehnai": _i("Shehnai", IN, "woodwinds", "melody", -13, "solo shehnai, Indian wedding oboe, bright reedy ceremonial melody", "shehnai"),
    "acoustic_guitar": _i("Acoustic guitar", WE, "guitar", "bed", -8, "solo fingerpicked acoustic guitar, warm steel strings, gentle chords", "acoustic guitar"),
    "piano": _i("Piano", WE, "keyboard", "bed", -9, "solo soft piano chords, felt piano", "piano"),
    "strings": _i("String section", WE, "strings", "bed", -12, "lush violin section, long legato notes", "violin strings"),
    "synth_pad": _i("Soft synth pad", WE, "synth", "bed", -13, "warm analog synth pad, slow evolving chords", "synthesizer"),
    "bass": _i("Bass", WE, "bass", "rhythm", -9, "solo electric bass guitar, round warm low notes, simple line", "bass guitar"),
    "drums": _i("Drum kit", WE, "drums", "rhythm", -9, "soft drum kit, kick, snare and hi-hat, steady ballad groove", "drum kit"),
    "lofi_beat": _i("Lo-fi beat", WE, "drums", "rhythm", -9, "lo-fi hip hop drum beat, dusty kick and snare, laid back", "hip hop beat"),
    "electric_guitar": _i("Electric guitar", WE, "guitar", "melody", -12, "clean electric guitar, chorus and reverb, sparse melodic lines", "electric guitar"),
    "flute": _i("Flute", WE, "woodwinds", "melody", -11, "solo concert flute, airy lyrical phrases", "flute"),
    "cello": _i("Cello", WE, "strings", "melody", -11, "solo cello, rich bowed long notes, expressive", "cello"),
    "saxophone": _i("Saxophone", WE, "woodwinds", "melody", -12, "solo tenor saxophone, smooth breathy phrases", "saxophone"),
}
MAX_PICKED = 5

# One tap fills in a set; every one of these stays editable.
