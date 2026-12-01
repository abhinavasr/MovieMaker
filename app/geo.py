"""Where and when a photo or video was taken, from its own metadata -- offline.

Travel and recipe cuts put the footage in the order it was shot and name the places on screen
("Day 2 · Kyoto"). Phones write the capture time and, when location is on, GPS into the file;
exiftool reads both from JPEG, HEIC, MOV and MP4 alike.

Place names come from GeoNames' cities1000 table (CC BY 4.0, https://www.geonames.org), baked
into the image as app/data/geo-cities.tsv.gz -- the person's locations never leave the box (the
user's choice, 2026-12-01: offline, city level). The same row gives the place's time zone, which
turns a phone clock that stayed on home time (or a UTC-only video timestamp) into local time.
"""
from __future__ import annotations

import gzip
import json
import logging
import math
import re
import subprocess
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

log = logging.getLogger("studio.geo")

TABLE = Path(__file__).parent / "data" / "geo-cities.tsv.gz"
_rows: list[tuple] | None = None
_grid: dict[tuple[int, int], list[int]] = {}
_lock = threading.Lock()


def _load() -> list[tuple]:
    global _rows
    with _lock:
        if _rows is None:
            rows = []
            with gzip.open(TABLE, "rt", encoding="utf8") as f:
                for line in f:
                    p = line.rstrip("\n").split("\t")
                    if len(p) < 8:
                        continue
                    lat, lon = float(p[3]), float(p[4])
                    rows.append((p[0], p[1], p[2], lat, lon, int(p[5] or 0), p[6], p[7]))
                    _grid.setdefault((int(math.floor(lat)), int(math.floor(lon))), []).append(len(rows) - 1)
            _rows = rows
            log.info("geo: %d places loaded", len(rows))
    return _rows


def _km(a_lat, a_lon, b_lat, b_lon) -> float:
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dp, dl = p2 - p1, math.radians(b_lon - a_lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(min(1.0, math.sqrt(h)))


def place(lat: float, lon: float) -> dict | None:
    """The town or city a point is in or next to: {name, region, country, tz, km}.

    The nearest place wins, except that a much bigger one close by is preferred (a photo taken
    in a suburb of 3,000 people inside Paris should read "Paris")."""
    rows = _load()
    cands = []
    for r in range(1, 4):
        cands = [i for dy in range(-r, r + 1) for dx in range(-r, r + 1)
                 for i in _grid.get((int(math.floor(lat)) + dy, int(math.floor(lon)) + dx), [])]
        if cands:
            break
    if not cands:
        return None
    # Sections of a city ("Ward 5", PPLX) and historical places (PPLH, PPLQ) are not what
    # anyone calls where they were; use them only when nothing else is near.
    real = [i for i in cands if rows[i][7] not in ("PPLX", "PPLH", "PPLQ", "PPLW")] or cands
    scored = []
    for i in real:
        name, region, country, la, lo, pop, tz, code = rows[i]
        d = _km(lat, lon, la, lo)
        scored.append((d, pop, i))
    scored.sort()
    near_d, _, near_i = scored[0]
    best_i = near_i
    for d, pop, i in scored[:60]:
        # A big city close by is what people call the place: a ward ("Kamigyō-ku", 80k, 2 km
        # from Kyoto), an arrondissement ("Paris 19 Buttes-Chaumont") or a suburb ("Algés",
        # 7 km from Lisbon) reads as the city (2026-12-01 travel test: eight "places" for a
        # trip to three cities). Further out, only a much bigger city wins.
        limit = 12.0 if pop >= 300000 else max(6.0, near_d * 2.5)
        if d <= limit and pop >= 10 * max(1, rows[best_i][5]) and pop >= 50000:
            best_i = i
    name, region, country, la, lo, pop, tz, code = rows[best_i]
    return {"name": name, "region": region, "country": country, "tz": tz,
            "km": round(_km(lat, lon, la, lo), 1)}


# --------------------------------------------------------------------------- metadata

_TIME_KEYS = ("SubSecDateTimeOriginal", "DateTimeOriginal", "CreationDate", "SubSecCreateDate",
              "CreateDate", "MediaCreateDate", "TrackCreateDate")


def _parse_time(v: str) -> tuple[datetime | None, bool]:
    """exiftool time -> (datetime, has_offset). '2026:11:02 18:04:11.123+05:30'."""
    v = str(v).strip()
    if not v or v.startswith("0000"):
        return None, False
    m = re.match(r"(\d{4}):(\d{2}):(\d{2})[ T](\d{2}):(\d{2}):(\d{2})(\.\d+)?\s*(Z|[+-]\d{2}:?\d{2})?", v)
    if not m:
        return None, False
    y, mo, d, h, mi, s = (int(m.group(i)) for i in range(1, 7))
    try:
        dt = datetime(y, mo, d, h, mi, s, int(float(m.group(7) or 0) * 1e6))
    except ValueError:
        return None, False
    off = m.group(8)
    if off:
        if off == "Z":
            return dt.replace(tzinfo=timezone.utc), True
        sign = 1 if off[0] == "+" else -1
        hh, mm = int(off[1:3]), int(off[-2:])
        return dt.replace(tzinfo=timezone(sign * timedelta(hours=hh, minutes=mm))), True
    return dt, False


def read(path: str, kind: str) -> dict:
    """{taken: ISO local time, taken_utc, tz, gps: [lat, lon], place: {...}} -- whatever is known.

    Videos: QuickTime CreateDate is UTC by the spec (phones follow it); Apple's CreationDate and
    Android's own tags carry an offset. Photos: DateTimeOriginal is LOCAL wall time with an
    optional OffsetTimeOriginal. When only one kind is known, the GPS place's time zone fills in
    the other."""
    try:
        out = subprocess.run(["exiftool", "-j", "-n", "-api", "QuickTimeUTC=1", "-G0",
                              "-time:all", "-gps:all", "-OffsetTimeOriginal", "-OffsetTime",
                              "-Keys:GPSCoordinates", "-UserData:GPSCoordinates",
                              "-QuickTime:GPSCoordinates", "-Composite:GPSLatitude",
                              "-Composite:GPSLongitude", path],
                             capture_output=True, timeout=60)
        tags = (json.loads(out.stdout or b"[]") or [{}])[0]
    except Exception as exc:                                   # noqa: BLE001
        log.info("exiftool failed on %s: %s", path, exc)
        return {}
    flat = {k.split(":", 1)[-1]: v for k, v in tags.items()}
    res: dict = {}
    # GPS
    lat, lon = flat.get("GPSLatitude"), flat.get("GPSLongitude")
    if (lat is None or lon is None) and flat.get("GPSCoordinates"):
        bits = re.findall(r"-?\d+(?:\.\d+)?", str(flat["GPSCoordinates"]))
        if len(bits) >= 2:
            lat, lon = bits[0], bits[1]
    try:
        lat, lon = float(lat), float(lon)
        if abs(lat) <= 90 and abs(lon) <= 180 and not (lat == 0 and lon == 0):
            res["gps"] = [round(lat, 5), round(lon, 5)]
            p = place(lat, lon)
            if p:
                res["place"] = p
    except (TypeError, ValueError):
        pass
    tzname = (res.get("place") or {}).get("tz")
    zone = None
    if tzname:
        try:
            zone = ZoneInfo(tzname)
        except Exception:                                      # noqa: BLE001
            zone = None
    # Time
    best = None
    for k in _TIME_KEYS:
        if k in flat:
            dt, has_off = _parse_time(flat[k])
            if dt is None:
                continue
            if not has_off and kind == "photo":
                off = flat.get("OffsetTimeOriginal") or flat.get("OffsetTime")
                if off:
                    dt2, ok = _parse_time(f"{flat[k]}{off}")
                    if ok:
                        dt, has_off = dt2, True
            if not has_off and kind == "video" and k in ("CreateDate", "MediaCreateDate", "TrackCreateDate"):
                # QuickTimeUTC=1 already made these UTC-aware when exiftool knew; a bare value
                # from a QuickTime atom is UTC by the spec.
                dt, has_off = dt.replace(tzinfo=timezone.utc), True
            if has_off:
                best = (dt, has_off, k)      # an absolute time beats any wall-clock one
                break
            if best is None:
                best = (dt, has_off, k)
    if best:
        dt, has_off, key = best
        if has_off:
            utc = dt.astimezone(timezone.utc)
            local = utc.astimezone(zone) if zone else dt
        else:
            # Wall time with no offset: local where it was taken, if we know where.
            local = dt.replace(tzinfo=zone) if zone else dt
            utc = local.astimezone(timezone.utc) if zone else None
        res["taken"] = local.replace(tzinfo=None).isoformat(timespec="seconds")
        if utc is not None:
            res["taken_utc"] = utc.replace(tzinfo=None).isoformat(timespec="seconds")
        res["taken_from"] = key
        if zone:
            res["tz"] = tzname
    return res


def label(p: dict | None) -> str:
    """'Kyoto' or 'Kyoto, Japan' -- short enough for a title card."""
    if not p:
        return ""
    return p["name"]
