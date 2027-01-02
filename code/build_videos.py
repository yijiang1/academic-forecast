#!/usr/bin/env python3
"""Fill the video lists on videos.html and sources.html from code/data/videos.csv.

Usage, from the repository root:
    python3 code/build_videos.py          rewrite the lists
    python3 code/build_videos.py --check  report problems, or lists that are out of date; change nothing

Each row is one approved video. In the "check" column, [r19] becomes a citation
of source 19, and links to this site's own pages are allowed. Needs only the Python standard library.
"""
import csv
import datetime
import html
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "code" / "data" / "videos.csv"
KINDS = {"Reporting", "Expert panel", "First-hand view"}
STATUS = {"Confirmed": "pill lo", "Not confirmed": "pill mid", "Opinion": "pill"}
URL = re.compile(r"https://www\.youtube\.com/watch\?v=[\w-]{11}")
FILLED = ("title", "channel", "length", "page", "page_title", "note", "check", "basis")


def day(iso):
    d = datetime.date.fromisoformat(iso)
    return f"{d.day} {d:%b %Y}"


def cite(ref):
    label = ref[1:] if ref.startswith("r") else ref.upper()
    return f'<sup class="ref"><a href="sources.html#{ref}">{label}</a></sup>'


def problems(rows, sources):
    out, seen = [], set()
    for r in rows:
        who = r["id"]
        if not re.fullmatch(r"v\d+", who) or who in seen:
            out.append(f"{who}: ids must be v1, v2, ... and used once")
        seen.add(who)
        if not URL.fullmatch(r["url"]):
            out.append(f"{who}: the link is not a plain YouTube watch link")
        if r["kind"] not in KINDS:
            out.append(f"{who}: unknown kind {r['kind']!r}")
        if r["status"] not in STATUS:
            out.append(f"{who}: unknown status {r['status']!r}")
        for field in FILLED:
            if not r[field].strip():
                out.append(f"{who}: {field} is empty")
        for field in ("uploaded", "checked"):
            try:
                day(r[field])
            except ValueError:
                out.append(f"{who}: {field} must look like 2026-12-26")
        if not (ROOT / r["page"].split("#")[0]).is_file():
            out.append(f"{who}: no page {r['page']}")
        plain = re.sub(r'<a href="[a-z-]+\.html(#[\w-]+)?">|</a>', "", r["check"])
        if "<" in plain or ">" in plain:
            out.append(f"{who}: check may hold links to this site's pages and no other HTML")
        cited = re.findall(r"\[(r\d+)\]", r["check"])
        for ref in cited:
            if f'id="{ref}"' not in sources:
                out.append(f"{who}: source {ref} is not on sources.html")
        if r["status"] == "Confirmed" and not cited:
            out.append(f"{who}: a confirmed video must cite the source that confirms it")
    return out


def item(r):
    esc = {k: html.escape(v) for k, v in r.items()}
    check = re.sub(r"\[(r\d+)\]", lambda m: cite(m.group(1)), r["check"])
    return f"""  <li id="{r['id']}"><div class="tl-when">{day(r['uploaded'])}</div><div class="tl-body">
    <p><a href="{esc['url']}" target="_blank" rel="noopener"><strong>{esc['title']}</strong></a>{cite(r['id'])}</p>
    <p>{esc['note']}</p>
    <p><strong>Our check:</strong> {check}</p>
    <div class="tl-meta"><span class="{STATUS[r['status']]}">{r['status']}</span><span><b>{esc['channel']}</b></span><span>{esc['kind']}, {esc['length']}</span><span>Fits <a href="{esc['page']}">{esc['page_title']}</a></span></div>
  </div></li>"""


def source(r):
    esc = {k: html.escape(v) for k, v in r.items()}
    return (f"""    <li id="{r['id']}" value="{r['id'][1:]}">{esc['channel']}, "{esc['title']}," YouTube video, {esc['length']}, """
            f"""{day(r['uploaded'])}. {esc['basis']} read {day(r['checked'])}. """
            f"""<a href="{esc['url']}" target="_blank" rel="noopener">youtube.com</a></li>""")


def fill(text, lines, name):
    pattern = re.compile(r"(<!-- videos:start[^>]*-->\n).*?(<!-- videos:end -->)", re.S)
    text, n = pattern.subn(lambda m: m.group(1) + "\n".join(lines) + "\n" + m.group(2), text)
    if n != 1:
        sys.exit(f"{name}: expected one videos:start and videos:end pair, found {n}")
    return text


def main():
    with DATA.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    old = {n: (ROOT / n).read_text(encoding="utf-8") for n in ("videos.html", "sources.html")}
    bad = problems(rows, old["sources.html"])
    if bad:
        sys.exit("\n".join(bad))
    newest = sorted(rows, key=lambda r: r["uploaded"], reverse=True)
    by_id = sorted(rows, key=lambda r: int(r["id"][1:]))
    new = {
        "videos.html": fill(old["videos.html"], [item(r) for r in newest], "videos.html"),
        "sources.html": fill(old["sources.html"], [source(r) for r in by_id], "sources.html"),
    }
    stale = [n for n in new if new[n] != old[n]]
    if "--check" in sys.argv[1:]:
        if stale:
            sys.exit("Out of date, run code/build_videos.py: " + ", ".join(stale))
        print(f"{len(rows)} videos, lists up to date")
        return
    for n in stale:
        (ROOT / n).write_text(new[n], encoding="utf-8")
    print(f"{len(rows)} videos written; changed: {', '.join(stale) or 'nothing'}")


if __name__ == "__main__":
    main()
