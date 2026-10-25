"""Download League One (E2) results from football-data.co.uk into data/raw/.

Source: Football-Data.co.uk (https://www.football-data.co.uk/englandm.php), free historical
results and match statistics. Division E2 = EFL League One.
Seasons 2005-06 to 2025-26 (completed) plus the current 2026-27 season (in progress).
Official final League One tables (positions, points incl. deductions, promotion/relegation markers)
come from Wikipedia season pages (text licensed CC BY-SA 4.0), used only to check the reconstructed tables,
apply official final positions and flag points deductions.
Raw files are not committed to this repo; run this script to fetch them from the source.
"""
import io, pathlib, time, requests
import pandas as pd

RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"
BASE = "https://www.football-data.co.uk/mmz4281/{code}/E2.csv"
SEASONS = [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(2005, 2027)]  # 0506 ... 2627
CURRENT = "2627"
HEADERS = {"User-Agent": "Mozilla/5.0 (portfolio project; football-data.co.uk historical results)"}


def fetch(url):
    for attempt in range(5):  # the site can be slow, so retry with a back-off
        try:
            r = requests.get(url, headers=HEADERS, timeout=60, allow_redirects=True)
            r.raise_for_status()
            if len(r.content) < 1000:
                raise requests.RequestException("file too small")
            return r.content
        except requests.RequestException as e:
            if attempt == 4:
                raise
            print("Retrying", url, "after", e)
            time.sleep(5 * (attempt + 1))


def wiki_url(code):
    y = 2000 + int(code[:2])
    name = "EFL_League_One" if y >= 2016 else "Football_League_One"
    return f"https://en.wikipedia.org/wiki/{y}\u2013{(y + 1) % 100:02d}_{name}"


def wiki_tables(code):
    """Return every league-table-shaped table (Pos, Team, Pts) on the Wikipedia season page.

    Some older pages (e.g. 2005-06) cover the whole Football League, so all candidate tables are kept
    with a table_id; clean.py picks the one that matches the League One results.
    """
    html = fetch(wiki_url(code)).decode("utf-8")
    out = []
    for i, t in enumerate(pd.read_html(io.StringIO(html))):
        cols = [str(c) for c in t.columns]
        if "Pos" in cols and any(c.startswith("Team") for c in cols) and "Pts" in cols and len(t) >= 20:
            t = t.rename(columns={c: "Team" for c in t.columns if str(c).startswith("Team")})
            t = t[["Pos", "Team", "Pld", "W", "D", "L", "GF", "GA", "Pts"]].copy()
            t.insert(0, "table_id", i)
            out.append(t)
    if not out:
        raise ValueError("No league table found for " + code)
    return pd.concat(out, ignore_index=True)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for code in SEASONS:
        out = RAW / f"E2_{code}.csv"
        # completed seasons are cached; the current season is always refreshed
        if out.exists() and out.stat().st_size > 10_000 and code != CURRENT:
            continue
        url = BASE.format(code=code)
        content = fetch(url)
        out.write_bytes(content)
        print("Downloaded", url, f"({len(content) // 1024} KB)")
        time.sleep(1)  # be polite to a free service
    for code in SEASONS[:-1]:  # completed seasons only
        out = RAW / f"wiki_final_{code}.csv"
        if out.exists():
            continue
        wiki_tables(code).to_csv(out, index=False)
        print("Saved final table", wiki_url(code))
        time.sleep(1)
    print("Files in data/raw:", len(list(RAW.glob("E2_*.csv"))))


if __name__ == "__main__":
    main()
