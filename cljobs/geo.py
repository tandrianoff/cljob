"""Location resolution and distance math.

Craigslist radius search needs a ZIP code, so every location is reduced to one.
pgeocode downloads the GeoNames US postal table on first use and caches it.
"""
from __future__ import annotations

import math
import re

from .models import Origin


def haversine_mi(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 3958.8  # Earth radius, miles
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


_ZIP = re.compile(r"(\d{5})(?:-\d{4})?")
_CITY_ST = re.compile(r"(.+?),\s*([A-Za-z]{2})")


def resolve_location(location: str) -> Origin:
    """'02139', '02139-1234' or 'Cambridge, MA' -> Origin with a ZIP and coordinates."""
    import pandas as pd
    import pgeocode

    nomi = pgeocode.Nominatim("us")
    text = location.strip()

    if m := _ZIP.fullmatch(text):
        row = nomi.query_postal_code(m.group(1))
        if pd.isna(row.latitude):
            raise ValueError(f"Unknown ZIP code: {m.group(1)}")
        return Origin(lat=float(row.latitude), lon=float(row.longitude), postal=m.group(1),
                      label=f"{row.place_name}, {row.state_code}")

    m = _CITY_ST.fullmatch(text)
    if not m:
        raise ValueError("Give a 5-digit ZIP code or 'City, ST' (e.g. 'Cambridge, MA').")
    city, state = m.group(1).strip(), m.group(2).upper()
    df = nomi.query_location(city)
    df = df[(df["state_code"].str.upper() == state) & df["latitude"].notna()]
    if df.empty:
        raise ValueError(f"Couldn't find {city}, {state}.")
    # A city has many ZIPs: use the one closest to the centroid of all of them.
    clat, clon = df["latitude"].mean(), df["longitude"].mean()
    best = min(df.itertuples(), key=lambda r: haversine_mi(clat, clon, r.latitude, r.longitude))
    return Origin(lat=float(best.latitude), lon=float(best.longitude),
                  postal=str(best.postal_code).zfill(5), label=f"{city.title()}, {state}")
