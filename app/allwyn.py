import asyncio
import os
import re
from datetime import date, datetime
from math import isfinite
from zoneinfo import ZoneInfo

import pandas as pd
import requests


ATHENS = ZoneInfo("Europe/Athens")
# Allwyn selection IDs for the home win, draw, and away win.
RESULT_SELECTIONS = {"1": "odds_1", "3": "odds_x", "4": "odds_2"}


class AllwynError(RuntimeError):
    """The coupon request failed or the response could not be read."""


async def fetch_matches(match_date: date) -> pd.DataFrame:
    service_url = os.getenv("ALLWYN_SERVICE_URL", "").strip().rstrip("/")
    if not service_url:
        raise AllwynError("Set ALLWYN_SERVICE_URL to the Allwyn service base URL")

    try:
        timeout = float(os.environ["ALLWYN_SERVICE_TIMEOUT_SECONDS"])
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("Timeout must be finite and positive")
    except (KeyError, ValueError) as exc:
        raise AllwynError("Set ALLWYN_SERVICE_TIMEOUT_SECONDS to a positive number of seconds") from exc

    date_str = match_date.isoformat()
    try:
        response = await asyncio.to_thread(
            requests.get,
            f"{service_url}/coupon/{date_str}",
            timeout=timeout,
        )
        response.raise_for_status()
        return _parse_coupon(response.json(), match_date)
    except (requests.RequestException, AttributeError, KeyError, TypeError, ValueError) as exc:
        raise AllwynError(f"Could not load the Allwyn coupon for {date_str}") from exc


def _parse_coupon(coupon: dict, match_date: date) -> pd.DataFrame:
    events = coupon["events"]["content"]
    if not isinstance(events, list):
        raise ValueError("Expected a list in Allwyn's events.content")

    leagues = coupon.get("lgMap") or {}
    locations = coupon.get("locMap") or {}
    matches = []
    for event in events:
        # Finished fixtures can still carry an active 1X2 market.
        if event["st"] not in {"ACTIVE", "FINISHED"}:
            continue

        odds = _match_result_odds(event.get("m") or [])
        if not odds:
            continue

        kickoff = datetime.fromisoformat(event["dt"]).astimezone(ATHENS)
        if kickoff.date() != match_date:
            continue

        event_id = event["id"]
        league = leagues.get(event["lg"]["id"], {}).get("n")
        location = locations.get(event["loc"]["id"], {}).get("n")
        matches.append({
            "id": int(event_id),
            "match_date": match_date,
            "competition": " - ".join(filter(None, (location, league))),
            "time": kickoff.strftime("%H:%M"),
            "match_code": event.get("c") or str(event_id),
            "team_home": event["hm"]["n"],
            "team_away": event["aw"]["n"],
            "score": _full_time_score(event.get("scr")) if event["st"] == "FINISHED" else None,
            **odds,
        })

    return pd.DataFrame(matches)


def _full_time_score(scores: object) -> str | None:
    if not isinstance(scores, dict):
        return None

    full_time = scores.get("FullTimeResult")
    if not isinstance(full_time, str):
        return None

    score = re.fullmatch(r"(\d+)\s*:\s*(\d+)", full_time.strip())
    return " - ".join(score.groups()) if score else None


def _match_result_odds(markets: list[dict]) -> dict[str, float]:
    for market in markets:
        if market["id"] != "1" or market["st"] != "ACTIVE":
            continue
        odds = {}
        for selection in market["odds"]:
            column = RESULT_SELECTIONS.get(selection["id"])
            price = selection["v"]
            if (
                column
                and selection["st"] == "ACTIVE"
                and isinstance(price, (int, float))
                and isfinite(price)
                and price > 1
            ):
                odds[column] = price
        if len(odds) == len(RESULT_SELECTIONS):
            return odds
    return {}
