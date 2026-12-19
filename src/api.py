
"""Jolpica API client with rate limiting and automatic retries."""

import time
from typing import Any

import requests

BASE_URL = "https://api.jolpi.ca/ergast/f1"


class JolpicaClient:
    def __init__(
        self,
        base_url: str = BASE_URL,
        timeout: int = 30,
        pause: float = 0.4,
        max_retries: int = 5,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.pause = pause
        self.max_retries = max_retries

        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "f1-race-result-predictor/0.2"
        })

    def _get(self, url: str, params: dict) -> dict:
        """GET with rate limiting and exponential backoff."""

        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.get(
                    url,
                    params=params,
                    timeout=self.timeout,
                )

                if response.status_code == 429:
                    if attempt == self.max_retries:
                        response.raise_for_status()

                    retry_after = response.headers.get("Retry-After")

                    try:
                        wait_time = float(retry_after)
                    except (TypeError, ValueError):
                        wait_time = min(2 ** attempt, 60)

                    print(
                        f"Rate limit reached. "
                        f"Waiting {wait_time:.1f} seconds..."
                    )

                    time.sleep(wait_time)
                    continue

                response.raise_for_status()

                time.sleep(self.pause)

                return response.json()

            except requests.RequestException:
                if attempt == self.max_retries:
                    raise

                wait_time = min(2 ** attempt, 60)

                print(f"Request failed. Retrying in {wait_time}s...")
                time.sleep(wait_time)

        raise RuntimeError("Maximum retries exceeded.")

    def get_season_table(
        self,
        season: int,
        table: str,
        limit: int = 100,
    ) -> list[dict[str, Any]]:

        if table not in {"results", "qualifying"}:
            raise ValueError(
                "table must be 'results' or 'qualifying'"
            )

        rows = []
        offset = 0

        while True:
            url = f"{self.base_url}/{season}/{table}/"

            payload = self._get(
                url,
                {
                    "limit": limit,
                    "offset": offset,
                    "format": "json",
                },
            )

            data = payload["MRData"]
            races = data.get("RaceTable", {}).get("Races", [])

            rows.extend(races)

            total = int(data.get("total", 0))

            returned = sum(
                len(r.get("Results", []))
                if table == "results"
                else len(r.get("QualifyingResults", []))
                for r in races
            )

            if returned == 0 or offset + returned >= total:
                break

            offset += returned

        return rows
