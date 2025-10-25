from typing import Any, Iterable


class NFLAdapter:
    def __init__(self) -> None:
        pass

    def fetch_schedule(self, season: int) -> list[dict[str, Any]]:
        raise NotImplementedError

    def fetch_pbp_epa(self, season: int) -> Iterable[dict[str, Any]]:
        raise NotImplementedError

    def fetch_box_scores(self, season: int) -> Iterable[dict[str, Any]]:
        raise NotImplementedError
