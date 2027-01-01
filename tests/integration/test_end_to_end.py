"""Exercise the scan pipeline with saved pages and no external services."""

from datetime import date
from pathlib import Path

import pytest
import respx

from wikicfp_scanner import pipeline
from wikicfp_scanner.config import Config
from wikicfp_scanner.models import CoreRank, Paper
from wikicfp_scanner.ranking import scorer
from wikicfp_scanner.scrapers.base import HostRateLimiter

PAGES = Path(__file__).parents[1] / "fixtures" / "wikicfp"
WIKICFP = "http://www.wikicfp.com/cfp"


@pytest.fixture
def scan_config(config: Config, monkeypatch: pytest.MonkeyPatch) -> Config:
    class ScanDate(date):
        @classmethod
        def today(cls) -> date:
            # Three listings close in 41 days. The fourth closed in September.
            return cls(2026, 11, 1)

    monkeypatch.setattr(pipeline, "date", ScanDate)
    monkeypatch.setattr(scorer, "date", ScanDate)
    HostRateLimiter.reset()
    config.scraper.rate_limit_seconds = 0
    config.use_claude = False
    return config


@respx.mock
async def test_scan_ranks_by_core_tier_for_equal_deadlines(
    scan_config: Config, sample_paper: Paper
) -> None:
    # The saved listings have no CORE matches. Give the first two acronyms
    # from the fixture CSV, in the opposite order to their expected ranking.
    listing = (PAGES / "category_page.html").read_text(encoding="utf-8")
    listing = listing.replace("IJMVSC 2026", "ICLR 2026").replace("MLAIJ 2026", "ICML 2026")
    respx.get(url__startswith=f"{WIKICFP}/call").respond(200, text=listing)
    details = respx.get(url__startswith=f"{WIKICFP}/servlet/event.showcfp").respond(
        200, text=(PAGES / "event_page.html").read_text(encoding="utf-8")
    )
    respx.get("https://blkca2026.org/index").respond(200, text='<a href="/papers">Submit</a>')

    result = await pipeline.run_scan(scan_config, sample_paper, ["ml"])

    assert result.found == 4
    assert result.in_range == 3
    assert details.call_count == 3
    assert not result.claude_used
    assert [(r.conference.event_id, r.conference.core_rank) for r in result.ranked] == [
        (199941, CoreRank.A_STAR),
        (194196, CoreRank.A),
        (192038, CoreRank.UNRANKED),
    ]
    assert result.ranked[-1].conference.submission_url == "https://blkca2026.org/papers"


@respx.mock
async def test_scan_outside_window_skips_details(scan_config: Config, sample_paper: Paper) -> None:
    scan_config.ranking.max_deadline_days = 40
    respx.get(url__startswith=f"{WIKICFP}/call").respond(
        200, text=(PAGES / "category_page.html").read_text(encoding="utf-8")
    )

    result = await pipeline.run_scan(scan_config, sample_paper, ["ml"], use_cache=False)

    assert result.found == 4
    assert result.in_range == 0
    assert result.ranked == []
    assert any("Relevance analysis skipped" in warning for warning in result.warnings)
    assert len(respx.calls) == 1


@respx.mock
async def test_scan_rechecks_deadlines_from_details(
    scan_config: Config, sample_paper: Paper
) -> None:
    # The listings look eligible, but the authoritative event page says submissions closed.
    listing = (PAGES / "category_page.html").read_text(encoding="utf-8")
    event = (PAGES / "event_page.html").read_text(encoding="utf-8")
    event = event.replace("2026-12-12", "2026-10-12").replace("Dec 12, 2026", "Oct 12, 2026")
    respx.get(url__startswith=f"{WIKICFP}/call").respond(200, text=listing)
    details = respx.get(url__startswith=f"{WIKICFP}/servlet/event.showcfp").respond(200, text=event)

    result = await pipeline.run_scan(scan_config, sample_paper, ["ml"], use_cache=False)

    assert result.found == 4
    assert details.call_count == 3
    assert result.in_range == 0
    assert result.ranked == []
