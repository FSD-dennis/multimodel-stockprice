from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.common.calendar import get_trading_days, resolve_t0_trading_date
from src.common.io import write_csv
from src.config import PipelineConfig

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"

EARNINGS_KEYWORDS = {
    "earnings",
    "financial results",
    "quarter results",
    "quarterly results",
    "fiscal quarter",
    "guidance",
    "eps",
    "revenue",
}


@dataclass(frozen=True)
class SecFilingEvent:
    ticker: str
    cik: str
    accession_number: str
    primary_document: str
    filed_dt_utc: pd.Timestamp
    filing_date: pd.Timestamp
    form: str


def _headers(user_agent: str) -> dict[str, str]:
    return {
        "User-Agent": user_agent,
        "Accept-Encoding": "gzip, deflate",
    }


def _request_json(url: str, user_agent: str, timeout: int) -> dict[str, Any]:
    response = requests.get(url, headers=_headers(user_agent), timeout=timeout)
    response.raise_for_status()
    return response.json()


def _request_text(url: str, user_agent: str, timeout: int) -> str:
    response = requests.get(url, headers=_headers(user_agent), timeout=timeout)
    response.raise_for_status()
    return response.text


def load_ticker_to_cik(user_agent: str, timeout: int) -> dict[str, str]:
    data = _request_json(SEC_TICKERS_URL, user_agent=user_agent, timeout=timeout)
    mapping: dict[str, str] = {}
    for item in data.values():
        ticker = str(item["ticker"]).upper()
        cik = str(item["cik_str"]).zfill(10)
        mapping[ticker] = cik
    return mapping


def _to_filing_url(cik: str, accession_number: str, primary_document: str) -> str:
    cik_no_zero = str(int(cik))
    accession_no_dashless = accession_number.replace("-", "")
    return f"{SEC_ARCHIVES_BASE}/{cik_no_zero}/{accession_no_dashless}/{primary_document}"


def _html_to_text(raw_html: str) -> str:
    soup = BeautifulSoup(raw_html, "html.parser")
    return " ".join(soup.get_text(separator=" ").split())


def _looks_like_earnings_text(text: str) -> bool:
    lowered = text.lower()
    return any(keyword in lowered for keyword in EARNINGS_KEYWORDS)


def _recent_filings(submission_json: dict[str, Any]) -> pd.DataFrame:
    recent = submission_json.get("filings", {}).get("recent", {})
    if not recent:
        return pd.DataFrame()
    return pd.DataFrame(recent)


def _extract_filed_dt(row: pd.Series) -> pd.Timestamp:
    raw = row.get("acceptanceDateTime")
    if pd.isna(raw):
        raw = row.get("filingDate")
        ts = pd.Timestamp(raw)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts
    ts = pd.Timestamp(raw)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts


def _select_earnings_8k_events(
    ticker: str,
    cik: str,
    submissions: dict[str, Any],
    config: PipelineConfig,
) -> list[SecFilingEvent]:
    recent_df = _recent_filings(submissions)
    if recent_df.empty:
        return []

    recent_df = recent_df[recent_df["form"] == "8-K"].copy()
    if recent_df.empty:
        return []

    selected: list[SecFilingEvent] = []
    scan_limit = min(len(recent_df), config.sec.max_recent_filings_scan)

    for _, row in recent_df.head(scan_limit).iterrows():
        accession_number = str(row["accessionNumber"])
        primary_document = str(row["primaryDocument"])
        filing_url = _to_filing_url(cik, accession_number, primary_document)

        include = True
        if config.sec.earnings_keyword_filter:
            try:
                filing_text = _request_text(
                    filing_url,
                    user_agent=config.sec.user_agent,
                    timeout=config.sec.timeout_seconds,
                )
                filing_plain = _html_to_text(filing_text)[: config.text.max_chars_per_document]
                include = _looks_like_earnings_text(filing_plain)
            except requests.RequestException:
                include = False

        if not include:
            continue

        filed_dt_utc = _extract_filed_dt(row)
        filing_date = pd.Timestamp(row["filingDate"]).normalize()

        selected.append(
            SecFilingEvent(
                ticker=ticker,
                cik=cik,
                accession_number=accession_number,
                primary_document=primary_document,
                filed_dt_utc=filed_dt_utc,
                filing_date=filing_date,
                form="8-K",
            )
        )

        if len(selected) >= config.num_events_per_ticker:
            break

    return selected


def _derive_quarter_fiscal_year(event_date: pd.Timestamp) -> tuple[str, int]:
    month = event_date.month
    quarter = (month - 1) // 3 + 1
    return f"Q{quarter}", int(event_date.year)


def build_events(config: PipelineConfig) -> pd.DataFrame:
    ticker_cik = load_ticker_to_cik(config.sec.user_agent, config.sec.timeout_seconds)

    start = pd.Timestamp(datetime.utcnow().date()) - pd.Timedelta(days=3650)
    end = pd.Timestamp(datetime.utcnow().date()) + pd.Timedelta(days=30)
    trading_days = get_trading_days(start, end)

    rows: list[dict[str, Any]] = []

    for ticker in config.tickers:
        cik = ticker_cik.get(ticker)
        if not cik:
            continue

        submissions_url = SEC_SUBMISSIONS_URL.format(cik=cik)
        submissions = _request_json(
            submissions_url,
            user_agent=config.sec.user_agent,
            timeout=config.sec.timeout_seconds,
        )

        events = _select_earnings_8k_events(ticker=ticker, cik=cik, submissions=submissions, config=config)

        for event in events:
            resolution = resolve_t0_trading_date(event.filed_dt_utc, trading_days=trading_days)
            quarter, fiscal_year = _derive_quarter_fiscal_year(resolution.t0_trading_date)
            event_id = f"{ticker}_{resolution.t0_trading_date.strftime('%Y%m%d')}_{event.accession_number[-6:].replace('-', '')}"

            rows.append(
                {
                    "event_id": event_id,
                    "ticker": ticker,
                    "cik": cik,
                    "accession_number": event.accession_number,
                    "primary_document": event.primary_document,
                    "sec_8k_filed_dt": event.filed_dt_utc.isoformat(),
                    "event_dt_used": resolution.event_dt_used_et.isoformat(),
                    "event_dt_source": "8k_filed",
                    "t0_trading_date": resolution.t0_trading_date.date().isoformat(),
                    "quarter": quarter,
                    "fiscal_year": fiscal_year,
                }
            )

    events_df = pd.DataFrame(rows)
    if events_df.empty:
        return events_df

    events_df = (
        events_df.sort_values(["ticker", "sec_8k_filed_dt"], ascending=[True, False])
        .groupby("ticker", as_index=False)
        .head(config.num_events_per_ticker)
        .sort_values(["ticker", "sec_8k_filed_dt"]) 
        .reset_index(drop=True)
    )

    return events_df


def run(config: PipelineConfig) -> pd.DataFrame:
    events_df = build_events(config)
    write_csv(events_df, config.paths.events_csv)
    return events_df


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config("config/pipeline.yaml")
    result = run(cfg)
    print(f"Saved events: {len(result)} -> {cfg.paths.events_csv}")
