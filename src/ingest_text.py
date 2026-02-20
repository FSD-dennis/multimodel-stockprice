from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.common.io import write_csv
from src.config import PipelineConfig

SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"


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


def _to_filing_url(cik: str, accession_number: str, primary_document: str) -> str:
    cik_no_zero = str(int(cik))
    accession_no_dashless = accession_number.replace("-", "")
    return f"{SEC_ARCHIVES_BASE}/{cik_no_zero}/{accession_no_dashless}/{primary_document}"


def _html_to_text(raw_html: str) -> str:
    soup = BeautifulSoup(raw_html, "html.parser")
    return "\n".join(line.strip() for line in soup.get_text(separator="\n").splitlines() if line.strip())


def _clip_text(raw_text: str, max_chars: int) -> str:
    return raw_text[:max_chars]


def _extract_section(raw_text: str, heading_patterns: list[str], stop_patterns: list[str]) -> str:
    text = raw_text
    start_idx = -1

    for pattern in heading_patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            start_idx = match.start()
            break

    if start_idx < 0:
        return ""

    sub_text = text[start_idx:]
    end_idx = len(sub_text)
    for stop in stop_patterns:
        match = re.search(stop, sub_text[1:], flags=re.IGNORECASE)
        if match:
            end_idx = min(end_idx, match.start() + 1)

    return sub_text[:end_idx].strip()


def _find_latest_form_document(
    submissions: dict[str, Any],
    form_types: set[str],
    latest_allowed_date: pd.Timestamp,
) -> tuple[str, str] | None:
    recent = submissions.get("filings", {}).get("recent", {})
    if not recent:
        return None
    df = pd.DataFrame(recent)
    if df.empty:
        return None

    df = df[df["form"].isin(form_types)].copy()
    if df.empty:
        return None

    df["filingDate"] = pd.to_datetime(df["filingDate"]).dt.normalize()
    df = df[df["filingDate"] <= latest_allowed_date.normalize()]
    if df.empty:
        return None

    row = df.sort_values("filingDate", ascending=False).iloc[0]
    return str(row["accessionNumber"]), str(row["primaryDocument"])


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def build_text_index(events_df: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    submissions_cache: dict[str, dict[str, Any]] = {}

    for row in events_df.itertuples(index=False):
        ticker = row.ticker
        event_id = row.event_id
        cik = str(row.cik)
        accession_number = str(row.accession_number)
        primary_document = str(row.primary_document)
        t0_date = pd.Timestamp(row.t0_trading_date)

        event_dir = config.paths.texts_dir / ticker / event_id
        event_dir.mkdir(parents=True, exist_ok=True)

        filing_url = _to_filing_url(cik, accession_number, primary_document)
        try:
            filing_raw = _request_text(
                filing_url,
                user_agent=config.sec.user_agent,
                timeout=config.sec.timeout_seconds,
            )
            filing_text = _clip_text(_html_to_text(filing_raw), config.text.max_chars_per_document)
            filing_path = event_dir / "8k.txt"
            _write_text(filing_path, filing_text)
            records.append(
                {
                    "event_id": event_id,
                    "ticker": ticker,
                    "text_type": "8k",
                    "path": str(filing_path.relative_to(config.root_dir)),
                    "char_count": len(filing_text),
                }
            )
        except requests.RequestException:
            pass

        if not config.text.include_optional_sections:
            continue

        if cik not in submissions_cache:
            submissions_cache[cik] = _request_json(
                SEC_SUBMISSIONS_URL.format(cik=str(cik).zfill(10)),
                user_agent=config.sec.user_agent,
                timeout=config.sec.timeout_seconds,
            )

        submissions = submissions_cache[cik]
        form_doc = _find_latest_form_document(
            submissions=submissions,
            form_types={"10-Q", "10-K"},
            latest_allowed_date=t0_date,
        )

        if not form_doc:
            continue

        accession, primary_doc = form_doc
        try:
            optional_raw = _request_text(
                _to_filing_url(cik, accession, primary_doc),
                user_agent=config.sec.user_agent,
                timeout=config.sec.timeout_seconds,
            )
            optional_text = _clip_text(_html_to_text(optional_raw), config.text.max_chars_per_document)
        except requests.RequestException:
            continue

        mda_text = _extract_section(
            optional_text,
            heading_patterns=[r"management'?s discussion and analysis", r"item\s+2\.?\s+management'?s"],
            stop_patterns=[r"item\s+3\.?", r"quantitative and qualitative disclosures"],
        )
        if mda_text:
            mda_path = event_dir / "mda.txt"
            _write_text(mda_path, mda_text)
            records.append(
                {
                    "event_id": event_id,
                    "ticker": ticker,
                    "text_type": "mda",
                    "path": str(mda_path.relative_to(config.root_dir)),
                    "char_count": len(mda_text),
                }
            )

        risk_text = _extract_section(
            optional_text,
            heading_patterns=[r"risk factors", r"item\s+1a\.?\s+risk factors"],
            stop_patterns=[r"item\s+1b\.?", r"item\s+2\.?"],
        )
        if risk_text:
            risk_path = event_dir / "risk.txt"
            _write_text(risk_path, risk_text)
            records.append(
                {
                    "event_id": event_id,
                    "ticker": ticker,
                    "text_type": "risk",
                    "path": str(risk_path.relative_to(config.root_dir)),
                    "char_count": len(risk_text),
                }
            )

    return pd.DataFrame(records)


def run(config: PipelineConfig, events_df: pd.DataFrame | None = None) -> pd.DataFrame:
    if events_df is None:
        events_df = pd.read_csv(config.paths.events_csv)

    text_index_df = build_text_index(events_df, config=config)
    write_csv(text_index_df, config.paths.text_index_csv)
    return text_index_df


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config("config/pipeline.yaml")
    output = run(cfg)
    print(f"Saved text index: {len(output)} -> {cfg.paths.text_index_csv}")
