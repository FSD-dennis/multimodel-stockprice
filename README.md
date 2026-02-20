# Multimodal Earnings Fusion Prototype (CPU-only)

This project builds a local, reproducible prototype for post-earnings return prediction (1d/3d/7d) by fusing:
- text signals from SEC filings (8-K required, optional 10-Q/10-K sections), and
- numerical price signals from daily OHLCV.

## Project structure

- `config/pipeline.yaml` runtime settings (tickers, events, windows, toggles)
- `src/ingest_events.py` SEC-anchored event ingestion and `t0` alignment
- `src/ingest_text.py` text collection into `data/texts/...` + `text_index.csv`
- `src/ingest_prices.py` daily OHLCV via Yahoo Finance (`yfinance`)
- `src/text_signal.py` deterministic baseline text feature extraction + LLM stub
- `src/price_features.py` event-window price features and targets
- `src/build_dataset.py` fusion dataset + leakage checks
- `src/modeling.py` logistic/ridge baselines with time split and coefficients
- `src/eval_report.py` markdown report generation
- `src/run_pipeline.py` end-to-end runner

## Quickstart

```bash
cd project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.run_pipeline --config config/pipeline.yaml
```

## Outputs

Saved under `data/`:
- `events.csv`
- `prices_daily.csv`
- `text_index.csv`
- `texts/{ticker}/{event_id}/*.txt`
- `features_event.csv`
- `model_outputs/*.csv`
- `reports/evaluation_report.md`

## Event alignment & leakage policy

- `t0_trading_date` is derived from `event_dt_used` using 16:00 ET cutoff:
  - after close => next trading day
  - else => same trading day
- features use strictly pre-event window (`<= t0-1`)
- labels use strictly post-event dates (`>= t0+1`)
- `build_dataset.py` emits leakage checks in run output/report

## What worked

- SEC-first event anchoring and text ingestion pipeline is reproducible and local.
- Deterministic text and daily-price features are CPU-friendly.
- Baseline fusion models train with chronological splits and save interpretable coefficients.

## What didn’t / data gaps

- Free transcript availability is inconsistent; SEC-based text can be noisier than dedicated transcript feeds.
- 8-K keyword filtering may still include some non-earnings filings.
- 10-Q/10-K section extraction is heading-based and may miss edge-case formatting.

## Next improvements

- Better event timestamp quality (earnings release/call timestamps with pre/post-market tags).
- Stronger text representations (compact finance encoders) behind existing extractor interface.
- Intraday microstructure features around event windows.
- Improved filing-type filtering and exhibit parsing for cleaner event text.
