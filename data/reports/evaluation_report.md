# Multimodal Earnings Fusion Evaluation

## requirement

Project Background
In 2025 and 2026, multimodal LLMs that simultaneously process text, structured data, and price series have become a core innovation in predictive analytics. Financial firms now explore hybrid models that combine fundamentals (10-K, 10-Q), management sentiment, and pure market microstructure signals. You are required to design an LLM-driven multimodal fusion engine predicting post-earnings drift or short-term returns around earnings release dates.

Project Mission
Your mission is to gather earnings-related textual data, extract semantic sentiment and management tone, engineer price-based features reflecting volatility and liquidity states, and fuse these modalities into a unified ML or LLM-driven prediction model. You must then evaluate predictive power around earnings announcements for selected large-cap tickers.

Project Significance
This work reflects a global shift in 2025 toward multimodal financial models that combine narrative signals and numerical signals. Investors seek models that mimic human-level reasoning but maintain ML-level consistency and speed. The project will act as a prototype for future multimodal engines integrated into our analytics dashboard.

Detailed Requirements
- You need to retrieve recent earnings call transcripts and earnings summary text from publicly available sources.
- You need to use a modern LLM for extracting sentiment, uncertainty, confidence tone, forward-guidance strength, and management emotional polarity.
- You need to structure numerical features such as pre-earnings volatility compression, realized volatility, high-frequency liquidity gaps, and price momentum.
- You need to design a multimodal fusion model using either transformer-based architectures or embedding concatenation.
- You need to evaluate prediction accuracy on a short time window such as the 1-day, 3-day, or 7-day post-earnings return.
- You need to summarize model behaviors, feature importance, failure cases, and potential improvements.

More Computation and Infrastructure Requirements
Please do not assume access to any of our company's internal LLM API, GPU, or company server environment for this project. Please design this as a self-contained, reproducible prototype that can run on a normal local machine.

Here are the concrete expectations:

1. LLM / model choice
For this first delivery, you should:
- Use either
  a. A lightweight open-source model that can run locally (small transformer, distilled model), or
  b. An API-based LLM only if it is free-tier or easily swappable (clearly abstracted in code).
- Do not rely on long-context, large models that require GPUs.
- It is perfectly acceptable to truncate transcripts, summarize first, or work on selected sections (e.g. management discussion, guidance paragraphs).

2. Sentiment & tone extraction
You do not need a perfect LLM solution.
Start with a baseline (rule-based / lexicon / small NLP model) for:
- sentiment
- uncertainty
- confidence / cautious language
Optionally show how an LLM could replace this module later (pseudo-code or interface design is enough).

3. Compute constraints
 Assume:
- No internal GPU
- No private endpoints
- Local laptop environment only

Just in case you can't find solid free sources of data that can conveniently help you with completion, feel free to also try the following steps:

1. Lock the scope and universe today
Pick 5 to 8 large cap tickers, then pick a fixed number of recent earnings events per ticker, e.g., last 4 quarters. Also decide your prediction target, 1 day and 3 day post earnings returns are enough for v1.
2. Get the minimum viable data pipeline working first
For each earnings event, collect: transcript text or earnings summary text from free sources, then daily price data around the event window, e.g., minus 20 to plus 10 trading days. Save everything to a clean local folder structure so it is reproducible.
3. Build a baseline text signal module that runs locally
Start with a free approach like a small sentiment model or lexicon method. Extract a small set of features only, e.g., sentiment score, uncertainty score, forward guidance strength proxies like “will”, “expect”, “guidance”, and hedging words.
4. Build a baseline price feature module
Create a compact feature set: pre earnings momentum, pre earnings realized vol, post earnings gap, volume spike proxy, and a simple liquidity proxy if you can get it from daily data.
5. Fuse and evaluate
Start with a simple model, e.g., logistic regression for direction or ridge regression for returns. Use a time split, not random split. Report accuracy and a basic confusion matrix or error stats.
6. Deliverables checklist
Notebook with plots, a .py module with functions, and a short written summary describing what worked, what failed, and what you would improve next.

## Run Summary
- Tickers: AAPL, MSFT, AMZN, GOOGL, NVDA, META
- Requested events per ticker: 4
- Events captured: 24
- Text documents captured: 50
- Price rows captured: 6216
- Event-level feature rows: 24

## Acceptance Checks
- Minimum row target met (>= tickers*events): True
- Required keys non-missing: True
- Leakage check pass: True
- Leakage detail: {'rows_checked': 24, 'feature_check_pass': True, 'label_check_pass': True, 'leakage_check_pass': True}

## Classification Metrics
| target        |   accuracy |   precision |   recall |   tn |   fp |   fn |   tp |   n_train |   n_test |
|:--------------|-----------:|------------:|---------:|-----:|-----:|-----:|-----:|----------:|---------:|
| target_dir_1d |   0.555556 |    0.333333 |     1    |    3 |    4 |    0 |    2 |        15 |        9 |
| target_dir_3d |   0.555556 |    0.25     |     0.5  |    4 |    3 |    1 |    1 |        15 |        9 |
| target_dir_7d |   0.777778 |    0.75     |     0.75 |    4 |    1 |    1 |    3 |        15 |        9 |

## Regression Metrics
| target        |       mae |      rmse |        r2 |   n_train |   n_test |
|:--------------|----------:|----------:|----------:|----------:|---------:|
| target_ret_1d | 0.0152519 | 0.0209135 |  0.22743  |        15 |        9 |
| target_ret_3d | 0.0379968 | 0.0489015 | -0.694731 |        15 |        9 |
| target_ret_7d | 0.0616454 | 0.0767206 | -1.68691  |        15 |        9 |

## Top Coefficients (standardized)
| target        | model_type     | feature                  |   coefficient |   abs_coefficient |
|:--------------|:---------------|:-------------------------|--------------:|------------------:|
| target_dir_1d | classification | pre_mom_1d               |     -1.02031  |          1.02031  |
| target_dir_1d | classification | uncertainty_score        |     -0.998872 |          0.998872 |
| target_dir_3d | classification | pre_mom_1d               |     -0.852149 |          0.852149 |
| target_dir_7d | classification | pre_volume_spike         |     -0.735956 |          0.735956 |
| target_dir_3d | classification | uncertainty_score        |     -0.73319  |          0.73319  |
| target_dir_3d | classification | pre_mom_20d              |      0.712145 |          0.712145 |
| target_dir_7d | classification | pre_rv_20                |      0.701546 |          0.701546 |
| target_dir_1d | classification | confidence_score         |     -0.611705 |          0.611705 |
| target_dir_7d | classification | pre_liquidity_gap_proxy  |      0.594976 |          0.594976 |
| target_dir_3d | classification | positive_rate            |      0.573191 |          0.573191 |
| target_dir_1d | classification | positive_rate            |      0.493045 |          0.493045 |
| target_dir_7d | classification | pre_vol_compression_5v20 |      0.442196 |          0.442196 |
| target_dir_1d | classification | pre_volume_spike         |     -0.4233   |          0.4233   |
| target_dir_7d | classification | has_text_risk            |     -0.416082 |          0.416082 |
| target_dir_7d | classification | pre_mom_1d               |      0.396953 |          0.396953 |
| target_dir_3d | classification | pre_volume_spike         |     -0.373668 |          0.373668 |
| target_dir_7d | classification | pre_rv_5                 |      0.373615 |          0.373615 |
| target_dir_7d | classification | pre_mom_20d              |      0.334679 |          0.334679 |
| target_dir_7d | classification | has_text_mda             |     -0.320574 |          0.320574 |
| target_dir_3d | classification | pre_mom_5d               |     -0.317199 |          0.317199 |

## Failure Cases (largest absolute errors)
| event_id              | ticker   | t0_trading_date   |   target_ret_1d |       y_pred |   abs_error | target        |   target_ret_3d |   target_ret_7d |
|:----------------------|:---------|:------------------|----------------:|-------------:|------------:|:--------------|----------------:|----------------:|
| NVDA_20251120_000228  | NVDA     | 2025-11-20        |     nan         |  0.145237    |   0.140708  | target_ret_7d |     nan         |      0.00452918 |
| GOOGL_20260205_000012 | GOOGL    | 2026-02-05        |     nan         |  0.0295377   |   0.121918  | target_ret_7d |     nan         |     -0.0923802  |
| AMZN_20260206_000002  | AMZN     | 2026-02-06        |     nan         |  0.0734087   |   0.100054  | target_ret_7d |     nan         |     -0.0266452  |
| AMZN_20260206_000002  | AMZN     | 2026-02-06        |     nan         |  0.0669413   |   0.0970595 | target_ret_3d |      -0.0301181 |    nan          |
| NVDA_20251120_000228  | NVDA     | 2025-11-20        |     nan         |  0.058684    |   0.0744182 | target_ret_3d |      -0.0157343 |    nan          |
| META_20260129_003832  | META     | 2026-01-29        |     nan         | -0.0205387   |   0.065829  | target_ret_7d |     nan         |     -0.0863676  |
| GOOGL_20260205_000012 | GOOGL    | 2026-02-05        |     nan         |  0.0112583   |   0.0502581 | target_ret_3d |      -0.0389998 |    nan          |
| MSFT_20251030_256310  | MSFT     | 2025-10-30        |     nan         |  0.011485    |   0.0497931 | target_ret_7d |     nan         |     -0.0383082  |
| AAPL_20260130_000005  | AAPL     | 2026-01-30        |     nan         |  0.0150814   |   0.0484136 | target_ret_3d |       0.0634949 |    nan          |
| AAPL_20260130_000005  | AAPL     | 2026-01-30        |       0.0397794 |  0.000268321 |   0.039511  | target_ret_1d |     nan         |    nan          |
| AMZN_20251031_000121  | AMZN     | 2025-10-31        |       0.0392648 |  0.000473193 |   0.0387916 | target_ret_1d |     nan         |    nan          |
| META_20260129_003832  | META     | 2026-01-29        |     nan         | -0.0298487   |   0.0353627 | target_ret_3d |      -0.0652114 |    nan          |
| META_20260129_003832  | META     | 2026-01-29        |      -0.0299855 | -0.00614974  |   0.0238358 | target_ret_1d |     nan         |    nan          |
| AAPL_20260130_000005  | AAPL     | 2026-01-30        |     nan         |  0.0750325   |   0.0217527 | target_ret_7d |     nan         |      0.0532798  |
| AAPL_20251031_000077  | AAPL     | 2025-10-31        |     nan         |  0.0386384   |   0.02075   | target_ret_7d |     nan         |      0.0178884  |
| MSFT_20260129_027198  | MSFT     | 2026-01-29        |     nan         | -0.0282006   |   0.0187919 | target_ret_7d |     nan         |     -0.0469925  |
| MSFT_20260129_027198  | MSFT     | 2026-01-29        |     nan         | -0.0360132   |   0.0167746 | target_ret_3d |      -0.0527878 |    nan          |
| AMZN_20251031_000121  | AMZN     | 2025-10-31        |     nan         |  0.00457305  |   0.0152119 | target_ret_7d |     nan         |      0.019785   |
| GOOGL_20260205_000012 | GOOGL    | 2026-02-05        |      -0.0256546 | -0.0118148   |   0.0138399 | target_ret_1d |     nan         |    nan          |
| MSFT_20251030_256310  | MSFT     | 2025-10-30        |     nan         | -0.0127583   |   0.0092214 | target_ret_3d |      -0.0219797 |    nan          |

## Notes
- SEC-first ingestion can include non-earnings 8-Ks despite keyword filtering.
- Event timing is anchored to SEC filing timestamp and 16:00 ET t0 rule.
- Text features are deterministic lexicon/rule scores for CPU-only reproducibility.