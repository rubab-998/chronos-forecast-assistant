# Forecast Assistant

Ask business questions about time-series data in plain English ("What will passenger numbers look like next year? Should we plan for growth?") and get answers backed by real forecasts.

- **Azure OpenAI (gpt-4.1-mini via Azure AI Foundry)** runs the conversation and decides, through **function calling**, when to look up data or run a forecast.
- **Amazon Chronos-Bolt**, a pretrained time-series foundation model, produces the numbers as probabilistic forecasts with an 80% prediction interval.
- The LLM is instructed never to invent figures. Every number about the future comes from the `forecast` tool.

```
User question
     │
     ▼
Azure OpenAI (gpt-4.1-mini) ──tool call──► list_datasets / describe_dataset / forecast
     ▲                                              │
     └──────────── JSON results ◄───── Chronos-Bolt (local, CPU)
     │
     ▼
Plain-language answer + chart (Streamlit)
```

## Results

The backtest (`python evaluate.py`) cuts each series at 3 past points, forecasts what came next and compares it with what actually happened. The baseline is a **seasonal-naive** forecast, which repeats last year's (or last week's) values.

| Dataset | Points | Horizon | Chronos MAE | Naive MAE | MAE reduction | 80% interval coverage |
|---|---|---|---|---|---|---|
| air_passengers (monthly) | 144 | 12 | 21.55 | 35.92 | **40.0%** | 80.6% |
| daily_min_temperatures (daily) | 3650 | 28 | 2.07 | 2.54 | **18.5%** | 79.8% |
| monthly_car_sales (monthly) | 108 | 12 | 2128.89 | 1461.72 | −45.6% | 58.3% |

What this shows:
- On airline passengers and temperatures, zero-shot Chronos beats the baseline clearly, and its 80% intervals are well calibrated: about 80% of the actual values fall inside them.
- On car sales, Chronos does **worse** than seasonal-naive, and its intervals are too narrow. That series has a very regular annual pattern and only 108 points, so simply repeating last year is hard to beat. This is why the project includes a backtest: a foundation model shouldn't be trusted without one. Possible next steps are trying `chronos-bolt-base`, fine-tuning, or letting the assistant pick whichever model wins the backtest for each dataset.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # fill in your Foundry endpoint + deployment name
az login                    # keyless auth via Microsoft Entra ID (no API keys)
```

The Chronos model (~190 MB) downloads automatically the first time it runs and is cached in `.hf-cache/`.

## Run

```bash
python assistant.py         # terminal chat
streamlit run app.py        # web UI with chart + CSV upload
python evaluate.py          # backtest -> results/backtest.md
pytest                      # unit tests
```

To use your own data, add a CSV to `data/` (first column = date, second column = value) or upload one in the web UI.

## Project layout

| File | Purpose |
|---|---|
| `forecaster.py` | CSV loading, frequency detection, Chronos forecasting, seasonal-naive baseline |
| `assistant.py` | Azure OpenAI client (Entra ID auth), tool definitions, multi-turn chat loop with conversation memory |
| `app.py` | Streamlit UI: chat, forecast chart with uncertainty band, CSV upload |
| `evaluate.py` | Rolling-origin backtest against the baseline (MAE, MAPE, interval coverage) |
| `tests/` | Unit tests for data loading, the baseline, forecast output and tool error handling |

## Data

The sample datasets are classic public time series (Box & Jenkins airline passengers, Melbourne daily minimum temperatures, Quebec monthly car sales), taken from [jbrownlee/Datasets](https://github.com/jbrownlee/Datasets).
