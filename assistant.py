"""Conversational forecasting assistant.

Azure OpenAI (via Foundry) handles the conversation and decides when to call
tools; Chronos-Bolt produces the actual numbers. The LLM never invents a
forecast - it can only report what the `forecast` tool returns.

Run:  python assistant.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

import forecaster

SYSTEM_PROMPT = """You are a forecasting assistant for business and operations users.
You have tools to list datasets, describe a dataset, and run a Chronos time-series forecast.

Rules:
- Never make up numbers. Any figure about the future must come from the `forecast` tool.
- If the user doesn't say which dataset, list the datasets and ask, unless only one fits.
- Pick a sensible horizon if none is given (12 for monthly data, 28 for daily data).
- Explain results in plain language: overall trend, seasonality you can see, the size of
  the change vs the recent period, and the 80% range (low to high) as uncertainty.
- Keep answers short: a few sentences plus a compact table only when it helps.
- Mention that forecasts are statistical estimates, not guarantees, when giving advice."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_datasets",
            "description": "List the time-series datasets available to forecast.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_dataset",
            "description": "Summary statistics and recent values for one dataset.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "Dataset name"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "forecast",
            "description": "Forecast future values of a dataset with an 80% prediction interval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Dataset name"},
                    "horizon": {
                        "type": "integer",
                        "description": "Number of future time steps (1-64)",
                    },
                },
                "required": ["name", "horizon"],
            },
        },
    },
]


def make_client():
    """Keyless (Entra ID) auth to an Azure AI Foundry / Azure OpenAI v1 endpoint."""
    from azure.identity import DefaultAzureCredential, get_bearer_token_provider
    from openai import OpenAI

    load_dotenv(Path(__file__).resolve().parent / ".env")
    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(), "https://ai.azure.com/.default"
    )
    return OpenAI(base_url=endpoint, api_key=token_provider)


class ForecastAssistant:
    def __init__(self, client=None, model: str | None = None, datasets: dict[str, Path] | None = None):
        self.client = client or make_client()
        self.model = model or os.environ.get("MODEL_DEPLOYMENT", "gpt-4.1-mini")
        self.datasets = datasets if datasets is not None else forecaster.list_datasets()
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.last_forecast: forecaster.Forecast | None = None
        self.last_dataset: str | None = None

    # ---- tools -------------------------------------------------------------
    def _series(self, name: str):
        if name not in self.datasets:
            raise KeyError(f"Unknown dataset '{name}'. Available: {sorted(self.datasets)}")
        return forecaster.load_series(self.datasets[name])

    def tool_list_datasets(self) -> dict:
        out = []
        for name, path in self.datasets.items():
            s = forecaster.load_series(path)
            out.append({
                "name": name,
                "column": s.name,
                "frequency": forecaster.infer_frequency(s.index).freqstr,
                "points": len(s),
                "range": [str(s.index[0].date()), str(s.index[-1].date())],
            })
        return {"datasets": out}

    def tool_describe_dataset(self, name: str) -> dict:
        s = self._series(name)
        return {
            "name": name,
            "column": s.name,
            "frequency": forecaster.infer_frequency(s.index).freqstr,
            "points": len(s),
            "range": [str(s.index[0].date()), str(s.index[-1].date())],
            "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2),
            "mean": round(float(s.mean()), 2),
            "last_10": {str(d.date()): round(float(v), 2) for d, v in s.tail(10).items()},
        }

    def tool_forecast(self, name: str, horizon: int) -> dict:
        fc = forecaster.forecast(self._series(name), int(horizon))
        self.last_forecast, self.last_dataset = fc, name
        return {"dataset": name, **fc.summary()}

    def _run_tool(self, name: str, args_json: str) -> str:
        try:
            args = json.loads(args_json or "{}")
            result = getattr(self, f"tool_{name}")(**args)
        except Exception as ex:  # report tool errors back to the model instead of crashing
            result = {"error": f"{type(ex).__name__}: {ex}"}
        return json.dumps(result)

    # ---- chat loop ---------------------------------------------------------
    def ask(self, user_text: str, max_tool_rounds: int = 5) -> str:
        self.messages.append({"role": "user", "content": user_text})
        for _ in range(max_tool_rounds):
            response = self.client.chat.completions.create(
                model=self.model, messages=self.messages, tools=TOOLS
            )
            msg = response.choices[0].message
            if not msg.tool_calls:
                self.messages.append({"role": "assistant", "content": msg.content})
                return msg.content
            self.messages.append({
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
            })
            for tc in msg.tool_calls:
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": self._run_tool(tc.function.name, tc.function.arguments),
                })
        return "Sorry, I couldn't finish that request (too many tool calls)."


def main() -> None:
    assistant = ForecastAssistant()
    print("Forecast assistant ready. Ask e.g. 'What will airline passengers look like next year?'")
    print("Type 'quit' to exit.\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"quit", "exit"}:
            break
        if text:
            print(f"\nAssistant: {assistant.ask(text)}\n")


if __name__ == "__main__":
    main()
