"""
Pilot forecasting bot for the Metaculus FutureEval bot tournament.

This file sits next to Metaculus's template (main.py) and builds on it, so the
template's prompts, question types and comment format stay as Metaculus wrote
them. Our changes:

- A panel: several AI models (default: Claude, Gemini and GPT) each forecast
  every question once, and the bot averages their answers.
- Limits: yes/no forecasts stay between 3% and 97%, and every
  multiple-choice option keeps at least 1%.
- Research from several sources at once (AskNews news search plus Keenable
  web search by default). If one source fails, the others still count.
- A log of every step: a table on the GitHub run page, and a JSON log kept
  with each run.
- Health alerts: the run fails (and GitHub emails the owner) when a question
  can't be forecast or a model keeps failing.
- A safety switch: nothing is submitted to Metaculus unless the repository
  variable PILOT_PUBLISH is "true". Scheduled runs do nothing until then.
- Spending limits per run, with model prices from bot_config.toml.

Run it with:
    uv run python pilot_bot.py --mode check            # tests keys and models
    uv run python pilot_bot.py --mode test_questions   # practice questions
    uv run python pilot_bot.py --mode tournament       # season + MiniBench

All settings live in bot_config.toml.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import json
import logging
import math
import os
import sys
import time
import tomllib
import traceback
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import main as template_main  # Metaculus's template bot (main.py)

import litellm
from forecasting_tools import (
    AskNewsSearcher,
    BinaryQuestion,
    ForecastBot,
    ForecastReport,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MonetaryCostManager,
    MultipleChoiceQuestion,
    PredictedOption,
    PredictedOptionList,
    ReasonedPrediction,
)
from integrations.keenable_searcher import KeenableSearcher

logger = logging.getLogger("pilot_bot")

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = HERE / "bot_config.toml"
DEFAULT_LOG_DIR = HERE / "pilot_logs"
DEFAULT_STATE_DIR = HERE / "pilot_state"
TEST_TOURNAMENT = "bot-testing-area"
PUBLISH_WORDS = {"true", "yes", "1", "on"}
NO_RESEARCH_TEXT = (
    "No research was available for this question (every research source "
    "failed). Forecast from what you already know, and be humble about it."
)


def _find_template_bot_class(module: Any) -> type[ForecastBot]:
    """Return the template's bot class from main.py, whatever this season calls it."""
    candidates = [
        obj
        for obj in vars(module).values()
        if isinstance(obj, type)
        and issubclass(obj, ForecastBot)
        and obj is not ForecastBot
        and obj.__module__ == module.__name__
    ]
    if not candidates:
        raise RuntimeError(
            "Couldn't find the template bot class in main.py. Has Metaculus "
            "renamed or moved it?"
        )
    return candidates[0]


TemplateBot = _find_template_bot_class(template_main)


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


class ConfigError(Exception):
    """bot_config.toml is missing something or has a value that can't work."""


@dataclass(frozen=True)
class PanelMember:
    name: str
    model: str
    extra: dict[str, Any] = field(default_factory=dict)

    def make_llm(self) -> GeneralLlm:
        return GeneralLlm(model=self.model, **self.extra)


@dataclass
class PilotConfig:
    panel: list[PanelMember]
    forecasts_per_model: int = 1
    min_successful_share: float = 0.33
    parser: str = "openrouter/anthropic/claude-haiku-5.5"
    summarizer: str = "openrouter/anthropic/claude-haiku-5.5"
    research_sources: list[str] = field(default_factory=lambda: ["asknews", "keenable"])
    binary_min: float = 0.03
    binary_max: float = 0.97
    multiple_choice_min: float = 0.01
    max_usd_per_run: float = 3.0
    max_questions_per_run: int = 30
    dry_run_max_questions: int = 3
    max_parallel_model_calls: int = 6
    main_tournament: str | int = "auto"
    minibench_tournament: str | int = "auto"
    prices: dict[str, tuple[float, float]] = field(default_factory=dict)


def load_config(path: Path) -> PilotConfig:
    """Read bot_config.toml and check that its values make sense."""
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise ConfigError(f"Settings file not found: {path}") from e
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path.name} has a formatting mistake: {e}") from e

    panel_raw = raw.get("panel", {})
    members: list[PanelMember] = []
    for i, item in enumerate(panel_raw.get("models", []), start=1):
        if not isinstance(item, dict) or not item.get("model"):
            raise ConfigError(f"Panel model {i} needs a 'model' name.")
        extra = {k: v for k, v in item.items() if k not in ("name", "model")}
        members.append(
            PanelMember(name=str(item.get("name") or item["model"]), model=str(item["model"]), extra=extra)
        )
    if not members:
        raise ConfigError("The [panel] section lists no models.")
    names = [m.name for m in members]
    if len(set(names)) != len(names):
        raise ConfigError(f"Panel names must differ: {names}")

    helpers = raw.get("helpers", {})
    research = raw.get("research", {})
    probs = raw.get("probabilities", {})
    limits = raw.get("limits", {})
    tournaments = raw.get("tournaments", {})

    prices: dict[str, tuple[float, float]] = {}
    for model, price in raw.get("prices", {}).items():
        try:
            prices[model] = (float(price["input"]), float(price["output"]))
        except (KeyError, TypeError, ValueError) as e:
            raise ConfigError(
                f"Price for {model} needs numbers for 'input' and 'output'."
            ) from e

    cfg = PilotConfig(
        panel=members,
        forecasts_per_model=int(panel_raw.get("forecasts_per_model", 1)),
        min_successful_share=float(panel_raw.get("min_successful_share", 0.33)),
        parser=str(helpers.get("parser", PilotConfig.parser)),
        summarizer=str(helpers.get("summarizer", PilotConfig.summarizer)),
        research_sources=[str(s) for s in research.get("sources", ["asknews", "keenable"])],
        binary_min=float(probs.get("binary_min", 0.03)),
        binary_max=float(probs.get("binary_max", 0.97)),
        multiple_choice_min=float(probs.get("multiple_choice_min", 0.01)),
        max_usd_per_run=float(limits.get("max_usd_per_run", 3.0)),
        max_questions_per_run=int(limits.get("max_questions_per_run", 30)),
        dry_run_max_questions=int(limits.get("dry_run_max_questions", 3)),
        max_parallel_model_calls=int(limits.get("max_parallel_model_calls", 6)),
        main_tournament=tournaments.get("main", "auto"),
        minibench_tournament=tournaments.get("minibench", "auto"),
        prices=prices,
    )

    if cfg.forecasts_per_model < 1:
        raise ConfigError("forecasts_per_model must be 1 or more.")
    if not 0 < cfg.min_successful_share <= 1:
        raise ConfigError("min_successful_share must be above 0 and at most 1.")
    if not 0 < cfg.binary_min < cfg.binary_max < 1:
        raise ConfigError("Need 0 < binary_min < binary_max < 1.")
    if not 0 <= cfg.multiple_choice_min < 0.2:
        raise ConfigError("multiple_choice_min must be between 0 and 0.2.")
    if cfg.max_usd_per_run <= 0:
        raise ConfigError("max_usd_per_run must be more than 0.")
    if cfg.max_questions_per_run < 1 or cfg.dry_run_max_questions < 1:
        raise ConfigError("Question limits must be 1 or more.")
    if cfg.max_parallel_model_calls < 1:
        raise ConfigError("max_parallel_model_calls must be 1 or more.")
    return cfg


def register_prices(prices: dict[str, tuple[float, float]]) -> None:
    """Tell LiteLLM what each model costs, so spending can be counted and capped."""
    if not prices:
        return
    entries = {}
    for model, (usd_in, usd_out) in prices.items():
        provider = model.split("/", 1)[0] if "/" in model else "openai"
        entries[model] = {
            "input_cost_per_token": usd_in / 1_000_000,
            "output_cost_per_token": usd_out / 1_000_000,
            # Cached input is cheaper; these are the usual ratios.
            "cache_read_input_token_cost": usd_in * 0.1 / 1_000_000,
            "cache_creation_input_token_cost": usd_in * 1.25 / 1_000_000,
            "litellm_provider": provider,
            "mode": "chat",
        }
    litellm.register_model(entries)


# Which secret each kind of model name needs.
_KEY_FOR_PREFIX = {
    "openrouter/": "OPENROUTER_API_KEY",
    "anthropic/": "ANTHROPIC_API_KEY",
    "claude-": "ANTHROPIC_API_KEY",
    "gemini/": "GEMINI_API_KEY",
    "openai/": "OPENAI_API_KEY",
    "gpt-": "OPENAI_API_KEY",
    "perplexity/": "PERPLEXITY_API_KEY",
}
_PLACEHOLDERS = {"", "REPLACE_ME", "1234567890", "your-token-here", "your-api-key-here"}


def _env_is_set(name: str) -> bool:
    return (os.getenv(name) or "").strip() not in _PLACEHOLDERS


def key_needed_for(model: str) -> str | None:
    for prefix, key in _KEY_FOR_PREFIX.items():
        if model.startswith(prefix):
            return key
    return None


def missing_key_for(model: str) -> str | None:
    key = key_needed_for(model)
    if key and not _env_is_set(key):
        return key
    return None


def asknews_is_set_up() -> bool:
    return (_env_is_set("ASKNEWS_CLIENT_ID") and _env_is_set("ASKNEWS_SECRET")) or _env_is_set(
        "ASKNEWS_API_KEY"
    )


# --------------------------------------------------------------------------- #
# Alert memory: kept between runs so one fault sends one alert, not one every
# 20 minutes. On GitHub it is saved in the Actions cache (see pilot_bot.yaml).
# --------------------------------------------------------------------------- #

MAX_ATTEMPTS_PER_QUESTION = 3
MODEL_ALERT_EVERY_HOURS = 24


class AlertMemory:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, dict[str, Any]] = {"questions": {}, "models": {}}
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self.data["questions"] = dict(loaded.get("questions", {}))
                self.data["models"] = dict(loaded.get("models", {}))
        except (FileNotFoundError, ValueError, OSError):
            pass

    def failures(self, key: str) -> int:
        return int(self.data["questions"].get(key, {}).get("failures", 0))

    def note_failure(self, key: str, error: str | None) -> int:
        entry = self.data["questions"].setdefault(key, {"failures": 0})
        entry["failures"] = int(entry.get("failures", 0)) + 1
        entry["last_error"] = (error or "")[:300]
        entry["last_failed"] = datetime.now(timezone.utc).isoformat()
        return entry["failures"]

    def note_success(self, key: str) -> None:
        self.data["questions"].pop(key, None)

    def should_alert_model(self, name: str) -> bool:
        last = self.data["models"].get(name, {}).get("last_alert")
        if last:
            try:
                age = datetime.now(timezone.utc) - datetime.fromisoformat(last)
                if age.total_seconds() < MODEL_ALERT_EVERY_HOURS * 3600:
                    return False
            except ValueError:
                pass
        self.data["models"][name] = {"last_alert": datetime.now(timezone.utc).isoformat()}
        return True

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Run log
# --------------------------------------------------------------------------- #


def question_key(question: MetaculusQuestion) -> str:
    if question.id_of_post is not None:
        return str(question.id_of_post)
    if question.page_url:
        return question.page_url
    return f"text:{abs(hash(question.question_text))}"


def describe_prediction(value: Any) -> str:
    """A short, readable version of any prediction value."""
    try:
        if isinstance(value, float):
            return f"{value:.1%}"
        if isinstance(value, PredictedOptionList):
            return ", ".join(f"{o.option_name}: {o.probability:.0%}" for o in value.predicted_options)
        percentiles = getattr(value, "declared_percentiles", None)
        if percentiles:
            by_level = {round(p.percentile, 2): p.value for p in percentiles}
            low, mid, high = by_level.get(0.1), by_level.get(0.5), by_level.get(0.9)
            if mid is None and 0.4 in by_level and 0.6 in by_level:
                mid = (by_level[0.4] + by_level[0.6]) / 2
            parts = []
            if mid is not None:
                parts.append(f"median ~{mid:,.4g}")
            if low is not None and high is not None:
                parts.append(f"80% range {low:,.4g} to {high:,.4g}")
            if parts:
                return ", ".join(parts)
    except Exception:  # a log line must never break a run
        pass
    text = str(value)
    return text if len(text) <= 120 else text[:117] + "..."


def is_budget_error(exc: BaseException | None, _depth: int = 0) -> bool:
    """True if this error (or one inside it) came from the per-run spending limit."""
    if exc is None or _depth > 6:
        return False
    if type(exc).__name__ == "HardLimitExceededError" or "exceeding the hard limit" in str(exc):
        return True
    inner = list(getattr(exc, "exceptions", []) or [])
    inner += [exc.__cause__, exc.__context__]
    return any(is_budget_error(e, _depth + 1) for e in inner if e is not None)


@dataclass
class QuestionLog:
    key: str
    url: str | None
    title: str
    kind: str
    tournament: str
    research: dict[str, str] = field(default_factory=dict)
    models: list[dict[str, Any]] = field(default_factory=list)
    final: str | None = None
    cost_usd: float | None = None
    status: str = "pending"  # forecast / failed / deferred
    error: str | None = None
    published: bool = False


class RunLog:
    """Collects what happened in one run, then writes the log and the summary."""

    def __init__(self, mode: str, publish: bool, trigger: str) -> None:
        self.mode = mode
        self.publish = publish
        self.trigger = trigger
        self.started = datetime.now(timezone.utc)
        self.questions: dict[str, QuestionLog] = {}
        self.notes: list[str] = []
        self.warnings: list[str] = []
        self.problems: list[str] = []
        self.model_calls: dict[str, list[int]] = {}  # name -> [calls, failures]
        self.run_cost_usd: float = 0.0

    # -- recording ---------------------------------------------------------
    def add_question(self, question: MetaculusQuestion, tournament: str) -> QuestionLog:
        key = question_key(question)
        if key not in self.questions:
            self.questions[key] = QuestionLog(
                key=key,
                url=question.page_url,
                title=" ".join(question.question_text.split())[:140],
                kind=type(question).__name__.replace("Question", "") or "Question",
                tournament=str(tournament),
            )
        return self.questions[key]

    def entry(self, question: MetaculusQuestion) -> QuestionLog:
        return self.add_question(question, tournament="?")

    def record_research(self, question: MetaculusQuestion, source: str, outcome: str) -> None:
        self.entry(question).research[source] = outcome

    def record_model(
        self,
        question: MetaculusQuestion,
        member: PanelMember,
        seconds: float,
        prediction: Any = None,
        error: BaseException | None = None,
    ) -> None:
        stats = self.model_calls.setdefault(member.name, [0, 0])
        row: dict[str, Any] = {"model": member.name, "seconds": round(seconds, 1)}
        if error is not None and is_budget_error(error):
            row["error"] = "not run: the run's spending limit was reached"
            row["budget"] = True
        elif error is not None:
            stats[0] += 1
            stats[1] += 1
            row["error"] = f"{type(error).__name__}: {str(error)[:300]}"
        else:
            stats[0] += 1
            row["prediction"] = describe_prediction(prediction)
        self.entry(question).models.append(row)

    def record_report(self, question: MetaculusQuestion, report: ForecastReport | BaseException) -> None:
        entry = self.entry(question)
        if isinstance(report, BaseException):
            if is_budget_error(report):
                entry.status = "deferred"
                entry.error = "Run spending limit reached; the next run will try again."
            else:
                entry.status = "failed"
                entry.error = f"{type(report).__name__}: {str(report)[:500]}"
            return
        entry.status = "forecast"
        entry.final = describe_prediction(report.prediction)
        entry.cost_usd = float(report.price_estimate) if report.price_estimate is not None else None
        entry.published = self.publish

    # -- results -----------------------------------------------------------
    def failing_models(self) -> list[str]:
        return [
            name
            for name, (calls, failures) in self.model_calls.items()
            if calls >= 3 and failures / calls >= 0.5
        ]

    def counts(self) -> dict[str, int]:
        result = {"forecast": 0, "failed": 0, "deferred": 0, "pending": 0}
        for q in self.questions.values():
            result[q.status] = result.get(q.status, 0) + 1
        return result

    def healthy(self) -> bool:
        """False means the run should fail, so that GitHub emails the owner."""
        return not self.problems

    def finish(self, memory: AlertMemory | None = None) -> None:
        """Turn what happened into problems (which alert) and warnings (which don't).

        With an alert memory, a question that keeps failing alerts only on its
        first failure, and a failing model at most once a day.
        """
        for name in self.failing_models():
            calls, failures = self.model_calls[name]
            message = f"{name} failed {failures} of {calls} calls. Run the workflow in check mode."
            if memory is None or memory.should_alert_model(name):
                self.problems.append(message)
            else:
                self.warnings.append(message + " (already alerted in the last day)")
        new_failures, repeat_failures = 0, 0
        for q in self.questions.values():
            if memory is not None and q.status == "forecast":
                memory.note_success(q.key)
            if q.status != "failed":
                continue
            attempts = memory.note_failure(q.key, q.error) if memory is not None else 1
            if attempts == 1:
                new_failures += 1
            else:
                repeat_failures += 1
                if attempts >= MAX_ATTEMPTS_PER_QUESTION:
                    q.error = f"{q.error} (failed {attempts} times; the bot will stop trying)"
        if new_failures:
            self.problems.append(f"{new_failures} question(s) couldn't be forecast (see the table).")
        if repeat_failures:
            self.warnings.append(f"{repeat_failures} question(s) failed again (already alerted).")
        if self.counts()["deferred"]:
            self.warnings.append(
                "The run's spending limit was reached; remaining questions wait for the next run."
            )

    def to_markdown(self) -> str:
        counts = self.counts()
        publish = "on" if self.publish else "off (test run: nothing was sent to Metaculus)"
        lines = [
            f"## Pilot bot: {self.mode} run",
            "",
            f"Publishing: {publish}. Trigger: {self.trigger}. "
            f"Started {self.started:%Y-%m-%d %H:%M} UTC.",
            "",
            f"Forecast: {counts['forecast']} · Failed: {counts['failed']} · "
            f"Waiting for the next run: {counts['deferred']} · "
            f"Spent this run: US${self.run_cost_usd:.2f}",
            "",
        ]
        if self.problems:
            lines += ["**Problems**", ""] + [f"- {p}" for p in self.problems] + [""]
        if self.warnings:
            lines += ["**Warnings**", ""] + [f"- {w}" for w in self.warnings] + [""]
        if self.notes:
            lines += ["**Notes**", ""] + [f"- {n}" for n in self.notes] + [""]
        if self.questions:
            model_names = sorted({row["model"] for q in self.questions.values() for row in q.models})
            header = ["Question", "Type", *model_names, "Final", "Cost", "Status"]
            lines.append("| " + " | ".join(header) + " |")
            lines.append("|" + "---|" * len(header))
            for q in self.questions.values():
                title = q.title if len(q.title) <= 70 else q.title[:67] + "..."
                title = title.replace("|", "/")
                cell_title = f"[{title}]({q.url})" if q.url else title
                per_model = []
                for name in model_names:
                    rows = [r for r in q.models if r["model"] == name]
                    if not rows:
                        per_model.append("")
                    elif all(r.get("budget") for r in rows):
                        per_model.append("not run")
                    elif all("error" in r for r in rows):
                        per_model.append("failed")
                    else:
                        per_model.append("; ".join(r["prediction"] for r in rows if "prediction" in r).replace("|", "/"))
                cost = f"${q.cost_usd:.2f}" if q.cost_usd is not None else ""
                status = q.status if not q.error else f"{q.status}: {q.error[:80]}".replace("|", "/")
                lines.append(
                    "| " + " | ".join([cell_title, q.kind, *per_model, (q.final or "").replace("|", "/"), cost, status]) + " |"
                )
            lines.append("")
        return "\n".join(lines)

    def write(self, log_dir: Path) -> Path | None:
        """Write the JSON log (only when something happened) and the GitHub summary."""
        summary_path = os.getenv("GITHUB_STEP_SUMMARY")
        markdown = self.to_markdown()
        if summary_path:
            with open(summary_path, "a", encoding="utf-8") as f:
                f.write(markdown + "\n")
        log_path = None
        if self.questions or self.problems:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"run-{self.started:%Y%m%d-%H%M%S-%f}-{self.mode}.jsonl"
            with open(log_path, "w", encoding="utf-8") as f:
                for q in self.questions.values():
                    f.write(json.dumps({"type": "question", **q.__dict__}, default=str) + "\n")
                f.write(
                    json.dumps(
                        {
                            "type": "run",
                            "mode": self.mode,
                            "publish": self.publish,
                            "trigger": self.trigger,
                            "started": self.started.isoformat(),
                            "finished": datetime.now(timezone.utc).isoformat(),
                            "counts": self.counts(),
                            "run_cost_usd": round(self.run_cost_usd, 4),
                            "model_calls": self.model_calls,
                            "problems": self.problems,
                            "warnings": self.warnings,
                            "notes": self.notes,
                        }
                    )
                    + "\n"
                )
        return log_path


# --------------------------------------------------------------------------- #
# The bot
# --------------------------------------------------------------------------- #

# Which panel model the current forecast belongs to. Each forecast runs in its
# own asyncio task, so this is set per forecast.
_current_member: contextvars.ContextVar[PanelMember | None] = contextvars.ContextVar(
    "pilot_current_member", default=None
)


class PilotBot(TemplateBot):  # type: ignore[valid-type, misc]
    """The template bot with a model panel, limits, multi-source research and logging."""

    def __init__(
        self,
        cfg: PilotConfig,
        run_log: RunLog,
        panel: Sequence[PanelMember] | None = None,
        **kwargs: Any,
    ) -> None:
        self.cfg = cfg
        self.run_log = run_log
        self.panel: list[PanelMember] = list(panel if panel is not None else cfg.panel)
        if not self.panel:
            raise ConfigError("No panel model can run (check the API keys).")
        self._panel_llms = {m.name: m.make_llm() for m in self.panel}
        self._panel_limiter: asyncio.Semaphore | None = None
        self._research_limiter: asyncio.Semaphore | None = None
        kwargs.setdefault("research_reports_per_question", 1)
        kwargs.setdefault("use_research_summary_to_forecast", False)
        kwargs.setdefault("extra_metadata_in_explanation", True)
        super().__init__(
            predictions_per_research_report=len(self.panel) * cfg.forecasts_per_model,
            required_successful_predictions=cfg.min_successful_share,
            llms={
                "default": self._panel_llms[self.panel[0].name],
                "summarizer": GeneralLlm(model=cfg.summarizer),
                "researcher": "no_research",  # research is done by run_research below
                "parser": GeneralLlm(model=cfg.parser),
            },
            **kwargs,
        )

    # -- research ------------------------------------------------------------
    async def run_research(self, question: MetaculusQuestion) -> str:
        if self._research_limiter is None:  # created here, inside the running event loop
            self._research_limiter = asyncio.Semaphore(1)  # one question's research at a time
        async with self._research_limiter:
            sources = list(self.cfg.research_sources)
            results = await asyncio.gather(
                *[self._research_one(source, question) for source in sources],
                return_exceptions=True,
            )
        sections = []
        for source, result in zip(sources, results):
            if isinstance(result, BaseException):
                self.run_log.record_research(question, source, f"failed: {type(result).__name__}: {str(result)[:200]}")
                logger.warning(f"Research source {source} failed for {question.page_url}: {result}")
            elif result is None:
                self.run_log.record_research(question, source, "skipped (not set up)")
            elif not result.strip():
                self.run_log.record_research(question, source, "empty")
            else:
                self.run_log.record_research(question, source, f"ok ({len(result)} characters)")
                sections.append(f"### Research from {source}\n{result.strip()}")
        if not sections:
            self.run_log.warnings.append(
                f"No research for {question.page_url or question.question_text[:60]}; forecast without it."
            )
            return NO_RESEARCH_TEXT
        return "\n\n".join(sections)

    async def _research_one(self, source: str, question: MetaculusQuestion) -> str | None:
        if source == "asknews":
            if not asknews_is_set_up():
                return None
            return await AskNewsSearcher().call_preconfigured_version(
                "asknews/news-summaries", question.question_text
            )
        if source == "keenable":
            return await KeenableSearcher().invoke(question.question_text)
        MonetaryCostManager.raise_error_if_limit_would_be_reached()
        prompt = TemplateBot._get_research_prompt(question, source)
        return await GeneralLlm(model=source).invoke(prompt)

    # -- the panel -----------------------------------------------------------
    def get_llm(self, purpose: str = "default", guarantee_type: Any = None) -> Any:
        member = _current_member.get()
        if purpose == "default" and member is not None:
            llm = self._panel_llms[member.name]
            return llm.model if guarantee_type == "string_name" else llm
        return super().get_llm(purpose, guarantee_type)

    async def _make_prediction(self, question: MetaculusQuestion, research: str) -> ReasonedPrediction[Any]:
        notepad = await self._get_notepad(question)
        index = int(notepad.note_entries.get("pilot_next_member", 0))
        notepad.note_entries["pilot_next_member"] = index + 1
        member = self.panel[index % len(self.panel)]

        if self._panel_limiter is None:
            self._panel_limiter = asyncio.Semaphore(self.cfg.max_parallel_model_calls)
        token = _current_member.set(member)
        started = time.monotonic()
        try:
            async with self._panel_limiter:
                MonetaryCostManager.raise_error_if_limit_would_be_reached()
                result = await super()._make_prediction(question, research)
        except Exception as e:
            self.run_log.record_model(question, member, time.monotonic() - started, error=e)
            raise
        finally:
            _current_member.reset(token)
        self.run_log.record_model(question, member, time.monotonic() - started, prediction=result.prediction_value)
        return ReasonedPrediction(
            prediction_value=result.prediction_value,
            reasoning=f"*Forecaster: {member.name} ({member.model})*\n\n{result.reasoning}",
        )

    # -- combining the panel's answers ----------------------------------------
    async def _aggregate_predictions(self, predictions: list[Any], question: MetaculusQuestion) -> Any:
        if isinstance(question, BinaryQuestion):
            if not predictions:
                raise ValueError("Cannot aggregate empty list of predictions")
            average = sum(float(p) for p in predictions) / len(predictions)
            return min(self.cfg.binary_max, max(self.cfg.binary_min, average))
        aggregate = await super()._aggregate_predictions(predictions, question)
        if isinstance(question, MultipleChoiceQuestion) and isinstance(aggregate, PredictedOptionList):
            return floor_options(aggregate, self.cfg.multiple_choice_min)
        return aggregate


def floor_options(options: PredictedOptionList, floor: float) -> PredictedOptionList:
    """Give every option at least `floor` probability, then rescale to sum to 1."""
    if floor <= 0:
        return options
    raised = [max(o.probability, floor) for o in options.predicted_options]
    total = sum(raised)
    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=o.option_name, probability=p / total)
            for o, p in zip(options.predicted_options, raised)
        ]
    )


# --------------------------------------------------------------------------- #
# Check mode: are the keys and models working?
# --------------------------------------------------------------------------- #


def openrouter_balance() -> str | None:
    """Read the OpenRouter key's spending and limit (None if there's no key)."""
    if not _env_is_set("OPENROUTER_API_KEY"):
        return None
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/key",
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY'].strip()}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8")).get("data", {})
    except Exception as e:
        return f"couldn't read the OpenRouter balance ({type(e).__name__})"
    parts = []
    for label, name in (
        ("used this month", "usage_monthly"),
        ("used in total", "usage"),
        ("credit limit", "limit"),
        ("left", "limit_remaining"),
    ):
        value = data.get(name)
        if isinstance(value, (int, float)):
            parts.append(f"{label} US${value:,.2f}")
    return "OpenRouter key: " + (", ".join(parts) if parts else "no spending figures returned")


async def _ping_model(model: str) -> tuple[bool, str]:
    started = time.monotonic()
    try:
        with MonetaryCostManager() as cost:
            answer = await GeneralLlm(model=model, timeout=90, allowed_tries=1).invoke(
                "This is a connection test. Reply with the single word OK."
            )
        seconds = time.monotonic() - started
        if not answer.strip():
            return False, "empty answer"
        return True, f"answered in {seconds:.0f}s, cost US${cost.current_usage:.4f}"
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:200]}"


async def run_check(cfg: PilotConfig, run_log: RunLog) -> list[tuple[str, str, str]]:
    """Test each key, model and research source. Returns (item, result, detail) rows."""
    rows: list[tuple[str, str, str]] = []

    if not _env_is_set("METACULUS_TOKEN"):
        rows.append(("Metaculus token", "FAIL", "METACULUS_TOKEN secret is missing"))
        run_log.problems.append("METACULUS_TOKEN is missing.")
    else:
        try:
            questions = MetaculusClient().get_all_open_questions_from_tournament(TEST_TOURNAMENT)
            rows.append(("Metaculus token", "ok", f"read {len(questions)} open practice questions"))
        except Exception as e:
            rows.append(("Metaculus token", "FAIL", f"{type(e).__name__}: {str(e)[:200]}"))
            run_log.problems.append("Couldn't read questions from Metaculus with this token.")

    working = 0
    for member in cfg.panel:
        missing = missing_key_for(member.model)
        if missing:
            rows.append((f"Panel: {member.name}", "FAIL", f"{member.model}: {missing} secret is missing"))
            continue
        ok, detail = await _ping_model(member.model)
        rows.append((f"Panel: {member.name}", "ok" if ok else "FAIL", f"{member.model}: {detail}"))
        working += ok
    needed = max(1, math.ceil(cfg.min_successful_share * len(cfg.panel) - 1e-9))
    if working < len(cfg.panel):
        message = f"{len(cfg.panel) - working} of {len(cfg.panel)} panel models failed."
        (run_log.problems if working < needed else run_log.warnings).append(message)

    for label, model in (("Parser", cfg.parser), ("Summarizer", cfg.summarizer)):
        missing = missing_key_for(model)
        if missing:
            rows.append((label, "FAIL", f"{model}: {missing} secret is missing"))
            run_log.problems.append(f"The {label.lower()} model can't run.")
            continue
        ok, detail = await _ping_model(model)
        rows.append((label, "ok" if ok else "FAIL", f"{model}: {detail}"))
        if not ok:
            run_log.problems.append(f"The {label.lower()} model failed.")

    research_ok = 0
    for source in cfg.research_sources:
        if source == "asknews":
            if not asknews_is_set_up():
                rows.append(("Research: asknews", "skipped", "ASKNEWS_CLIENT_ID / ASKNEWS_SECRET not set"))
                continue
            try:
                text = await AskNewsSearcher().call_preconfigured_version(
                    "asknews/news-summaries", "Latest news about weather forecasting"
                )
                rows.append(("Research: asknews", "ok", f"{len(text)} characters"))
                research_ok += 1
            except Exception as e:
                rows.append(("Research: asknews", "FAIL", f"{type(e).__name__}: {str(e)[:200]}"))
        elif source == "keenable":
            try:
                text = await KeenableSearcher().invoke("Metaculus forecasting")
                rows.append(("Research: keenable", "ok", f"{len(text)} characters"))
                research_ok += 1
            except Exception as e:
                rows.append(("Research: keenable", "FAIL", f"{type(e).__name__}: {str(e)[:200]}"))
        else:
            ok, detail = await _ping_model(source)
            rows.append((f"Research: {source}", "ok" if ok else "FAIL", detail))
            research_ok += ok
    if research_ok == 0:
        run_log.warnings.append("No research source works; the bot would forecast without research.")

    balance = openrouter_balance()
    if balance:
        rows.append(("OpenRouter balance", "info", balance))
    return rows


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #


def resolve_tournaments(cfg: PilotConfig, mode: str) -> list[str | int]:
    client = MetaculusClient
    if mode == "test_questions":
        return [TEST_TOURNAMENT]
    main_id = client.CURRENT_AI_COMPETITION_ID if cfg.main_tournament == "auto" else cfg.main_tournament
    mini_id = client.CURRENT_MINIBENCH_ID if cfg.minibench_tournament == "auto" else cfg.minibench_tournament
    return [t for t in (main_id, mini_id) if t not in (None, "", "none", "off")]


def usable_panel(cfg: PilotConfig, run_log: RunLog) -> list[PanelMember]:
    panel = []
    for member in cfg.panel:
        missing = missing_key_for(member.model)
        if missing:
            run_log.warnings.append(f"{member.name} left out: the {missing} secret is missing.")
        else:
            panel.append(member)
    for label, model in (("parser", cfg.parser), ("summarizer", cfg.summarizer)):
        missing = missing_key_for(model)
        if missing:
            run_log.problems.append(f"The {label} model needs the {missing} secret.")
    return panel


def run_forecasts(
    cfg: PilotConfig,
    run_log: RunLog,
    mode: str,
    limit: int | None,
    memory: AlertMemory | None = None,
) -> None:
    if not _env_is_set("METACULUS_TOKEN"):
        run_log.problems.append("METACULUS_TOKEN secret is missing.")
        return
    panel = usable_panel(cfg, run_log)
    if not panel or run_log.problems:
        if not panel:
            run_log.problems.append("No panel model has its API key, so nothing can be forecast.")
        return

    bot = PilotBot(
        cfg,
        run_log,
        panel=panel,
        publish_reports_to_metaculus=run_log.publish,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=(mode != "test_questions"),
    )

    # Collect the questions first, then forecast them all in one go.
    todo: list[tuple[MetaculusQuestion, str]] = []
    for tournament in resolve_tournaments(cfg, mode):
        try:
            questions = bot.metaculus_client.get_all_open_questions_from_tournament(tournament)
        except Exception as e:
            run_log.problems.append(f"Couldn't read questions from tournament {tournament}: {e}")
            continue
        if bot.skip_previously_forecasted_questions:
            fresh = [q for q in questions if not q.already_forecasted]
            if len(fresh) != len(questions):
                run_log.notes.append(
                    f"{tournament}: skipped {len(questions) - len(fresh)} question(s) already forecast."
                )
            questions = fresh
        if memory is not None:
            given_up = [q for q in questions if memory.failures(question_key(q)) >= MAX_ATTEMPTS_PER_QUESTION]
            if given_up:
                run_log.warnings.append(
                    f"{tournament}: not trying {len(given_up)} question(s) that failed "
                    f"{MAX_ATTEMPTS_PER_QUESTION} times: "
                    + ", ".join(q.page_url or question_key(q) for q in given_up)
                )
                questions = [q for q in questions if q not in given_up]
        todo += [(q, str(tournament)) for q in questions]

    # Only a live tournament run takes the full batch. A test run (publishing
    # off) and a practice run (test_questions) take a few questions.
    live = run_log.publish and mode == "tournament"
    cap = cfg.max_questions_per_run if live else cfg.dry_run_max_questions
    if limit is not None:
        cap = min(cap, limit)
    if len(todo) > cap:
        run_log.notes.append(f"{len(todo)} questions open; this run takes the first {cap}.")
        todo = todo[:cap]
    if not todo:
        run_log.notes.append("No new questions to forecast.")
        return

    for question, tournament in todo:
        run_log.add_question(question, tournament)

    questions = [q for q, _ in todo]
    bot.skip_previously_forecasted_questions = False  # already filtered above

    async def forecast_all() -> list[ForecastReport | BaseException]:
        return await bot.forecast_questions(questions, return_exceptions=True)

    with MonetaryCostManager(cfg.max_usd_per_run) as run_cost:
        try:
            reports = asyncio.run(forecast_all())
        finally:
            run_log.run_cost_usd = run_cost.current_usage
    for question, report in zip(questions, reports):
        run_log.record_report(question, report)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the pilot forecasting bot")
    parser.add_argument("--mode", choices=["check", "test_questions", "tournament"], default="tournament")
    parser.add_argument(
        "--trigger",
        default=os.getenv("GITHUB_EVENT_NAME", "manual"),
        help="schedule, workflow_dispatch or manual (set by GitHub)",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--limit", type=int, default=None, help="forecast at most this many questions")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    publish = (os.getenv("PILOT_PUBLISH") or "").strip().lower() in PUBLISH_WORDS
    run_log = RunLog(mode=args.mode, publish=publish and args.mode != "check", trigger=args.trigger)
    memory: AlertMemory | None = None

    try:
        if args.trigger == "schedule" and not publish:
            run_log.notes.append(
                "The bot is switched off, so this scheduled run did nothing. "
                "To switch it on, set the repository variable PILOT_PUBLISH to true."
            )
        else:
            cfg = load_config(args.config)
            register_prices(cfg.prices)
            if args.mode == "check":
                rows = asyncio.run(run_check(cfg, run_log))
                run_log.notes += [f"{item}: {result} ({detail})" for item, result, detail in rows]
                for item, result, detail in rows:
                    print(f"{result.upper():8} {item}: {detail}")
            else:
                memory = AlertMemory(args.state_dir / "alerts.json")
                run_forecasts(cfg, run_log, args.mode, args.limit, memory)
    except ConfigError as e:
        run_log.problems.append(f"Settings problem: {e}")
    except Exception as e:  # keep the log and the alert even on a crash
        run_log.problems.append(f"Unexpected error: {type(e).__name__}: {e}")
        traceback.print_exc()

    run_log.finish(memory)
    if memory is not None:
        try:
            memory.save()
        except OSError as e:
            run_log.warnings.append(f"Couldn't save the alert memory: {e}")
    log_path = run_log.write(args.log_dir)
    print(run_log.to_markdown())
    if log_path:
        print(f"Log written to {log_path}")
    return 0 if run_log.healthy() else 1


if __name__ == "__main__":
    sys.exit(main())
