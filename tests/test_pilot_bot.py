"""
Tests for pilot_bot.py. They replace every outside service (AI models,
Metaculus, AskNews, Keenable) with fakes, so they cost nothing and need no keys.

Run from the repository folder:
    uv run --with pytest pytest tests -q
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import main as template_main  # noqa: E402
import pilot_bot as pb  # noqa: E402
from forecasting_tools import (  # noqa: E402
    AskNewsSearcher,
    BinaryPrediction,
    BinaryQuestion,
    BinaryReport,
    GeneralLlm,
    MetaculusClient,
    MonetaryCostManager,
    MultipleChoiceQuestion,
    MultipleChoiceReport,
    PredictedOption,
    PredictedOptionList,
)
from integrations.keenable_searcher import KeenableSearcher  # noqa: E402

PANEL = {
    "A": "openrouter/test/model-a",
    "B": "openrouter/test/model-b",
    "C": "openrouter/test/model-c",
}
PARSER = "openrouter/test/parser"
SUMMARIZER = "openrouter/test/summarizer"
MAIN_ID = MetaculusClient.CURRENT_AI_COMPETITION_ID
MINI_ID = MetaculusClient.CURRENT_MINIBENCH_ID

CONFIG = f"""
[panel]
models = [
  {{ name = "A", model = "{PANEL['A']}" }},
  {{ name = "B", model = "{PANEL['B']}" }},
  {{ name = "C", model = "{PANEL['C']}" }},
]
forecasts_per_model = 1
min_successful_share = 0.33

[helpers]
parser = "{PARSER}"
summarizer = "{SUMMARIZER}"

[research]
sources = ["asknews", "keenable"]

[probabilities]
binary_min = 0.03
binary_max = 0.97
multiple_choice_min = 0.01

[limits]
max_usd_per_run = 50.0
max_questions_per_run = 30
dry_run_max_questions = 3
max_parallel_model_calls = 4

[prices]
"{PANEL['A']}" = {{ input = 1.0, output = 2.0 }}
"""


def binary_q(post_id: int, forecasted: bool = False) -> BinaryQuestion:
    return BinaryQuestion(
        question_text=f"Will test event {post_id} happen?",
        id_of_post=post_id,
        id_of_question=post_id,
        page_url=f"https://www.metaculus.com/questions/{post_id}/",
        resolution_criteria="Resolves Yes if it happens.",
        fine_print="",
        background_info="",
        already_forecasted=forecasted,
    )


def mc_q(post_id: int) -> MultipleChoiceQuestion:
    return MultipleChoiceQuestion(
        question_text="Which colour will win?",
        id_of_post=post_id,
        id_of_question=post_id,
        page_url=f"https://www.metaculus.com/questions/{post_id}/",
        resolution_criteria="The winning colour.",
        fine_print="",
        background_info="",
        options=["Red", "Blue", "Green"],
        already_forecasted=False,
    )


class World:
    """The fake outside world: what each service answers, and what was called."""

    def __init__(self) -> None:
        self.binary_answers = {PANEL["A"]: 20, PANEL["B"]: 40, PANEL["C"]: 90}
        self.mc_answers = {
            PANEL["A"]: (70, 30, 0),
            PANEL["B"]: (60, 40, 0),
            PANEL["C"]: (50, 50, 0),
        }
        self.failing_models: set[str] = set()
        self.cost_per_panel_call = 0.0
        self.calls: list[tuple[str, str]] = []
        self.published: list[int] = []
        self.questions: dict = {MAIN_ID: [], MINI_ID: [], pb.TEST_TOURNAMENT: []}
        self.asknews_fails = False
        self.keenable_fails = False
        self.metaculus_fails = False

    def forecast_calls(self) -> list[tuple[str, str]]:
        return [c for c in self.calls if "professional forecaster" in c[1]]


@pytest.fixture
def world(monkeypatch, tmp_path):
    w = World()
    monkeypatch.setenv("METACULUS_TOKEN", "fake-token")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-key")
    monkeypatch.setenv("ASKNEWS_CLIENT_ID", "fake-id")
    monkeypatch.setenv("ASKNEWS_SECRET", "fake-secret")
    for name in ("PILOT_PUBLISH", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))

    async def fake_invoke(self, prompt, system_prompt=None):
        text = str(prompt)
        w.calls.append((self.model, text))
        MonetaryCostManager.raise_error_if_limit_would_be_reached()
        if self.model in w.failing_models:
            raise RuntimeError(f"{self.model} is down")
        if "connection test" in text:
            return "OK"
        if self.model == SUMMARIZER:
            return "A short summary of the research."
        if self.model == PARSER:  # answers like a real parser model, in JSON
            body = text.split("START TEXT")[-1].split("END TEXT")[0]
            found = re.search(r"Probability:\s*(\d+(?:\.\d+)?)%", body)
            if found:
                return json.dumps({"prediction_in_decimal": float(found.group(1)) / 100})
            options = re.findall(r"^\s*(Red|Blue|Green):\s*(\d+)%", body, re.M)
            if options:
                return json.dumps(
                    {"predicted_options": [{"option_name": n, "probability": float(p) / 100} for n, p in options]}
                )
            return "<<REQUESTED TYPE WAS NOT FOUND IN TEXT>>"
        if self.model in PANEL.values():
            if w.cost_per_panel_call:
                MonetaryCostManager.increase_current_usage_in_parent_managers(w.cost_per_panel_call)
            if "The options are" in text:
                red, blue, green = w.mc_answers[self.model]
                return f"Reasoning...\nRed: {red}%\nBlue: {blue}%\nGreen: {green}%"
            return f"Some reasoning.\nProbability: {w.binary_answers[self.model]}%"
        return "Research notes from a model."

    async def fake_structure_output(text_to_structure=None, output_type=None, *args, **kwargs):
        if output_type is BinaryPrediction:
            found = re.search(r"Probability:\s*(\d+(?:\.\d+)?)%", text_to_structure)
            return BinaryPrediction(prediction_in_decimal=float(found.group(1)) / 100)
        if output_type is PredictedOptionList:
            found = re.findall(r"^(Red|Blue|Green):\s*(\d+)%", text_to_structure, re.M)
            return PredictedOptionList(
                predicted_options=[
                    PredictedOption(option_name=name, probability=float(p) / 100) for name, p in found
                ]
            )
        raise NotImplementedError(output_type)

    async def fake_asknews(self, preset, prompt):
        if w.asknews_fails:
            raise ConnectionError("AskNews is down")
        return f"AskNews articles about: {prompt[:40]}"

    async def fake_keenable(self, query):
        if w.keenable_fails:
            raise ConnectionError("Keenable is down")
        return f"Keenable results for: {query[:40]}"

    def fake_get_questions(self, tournament_id, group_question_mode="unpack_subquestions"):
        if w.metaculus_fails:
            raise PermissionError("Invalid token")
        return list(w.questions.get(tournament_id, []))

    async def fake_publish(self, metaculus_client=None):
        w.published.append(self.question.id_of_post)

    monkeypatch.setattr(GeneralLlm, "invoke", fake_invoke)
    monkeypatch.setattr(template_main, "structure_output", fake_structure_output)
    monkeypatch.setattr(AskNewsSearcher, "call_preconfigured_version", fake_asknews)
    monkeypatch.setattr(KeenableSearcher, "invoke", fake_keenable)
    monkeypatch.setattr(MetaculusClient, "get_all_open_questions_from_tournament", fake_get_questions)
    monkeypatch.setattr(BinaryReport, "publish_report_to_metaculus", fake_publish)
    monkeypatch.setattr(MultipleChoiceReport, "publish_report_to_metaculus", fake_publish)
    monkeypatch.setattr(pb, "openrouter_balance", lambda: "OpenRouter key: used this month US$1.00")

    config_path = tmp_path / "bot_config.toml"
    config_path.write_text(CONFIG, encoding="utf-8")
    w.config_path = config_path
    w.log_dir = tmp_path / "logs"
    w.state_dir = tmp_path / "state"
    w.summary_path = tmp_path / "summary.md"
    return w


def run(world: World, mode: str = "tournament", trigger: str = "workflow_dispatch", extra=()) -> int:
    return pb.main(
        [
            "--mode", mode,
            "--trigger", trigger,
            "--config", str(world.config_path),
            "--log-dir", str(world.log_dir),
            "--state-dir", str(world.state_dir),
            *extra,
        ]
    )


def read_log(world: World, which: int = -1, expect_files: int | None = 1) -> tuple[list[dict], dict]:
    files = sorted(world.log_dir.glob("*.jsonl"), key=lambda f: f.stat().st_mtime_ns)
    if expect_files is not None:
        assert len(files) == expect_files, files
    lines = [json.loads(line) for line in files[which].read_text().splitlines()]
    questions = [line for line in lines if line["type"] == "question"]
    summary = next(line for line in lines if line["type"] == "run")
    return questions, summary


# --------------------------------------------------------------------------- #


def test_finds_template_class():
    assert issubclass(pb.TemplateBot, pb.ForecastBot)
    assert pb.TemplateBot.__module__ == "main"


def test_each_panel_model_forecasts_once_and_answers_are_averaged(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    world.questions[MAIN_ID] = [binary_q(1)]
    assert run(world) == 0
    calls = world.forecast_calls()
    assert sorted(model for model, _ in calls) == sorted(PANEL.values())
    questions, summary = read_log(world)
    assert questions[0]["status"] == "forecast"
    assert questions[0]["final"] == "50.0%"  # mean of 20%, 40%, 90%
    assert {row["model"]: row["prediction"] for row in questions[0]["models"]} == {
        "A": "20.0%",
        "B": "40.0%",
        "C": "90.0%",
    }
    assert world.published == [1]
    assert summary["publish"] is True
    # Research from both sources reached the forecasters.
    prompt = calls[0][1]
    assert "AskNews articles" in prompt and "Keenable results" in prompt


def test_binary_forecasts_stay_between_3_and_97_percent(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    world.binary_answers = {m: 100 for m in PANEL.values()}
    world.questions[MAIN_ID] = [binary_q(2)]
    assert run(world) == 0
    questions, _ = read_log(world)
    assert questions[0]["final"] == "97.0%"


def test_low_binary_forecasts_are_raised_to_3_percent(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    world.binary_answers = {m: 0 for m in PANEL.values()}
    world.questions[MAIN_ID] = [binary_q(3)]
    assert run(world) == 0
    questions, _ = read_log(world)
    assert questions[0]["final"] == "3.0%"


def test_one_failing_model_is_left_out(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    world.failing_models = {PANEL["B"]}
    world.questions[MAIN_ID] = [binary_q(4)]
    assert run(world) == 0  # one failure out of one call isn't yet a pattern
    questions, summary = read_log(world)
    assert questions[0]["status"] == "forecast"
    assert questions[0]["final"] == "55.0%"  # mean of 20% and 90%
    assert summary["model_calls"]["B"] == [1, 1]


def test_model_failing_repeatedly_raises_the_alarm(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    world.failing_models = {PANEL["B"]}
    world.questions[MAIN_ID] = [binary_q(5), binary_q(6), binary_q(7)]
    assert run(world) == 1  # B failed 3 of 3 calls
    questions, summary = read_log(world)
    assert all(q["status"] == "forecast" for q in questions)
    assert any("B failed 3 of 3 calls" in p for p in summary["problems"])


def test_question_fails_when_every_model_fails(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    world.failing_models = set(PANEL.values())
    world.questions[MAIN_ID] = [binary_q(8)]
    assert run(world) == 1
    questions, summary = read_log(world)
    assert questions[0]["status"] == "failed"
    assert world.published == []
    assert "couldn't be forecast" in world.summary_path.read_text()


def test_test_run_sends_nothing_and_takes_at_most_3_questions(world):
    world.questions[MAIN_ID] = [binary_q(i) for i in range(10, 15)]
    assert run(world) == 0
    questions, summary = read_log(world)
    assert len(questions) == 3
    assert world.published == []
    assert summary["publish"] is False
    assert "nothing was sent to Metaculus" in world.summary_path.read_text()


def test_scheduled_run_does_nothing_until_switched_on(world):
    world.questions[MAIN_ID] = [binary_q(20)]
    assert run(world, trigger="schedule") == 0
    assert world.calls == []
    assert world.published == []
    assert not world.log_dir.exists()
    assert "switched off" in world.summary_path.read_text()


def test_scheduled_run_forecasts_when_switched_on_and_skips_old_questions(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "TRUE")
    world.questions[MAIN_ID] = [binary_q(21), binary_q(22, forecasted=True)]
    world.questions[MINI_ID] = [binary_q(23)]
    assert run(world, trigger="schedule") == 0
    assert sorted(world.published) == [21, 23]
    questions, summary = read_log(world)
    assert {q["key"]: q["tournament"] for q in questions} == {"21": str(MAIN_ID), "23": str(MINI_ID)}
    assert any("skipped 1 question(s) already forecast" in n for n in summary["notes"])


def test_practice_run_takes_at_most_3_questions_even_when_switched_on(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    world.questions[pb.TEST_TOURNAMENT] = [binary_q(i, forecasted=True) for i in range(40, 46)]
    world.questions[MAIN_ID] = [binary_q(49)]
    assert run(world, mode="test_questions") == 0
    # Practice questions are redone even if already forecast, and only 3 are taken.
    assert world.published == [40, 41, 42]
    questions, _ = read_log(world)
    assert {q["tournament"] for q in questions} == {pb.TEST_TOURNAMENT}


def test_question_limit_per_run(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    world.questions[MAIN_ID] = [binary_q(i) for i in range(30, 36)]
    assert run(world, extra=["--limit", "2"]) == 0
    assert len(world.published) == 2


def test_multiple_choice_options_keep_at_least_1_percent(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    world.questions[MAIN_ID] = [mc_q(40)]
    assert run(world) == 0
    questions, _ = read_log(world)
    final = dict(part.split(": ") for part in questions[0]["final"].split(", "))
    assert final["Green"] == "1%"
    assert final["Red"] == "59%"  # (70+60+50)/3 = 60%, rescaled by 1/1.01


def test_floor_options_sums_to_one():
    options = PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name="x", probability=0.995),
            PredictedOption(option_name="y", probability=0.005),
            PredictedOption(option_name="z", probability=0.0),
        ]
    )
    floored = pb.floor_options(options, 0.01)
    total = sum(o.probability for o in floored.predicted_options)
    assert abs(total - 1) < 1e-9
    assert min(o.probability for o in floored.predicted_options) > 0.0098


def test_research_survives_a_failing_source(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    world.asknews_fails = True
    world.questions[MAIN_ID] = [binary_q(50)]
    assert run(world) == 0
    questions, _ = read_log(world)
    assert questions[0]["research"]["asknews"].startswith("failed")
    assert questions[0]["research"]["keenable"].startswith("ok")
    prompt = world.forecast_calls()[0][1]
    assert "Keenable results" in prompt and "AskNews articles" not in prompt


def test_forecasts_without_research_when_every_source_fails(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    world.asknews_fails = True
    world.keenable_fails = True
    world.questions[MAIN_ID] = [binary_q(51)]
    assert run(world) == 0
    questions, summary = read_log(world)
    assert questions[0]["status"] == "forecast"
    assert "No research was available" in world.forecast_calls()[0][1]
    assert any("No research" in w for w in summary["warnings"])


def test_asknews_is_skipped_without_its_keys(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    monkeypatch.delenv("ASKNEWS_CLIENT_ID")
    monkeypatch.delenv("ASKNEWS_SECRET")
    world.questions[MAIN_ID] = [binary_q(52)]
    assert run(world) == 0
    questions, _ = read_log(world)
    assert questions[0]["research"]["asknews"] == "skipped (not set up)"


def test_model_without_its_key_is_left_out(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    config = world.config_path.read_text().replace(PANEL["C"], "anthropic/claude-test")
    world.config_path.write_text(config)
    world.binary_answers["anthropic/claude-test"] = 99
    world.questions[MAIN_ID] = [binary_q(60)]
    assert run(world) == 0
    questions, summary = read_log(world)
    assert questions[0]["final"] == "30.0%"  # A and B only
    assert any("ANTHROPIC_API_KEY" in w for w in summary["warnings"])


def test_missing_metaculus_token_fails_loudly(world, monkeypatch):
    monkeypatch.delenv("METACULUS_TOKEN")
    world.questions[MAIN_ID] = [binary_q(61)]
    assert run(world) == 1
    assert world.calls == []
    assert "METACULUS_TOKEN" in world.summary_path.read_text()


def test_spending_limit_defers_questions_to_the_next_run(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    config = world.config_path.read_text().replace("max_usd_per_run = 50.0", "max_usd_per_run = 2.5")
    world.config_path.write_text(config)
    world.cost_per_panel_call = 1.0
    world.questions[MAIN_ID] = [binary_q(70), binary_q(71), binary_q(72)]
    assert run(world) == 0  # a spending stop is expected, not an alarm
    questions, summary = read_log(world)
    statuses = sorted(q["status"] for q in questions)
    assert "deferred" in statuses
    assert statuses.count("forecast") >= 1
    assert "failed" not in statuses
    assert summary["run_cost_usd"] <= 2.5 + 1.0 * 4  # at most the parallel calls overshoot
    assert any("spending limit" in w for w in summary["warnings"])


def test_check_mode_reports_every_component(world, capsys):
    world.questions[pb.TEST_TOURNAMENT] = [binary_q(80)]
    assert run(world, mode="check") == 0
    out = capsys.readouterr().out
    for item in ("Metaculus token", "Panel: A", "Panel: B", "Panel: C", "Parser", "Summarizer", "Research: asknews", "Research: keenable", "OpenRouter balance"):
        assert item in out
    assert world.published == []
    assert world.forecast_calls() == []


def test_check_mode_fails_when_metaculus_rejects_the_token(world):
    world.metaculus_fails = True
    assert run(world, mode="check") == 1


def test_check_mode_fails_when_too_few_panel_models_work(world):
    world.failing_models = set(PANEL.values())
    assert run(world, mode="check") == 1


def test_check_mode_warns_but_passes_when_one_panel_model_fails(world):
    world.failing_models = {PANEL["A"]}
    assert run(world, mode="check") == 0
    assert "1 of 3 panel models failed" in world.summary_path.read_text()


def test_bad_settings_file_is_reported(world):
    world.config_path.write_text("[panel]\nmodels = []\n")
    assert run(world) == 1
    assert "Settings problem" in world.summary_path.read_text()


def test_prices_are_registered_for_cost_tracking():
    import litellm

    pb.register_prices({"openrouter/test/priced-model": (3.0, 15.0)})
    info = litellm.model_cost["openrouter/test/priced-model"]
    assert info["input_cost_per_token"] == pytest.approx(3e-6)
    assert info["output_cost_per_token"] == pytest.approx(15e-6)


def test_default_config_file_loads():
    cfg = pb.load_config(ROOT / "bot_config.toml")
    assert len(cfg.panel) >= 2
    assert all(m.model in cfg.prices for m in cfg.panel), "every panel model needs a price"
    assert cfg.parser in cfg.prices and cfg.summarizer in cfg.prices
    assert cfg.binary_min == 0.03 and cfg.binary_max == 0.97


def test_comment_names_the_forecasting_model(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    captured = []

    async def capture_publish(self, metaculus_client=None):
        captured.append(self.explanation)

    monkeypatch.setattr(BinaryReport, "publish_report_to_metaculus", capture_publish)
    world.questions[MAIN_ID] = [binary_q(90)]
    assert run(world) == 0
    assert captured and all(f"Forecaster: {name}" in captured[0] for name in PANEL)


def test_question_that_keeps_failing_alerts_once_then_is_dropped(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    world.failing_models = set(PANEL.values())
    world.questions[MAIN_ID] = [binary_q(100)]

    assert run(world, trigger="schedule") == 1  # first failure: alert
    assert run(world, trigger="schedule") == 0  # second: already alerted
    _, summary = read_log(world, expect_files=None)
    assert any("failed again" in w for w in summary["warnings"])
    assert run(world, trigger="schedule") == 0  # third: the bot gives up after this
    questions, _ = read_log(world, expect_files=None)
    assert "stop trying" in questions[0]["error"]

    calls_before = len(world.calls)
    assert run(world, trigger="schedule") == 0  # fourth: not tried at all
    assert len(world.calls) == calls_before
    memory = json.loads((world.state_dir / "alerts.json").read_text())
    assert memory["questions"]["100"]["failures"] == 3


def test_question_that_recovers_is_forgotten(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    world.failing_models = set(PANEL.values())
    world.questions[MAIN_ID] = [binary_q(101)]
    assert run(world, trigger="schedule") == 1
    world.failing_models = set()
    assert run(world, trigger="schedule") == 0
    assert world.published == [101]
    memory = json.loads((world.state_dir / "alerts.json").read_text())
    assert "101" not in memory["questions"]


def test_failing_model_alerts_at_most_once_a_day(world, monkeypatch):
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    world.failing_models = {PANEL["B"]}
    world.questions[MAIN_ID] = [binary_q(110), binary_q(111), binary_q(112)]
    assert run(world, trigger="schedule") == 1
    world.questions[MAIN_ID] = [binary_q(113), binary_q(114), binary_q(115)]
    assert run(world, trigger="schedule") == 0
    _, summary = read_log(world, expect_files=None)
    assert any("already alerted" in w for w in summary["warnings"])


def test_real_parsing_code_end_to_end(world, monkeypatch):
    """Same as a live run except that the network is fake: the real parsing code runs."""
    from forecasting_tools import structure_output as real_structure_output

    monkeypatch.setattr(template_main, "structure_output", real_structure_output)
    monkeypatch.setenv("PILOT_PUBLISH", "true")
    world.questions[MAIN_ID] = [binary_q(120)]
    world.questions[MINI_ID] = [mc_q(121)]
    assert run(world) == 0
    questions, _ = read_log(world)
    by_key = {q["key"]: q for q in questions}
    assert by_key["120"]["final"] == "50.0%"
    assert by_key["121"]["final"].startswith("Red: 59%")
    parser_calls = [c for c in world.calls if c[0] == PARSER]
    assert len(parser_calls) == 2 * 3 * 2  # 2 questions x 3 models x 2 validation samples
    assert sorted(world.published) == [120, 121]
