import json
from pathlib import Path

from src.agent import Agent, AgentConfig
from src.data import select_portfolio
from src.llm import HeuristicClient, LLMError, LLMResponse, ToolCall


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.messages = []

    def complete(self, messages, tools, **kwargs):
        self.messages.append(messages)
        if self.responses:
            return self.responses.pop(0)
        return LLMResponse("Plus rien à faire.", [])


def call(name, arguments, call_id=None):
    return ToolCall(id=call_id or f"call_{name}", name=name, arguments=arguments)


def final_payload(ids, sufficient=True):
    return {
        "conclusion": "Le résultat technique est négatif (-4143809.36 k USD).",
        "causes": [
            {
                "description": "L'année 1989 porte la contribution la plus négative.",
                "evidence_ids": ids,
                "category": "accident_year",
            }
        ],
        "chiffres_cles": [
            {"label": "Résultat technique", "value": -4143809.36, "evidence_id": ids[0]}
        ],
        "limites": ["Le taux de frais est une hypothèse."],
        "explication_suffisante": sufficient,
    }


def portfolio_arg(portfolio):
    return {"insurer": portfolio.ref.insurer, "lob": portfolio.ref.lob}


def test_agent_accepts_a_sufficient_evidence_based_conclusion():
    portfolio = select_portfolio("State Farm Mut Grp", "ppauto")
    p = portfolio_arg(portfolio)
    history = [
        {
            "question": "Pourquoi ce résultat est-il négatif ?",
            "answer": "Les résultats récents suggèrent une pression des sinistres.",
        }
    ]
    llm = FakeLLM(
        [
            LLMResponse("Je constate les KPI.", [call("get_kpis", {"portfolio": p})]),
            LLMResponse(
                "Je décompose par année.",
                [call("drill_down", {"portfolio": p, "dimension": "accident_year"})],
            ),
            LLMResponse(
                "Je vérifie le développement.",
                [call("development_analysis", {"portfolio": p})],
            ),
            LLMResponse(
                "Je conclus.",
                [call("submit_conclusion", final_payload(["EV-0001", "EV-0002", "EV-0003"]))],
            ),
        ]
    )
    run = Agent(
        portfolio,
        llm,
        config=AgentConfig(max_iterations=8, save_trace=False),
        question="Quelles années contribuent le plus à la perte ?",
        conversation_history=history,
    ).run()

    assert run.final is not None
    assert run.stop_reason == "sufficient"
    assert run.iterations == 4
    assert len(run.trace["entries"]) >= 7
    assert [entry["kind"] for entry in run.trace["entries"]].count("tool") == 3
    assert all(entry["kind"] != "thought" for entry in run.trace["entries"])
    assert llm.messages[0][1] == {"role": "user", "content": history[0]["question"]}
    assert llm.messages[0][2]["role"] == "assistant"
    assert "contexte et non comme preuve" in llm.messages[0][2]["content"]
    assert llm.messages[0][3]["content"].endswith(
        "Question actuelle: Quelles années contribuent le plus à la perte ?\nCommence l'investigation."
    )


def test_agent_rejects_a_conclusion_with_one_evidence_then_recovers():
    portfolio = select_portfolio("State Farm Mut Grp", "ppauto")
    p = portfolio_arg(portfolio)
    llm = FakeLLM(
        [
            LLMResponse("KPI.", [call("get_kpis", {"portfolio": p})]),
            LLMResponse("Conclusion trop tôt.", [call("submit_conclusion", final_payload(["EV-0001"]))]),
            LLMResponse(
                "J'ajoute une preuve.",
                [call("drill_down", {"portfolio": p, "dimension": "accident_year"})],
            ),
            LLMResponse(
                "Conclusion corrigée.",
                [call("submit_conclusion", final_payload(["EV-0001", "EV-0002"]))],
            ),
        ]
    )
    run = Agent(portfolio, llm, config=AgentConfig(max_iterations=8, save_trace=False)).run()

    assert run.final is not None
    assert run.iterations == 4
    assert any(
        entry["kind"] == "error" and "Conclusion refusée" in entry["content"]
        for entry in run.trace["entries"]
    )


def test_agent_detects_repeated_calls():
    portfolio = select_portfolio("State Farm Mut Grp", "ppauto")
    p = portfolio_arg(portfolio)
    llm = FakeLLM(
        [
            LLMResponse("KPI.", [call("get_kpis", {"portfolio": p})]),
            LLMResponse("Encore les KPI.", [call("get_kpis", {"portfolio": p})]),
            LLMResponse(
                "Décomposition.",
                [call("drill_down", {"portfolio": p, "dimension": "accident_year"})],
            ),
            LLMResponse(
                "Conclusion.",
                [call("submit_conclusion", final_payload(["EV-0001", "EV-0002"]))],
            ),
        ]
    )
    run = Agent(portfolio, llm, config=AgentConfig(max_iterations=8, save_trace=False)).run()

    assert run.final is not None
    assert any(
        entry["kind"] == "tool" and entry["ok"] is False and "anti-boucle" in entry["summary"]
        for entry in run.trace["entries"]
    )


def test_agent_stops_at_max_iterations_without_valid_conclusion():
    portfolio = select_portfolio("State Farm Mut Grp", "ppauto")
    p = portfolio_arg(portfolio)
    llm = FakeLLM(
        [
            LLMResponse("KPI.", [call("get_kpis", {"portfolio": p})]),
            LLMResponse("KPI.", [call("get_kpis", {"portfolio": p})]),
            LLMResponse("KPI.", [call("get_kpis", {"portfolio": p})]),
        ]
    )
    run = Agent(portfolio, llm, config=AgentConfig(max_iterations=3, save_trace=False)).run()

    assert run.final is None
    assert run.stop_reason == "max_iterations"
    assert run.iterations == 3
    assert run.error


def test_tool_error_is_an_observation_and_agent_can_recover():
    portfolio = select_portfolio("State Farm Mut Grp", "ppauto")
    p = portfolio_arg(portfolio)
    llm = FakeLLM(
        [
            LLMResponse("KPI.", [call("get_kpis", {"portfolio": p})]),
            LLMResponse(
                "Mauvaise dimension.",
                [call("drill_down", {"portfolio": p, "dimension": "calendar_year"})],
            ),
            LLMResponse(
                "Bonne dimension.",
                [call("drill_down", {"portfolio": p, "dimension": "accident_year"})],
            ),
            LLMResponse(
                "Conclusion.",
                [call("submit_conclusion", final_payload(["EV-0001", "EV-0002"]))],
            ),
        ]
    )
    run = Agent(portfolio, llm, config=AgentConfig(max_iterations=8, save_trace=False)).run()

    assert run.final is not None
    assert any(
        entry["kind"] == "tool" and entry["ok"] is False and "dimension" in entry["summary"]
        for entry in run.trace["entries"]
    )


def test_llm_error_stops_cleanly():
    portfolio = select_portfolio("State Farm Mut Grp", "ppauto")

    class BrokenLLM:
        def complete(self, *args, **kwargs):
            raise LLMError("provider down")

    run = Agent(portfolio, BrokenLLM(), config=AgentConfig(save_trace=False)).run()
    assert run.final is None
    assert run.stop_reason == "llm_error"
    assert "provider down" in run.error


def test_trace_is_saved_as_json(tmp_path):
    portfolio = select_portfolio("State Farm Mut Grp", "ppauto")
    p = portfolio_arg(portfolio)
    llm = FakeLLM(
        [
            LLMResponse("KPI.", [call("get_kpis", {"portfolio": p})]),
            LLMResponse(
                "Décomposition.",
                [call("drill_down", {"portfolio": p, "dimension": "accident_year"})],
            ),
            LLMResponse(
                "Conclusion.",
                [call("submit_conclusion", final_payload(["EV-0001", "EV-0002"]))],
            ),
        ]
    )
    run = Agent(
        portfolio,
        llm,
        config=AgentConfig(max_iterations=8, save_trace=True, trace_dir=str(tmp_path)),
    ).run()

    assert run.trace_path is not None
    path = Path(run.trace_path)
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["final"]["conclusion"]
    assert data["stop_reason"] == "sufficient"
    assert data["portfolio"]["insurer"] == "State Farm Mut Grp"
    assert data["trace_path"] == str(path)


def test_offline_heuristic_completes_the_full_loop():
    portfolio = select_portfolio("State Farm Mut Grp", "ppauto")
    run = Agent(
        portfolio,
        HeuristicClient(),
        config=AgentConfig(max_iterations=8, save_trace=False),
    ).run()

    assert run.final is not None, run.error
    assert run.stop_reason == "sufficient"
    assert run.iterations <= 8
    assert run.final["causes"]
    assert len(run.final["hypotheses"]) >= 6
    cited = {evidence_id for item in run.final["hypotheses"] for evidence_id in item["evidence_ids"]}
    assert len(cited) >= 5
    assert run.verification["sourced"] is True
    kinds = [entry["kind"] for entry in run.trace["entries"]]
    assert "reasoning" in kinds
    assert all(entry["content"] for entry in run.trace["entries"] if entry["kind"] == "tool")


def test_agent_callbacks_receive_entries_and_tool_results():
    portfolio = select_portfolio("State Farm Mut Grp", "ppauto")
    p = portfolio_arg(portfolio)
    entries = []
    tools = []
    llm = FakeLLM(
        [
            LLMResponse("KPI.", [call("get_kpis", {"portfolio": p})]),
            LLMResponse(
                "Décomposition.",
                [call("drill_down", {"portfolio": p, "dimension": "accident_year"})],
            ),
            LLMResponse(
                "Conclusion.",
                [call("submit_conclusion", final_payload(["EV-0001", "EV-0002"]))],
            ),
        ]
    )
    run = Agent(
        portfolio,
        llm,
        config=AgentConfig(
            max_iterations=8,
            save_trace=False,
            on_entry=entries.append,
            on_tool=tools.append,
        ),
    ).run()

    assert run.final is not None
    assert any(entry["kind"] == "tool" for entry in entries)
    assert any(entry["kind"] == "final" for entry in entries)
    assert [tool["evidence_id"] for tool in tools] == ["EV-0001", "EV-0002"]
    assert all(tool["ok"] for tool in tools)
