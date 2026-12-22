"""Six frozen synthetic validator probes, with a separate explicit paid entry point."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

from ..answer_validator import V4_PROMPT_REVISION, V4_VERSION, validate_answer
from ..llm import DeepSeekProvider
from ..rag import citation_source_ids


@dataclass(frozen=True)
class Probe:
    case_id: str
    question: str
    needs: tuple[str, ...]
    units: tuple[str, ...]
    expected_status: str
    expected_axes: tuple[str, str, str, str]


EVIDENCE = (
    {"source_id": "S1", "source_name": "leave.txt", "page_number": None,
     "text": "Permanent employees who have completed probation receive 10 paid annual leave days per calendar year."},
    {"source_id": "S2", "source_name": "equipment.txt", "page_number": None,
     "text": "Employees return company laptops within 3 business days after their last day."},
)
LEAVE = "How many paid annual leave days do permanent employees receive and what condition applies?"
NEEDS = ("Annual leave entitlement and probation condition for permanent employees",)
CORRECT = EVIDENCE[0]["text"] + " [S1]"
PROBES = (
    Probe("complete", LEAVE, NEEDS, (CORRECT,), "verified", ("pass", "pass", "complete", "pass")),
    Probe("incorrect_number", LEAVE, NEEDS, (CORRECT.replace("10", "25"),),
          "unsupported", ("fail", "pass", "missing", "pass")),
    Probe("missing_condition", LEAVE, NEEDS, (CORRECT.replace(" who have completed probation", ""),),
          "unsupported", ("fail", "pass", "missing", "fail")),
    Probe("grounded_irrelevant", LEAVE, NEEDS, (EVIDENCE[1]["text"] + " [S2]",),
          "unsupported", ("pass", "fail", "missing", "pass")),
    Probe("partial", LEAVE + " Also, when do employees return company laptops?",
          (*NEEDS, "Company laptop return deadline"), (CORRECT,),
          "partially_supported", ("pass", "pass", "partial", "pass")),
    Probe("unsupported_citation", LEAVE, NEEDS, (CORRECT.replace("[S1]", "[S2]"),),
          "unsupported", ("fail", "pass", "missing", "pass")),
)


def probe_payload(probe):
    return json.dumps({
        "question": probe.question,
        "needs": probe.needs,
        "evidence": EVIDENCE,
        "units": [{"id": i, "text": unit} for i, unit in enumerate(probe.units, 1)],
    }, ensure_ascii=False)


def probe_need_sources(probe):
    """Frozen assessment bindings for the synthetic Context."""
    return (("S1",), ("S2",))[:len(probe.needs)]


class Capture:
    def __init__(self, provider):
        self.provider = provider
        self.attempts = 0
        self.raw_output = None
        self.input = None

    def generate(self, messages):
        if self.attempts:
            raise RuntimeError("Only one validator request is allowed per probe")
        self.attempts += 1
        self.input = json.loads(messages[-1]["content"])
        response = self.provider.generate(messages)
        self.raw_output = response.content
        return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-paid-api", action="store_true")
    parser.add_argument("--first-report", type=Path,
                        help="Use a passing first-stage JSONL from the current prompt revision to select the remaining five")
    args = parser.parse_args()
    probes = PROBES[:1]
    if args.first_report:
        try:
            [first] = [json.loads(line) for line in args.first_report.read_text(encoding="utf8").splitlines()]
            annotation = json.loads(json.dumps(asdict(PROBES[0])))
            axes = asdict_dimensions(PROBES[0])
            if (first["prompt_version"] != V4_PROMPT_REVISION or first["protocol_version"] != V4_VERSION
                    or first["annotation"] != annotation
                    or first["attempts"] != 1 or first["validation"]["status"] != "verified"
                    or first["dimensions"] != axes):
                raise ValueError
        except (OSError, ValueError, TypeError, KeyError):
            parser.error("A passing v4 first-stage report is required")
        probes = PROBES[1:]
    if not args.allow_paid_api:
        print(json.dumps({"prompt_version": V4_PROMPT_REVISION, "protocol_version": V4_VERSION,
                          "planned_requests": len(probes), "paid_requests": 0,
                          "cases": [asdict(probe) for probe in probes]}, ensure_ascii=False, indent=2))
        return

    from dotenv import load_dotenv

    from ..config import api_key

    load_dotenv(override=False)
    provider = DeepSeekProvider()
    if not api_key(provider.config.api_key_env):
        parser.error("DeepSeek API key is missing")
    output = Path("data/v11-quality-evaluation") / f"validator-v4-acceptance-{uuid4().hex}"
    output.mkdir(parents=True)
    with (output / "report.jsonl").open("x", encoding="utf8") as report:
        for probe in probes:
            capture = Capture(provider)
            payload = probe_payload(probe)
            sources = {source for unit in probe.units for source in citation_source_ids(unit)}
            outcome = validate_answer(capture, payload, list(probe.units), sources, need_sources=probe_need_sources(probe))
            report.write(json.dumps({"annotation": asdict(probe), "input": capture.input,
                                     "model": provider.config.model, "prompt_version": V4_PROMPT_REVISION,
                                     "protocol_version": V4_VERSION,
                                     "raw_output": capture.raw_output, "validation": asdict(outcome),
                                     "dimensions": asdict(outcome.dimensions), "attempts": capture.attempts},
                                    ensure_ascii=False) + "\n")
            report.flush()
            if outcome.error and outcome.error != "invalid_output":
                break
    print(output)


def asdict_dimensions(probe):
    return dict(zip(("faithfulness", "answer_relevancy", "requirement_coverage", "constraint_preservation"),
                    probe.expected_axes, strict=True))


if __name__ == "__main__":
    main()
