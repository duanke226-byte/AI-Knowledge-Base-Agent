"""Reference answers joined to the unchanged retrieval dataset."""

import json
from dataclasses import dataclass
from pathlib import Path

from .dataset import DatasetError, EvaluationCase, EvaluationDataset


@dataclass(frozen=True)
class GenerationCase:
    retrieval: EvaluationCase
    reference_answer: str | None
    required_facts: tuple[str, ...]


@dataclass(frozen=True)
class GenerationDataset:
    version: str
    retrieval_version: str
    cases: tuple[GenerationCase, ...]


def load_generation_dataset(path: Path, retrieval: EvaluationDataset) -> GenerationDataset:
    expected = {case.case_id: case for case in retrieval.cases}
    cases = {}
    version = None
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("记录必须是 JSON 对象。")
            case_id = row["case_id"]
            if not isinstance(case_id, str) or case_id not in expected or case_id in cases:
                raise ValueError("case_id 不存在或重复。")
            case = expected[case_id]
            row_version = row["dataset_version"]
            if not isinstance(row_version, str) or not row_version.strip() or version not in (None, row_version):
                raise ValueError("生成数据集版本无效或不一致。")
            if row["retrieval_dataset_version"] != retrieval.version:
                raise ValueError("检索数据集版本不匹配。")
            labels = row["relevant_sources"]
            if not isinstance(labels, list) or not all(isinstance(item, str) for item in labels):
                raise ValueError("来源标注格式无效。")
            if row["expected_answerability"] is not case.expected_answerability or sorted(labels) != sorted(case.relevant_sources):
                raise ValueError("可回答性或来源与检索数据集不一致。")
            facts = row["required_facts"]
            reference = row["reference_answer"]
            if not isinstance(facts, list) or not all(isinstance(fact, str) and fact.strip() for fact in facts):
                raise ValueError("required_facts 必须是非空事实字符串列表，可为空列表。")
            if len(set(facts)) != len(facts):
                raise ValueError("required_facts 包含重复事实。")
            if case.expected_answerability:
                if not facts or not isinstance(reference, str) or not reference.strip():
                    raise ValueError("有证据题必须提供参考答案和关键事实。")
            elif reference is not None or facts:
                raise ValueError("无证据题的参考答案必须为 null，关键事实必须为空。")
        except (KeyError, ValueError) as exc:
            raise DatasetError(f"生成数据集第 {line_no} 行无效：{exc}") from exc
        version = row_version
        cases[case_id] = GenerationCase(case, reference, tuple(facts))
    missing = expected.keys() - cases.keys()
    if missing:
        raise DatasetError(f"缺少 case_id：{', '.join(sorted(missing))}")
    if version is None:
        raise DatasetError("生成数据集为空。")
    return GenerationDataset(version, retrieval.version, tuple(cases[case.case_id] for case in retrieval.cases))
