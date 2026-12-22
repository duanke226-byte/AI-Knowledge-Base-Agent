"""Validation for versioned JSONL retrieval labels."""

import json
from dataclasses import dataclass
from pathlib import Path


class DatasetError(ValueError):
    """Invalid or inconsistent evaluation labels."""


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    question: str
    relevant_sources: tuple[str, ...]
    expected_answerability: bool


@dataclass(frozen=True)
class EvaluationDataset:
    version: str
    cases: tuple[EvaluationCase, ...]


def load_dataset(path: Path) -> EvaluationDataset:
    cases = []
    identifiers = set()
    version = None
    with path.open(encoding="utf-8-sig") as stream:
        for index, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                if not isinstance(entry, dict):
                    raise ValueError("每条记录必须为 JSON 对象。")
                case_id = entry["case_id"]
                question = entry["question"]
                labels = entry["relevant_sources"]
                answerable = entry["expected_answerability"]
                row_version = entry["dataset_version"]
                if not all(isinstance(value, str) and value.strip()
                           for value in (case_id, question, row_version)):
                    raise ValueError("case_id、question 和 dataset_version 必须为非空字符串。")
                if case_id in identifiers:
                    raise ValueError("case_id 重复。")
                if version is not None and row_version != version:
                    raise ValueError("数据集版本不一致。")
                if not isinstance(labels, list) or not all(
                    isinstance(label, str) and label.strip() and
                    Path(label).name == label and "/" not in label and "\\" not in label
                    for label in labels
                ):
                    raise ValueError("relevant_sources 必须为文件名列表。")
                if len(set(labels)) != len(labels):
                    raise ValueError("relevant_sources 包含重复项。")
                if type(answerable) is not bool or answerable != bool(labels):
                    raise ValueError("expected_answerability 必须为布尔值并与标注一致。")
            except (KeyError, ValueError) as exc:
                raise DatasetError(f"第 {index} 行数据无效：{exc}") from exc
            version = row_version
            identifiers.add(case_id)
            cases.append(EvaluationCase(case_id, question, tuple(labels), answerable))
    if not cases:
        raise DatasetError("数据集为空。")
    return EvaluationDataset(version, tuple(cases))
