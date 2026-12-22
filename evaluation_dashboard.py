"""Read-only Streamlit dashboard for saved retrieval and generation reports."""

from pathlib import Path

import streamlit as st

from src.evaluation.dashboard_loader import (
    FAILURE_LABELS,
    GENERATION_METRICS,
    RETRIEVAL_METRICS,
    CaseSummary,
    RunSummary,
    scan_reports,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
NO_VALUE = "N/A"
LANGUAGES = {"zh": "中文", "en": "English", "ja": "日本語", None: NO_VALUE}
KIND_LABELS = {"retrieval": "Retrieval", "generation": "Generation", "adversarial": "Judge 对抗快照"}
LAYERS = {"Retrieval": RETRIEVAL_METRICS, "Generation": GENERATION_METRICS}


@st.cache_data(ttl=30, max_entries=4)
def _load_reports(data_dir: Path):
    return scan_reports(data_dir / "retrieval-evaluation", data_dir / "generation-evaluation")


def _display(value) -> str:
    return NO_VALUE if value is None else str(value)


def _number(value: float | None) -> str:
    return NO_VALUE if value is None else f"{value:.3f}"


def _items(values: tuple[str, ...] | None) -> str:
    if values is None:
        return NO_VALUE
    return "、".join(values) or "无"


def _run_label(run: RunSummary) -> str:
    return f"{KIND_LABELS[run.kind]} · {run.run_id} · {run.prompt_version or run.report_id}"


def _choose_run(runs: list[RunSummary], label: str, key: str) -> RunSummary | None:
    if not runs:
        st.info(f"没有可显示的 {label} 报告。")
        return None
    by_id = {run.report_id: run for run in runs}
    selected = st.selectbox(label, by_id, format_func=lambda key: _run_label(by_id[key]), key=key)
    return by_id[selected]


def _chart(labels: list[str], values: list[float | None], description: str) -> None:
    if any(value is not None for value in values):
        st.echarts_chart({
            "grid": {"left": 155, "right": 50, "top": 10, "bottom": 30},
            "tooltip": {"trigger": "axis"},
            "xAxis": {"type": "value", "min": 0, "max": 1},
            "yAxis": {"type": "category", "data": labels, "inverse": True},
            "series": [{"type": "bar", "data": values, "barMaxWidth": 19}],
        }, height=max(145, 45 + 30 * len(values)), alt=description)


def _overview(runs: list[RunSummary]) -> None:
    st.header("Overview")
    st.caption("Retrieval 评估能否找到标注来源。Generation 评估回答、引用与拒答。N/A 表示不可评估或报告未记录。")
    for layer, labels in LAYERS.items():
        st.subheader(layer)
        kind = layer.lower()
        run = _choose_run([item for item in runs if item.kind == kind], f"{layer} 报告", f"overview-{kind}")
        if run is None:
            continue
        counts = (
            {"有证据": run.answerable_cases, "无证据": run.no_evidence_cases}
            if kind == "retrieval" else {"可评估": run.evaluable_cases, "总案例": run.total_cases}
        )
        with st.container(horizontal=True):
            for label, count in counts.items():
                st.metric(label, _display(count), border=True)
        rows = []
        values = []
        for key, label in labels.items():
            metric = run.metrics.get(key)
            value = metric.value if metric else None
            values.append(value)
            rows.append({"指标": label, "得分": _number(value),
                         "有效样本": _display(metric.sample_count if metric else None)})
        st.dataframe(rows, hide_index=True, alt=f"{layer} 的各指标得分与有效样本数")
        _chart(list(labels.values()), values, f"{layer} 指标分数与可用性")
        if run.metric_definitions:
            with st.expander("指标口径"):
                for definition in run.metric_definitions.values():
                    st.text(definition)


def _retrieval_status(case: CaseSummary) -> str:
    if case.failure_categories:
        return "失败"
    if case.answerable is False:
        return "无证据"
    if case.answerable is True and case.missing_sources == ():
        return "成功"
    return NO_VALUE


def _select_case(cases: list[CaseSummary], key: str) -> CaseSummary | None:
    if not cases:
        st.info("没有符合条件的案例。")
        return None
    by_id = {case.case_id: case for case in cases}
    chosen = st.selectbox("查看案例", by_id, key=key)
    return by_id[chosen]


def _case_heading(case: CaseSummary) -> None:
    st.subheader(case.case_id)
    st.text(case.question or NO_VALUE)
    st.caption(f"语言 · {LANGUAGES.get(case.language, case.language)}")
    st.text(f"预期可回答 · {_display({True: '是', False: '否'}.get(case.answerable))}")
    st.text(f"标注来源 · {_items(case.relevant_sources)}")
    if case.failure_categories:
        st.warning(" · ".join(FAILURE_LABELS[key] for key in case.failure_categories))


def _show_retrieved(case: CaseSummary) -> None:
    st.subheader("Top-K 检索结果")
    if case.retrieved is None:
        st.caption("N/A · 报告未记录检索候选。")
        return
    if not case.retrieved:
        st.caption("本题没有检索候选。")
        return
    rows = [{
        "Chunk 名次": hit.chunk_rank, "来源名次": _display(hit.source_rank),
        "来源": hit.source_name or NO_VALUE,
        "相似度": NO_VALUE if hit.score is None else f"{hit.score:.6f}",
        "命中标注来源": _display({True: "是", False: "否"}.get(hit.hit)),
    } for hit in case.retrieved]
    st.dataframe(rows, hide_index=True, alt="原始 Chunk 排名、来源去重排名、相似度和标注命中")
    with st.expander("查看检索原文"):
        for hit in case.retrieved:
            st.text(f"#{hit.chunk_rank} · {hit.source_name or NO_VALUE} · 页码 {_display(hit.page_number)}")
            st.text(hit.text or NO_VALUE)


def _language_table(cases: tuple[CaseSummary, ...]) -> None:
    rows = []
    for language in dict.fromkeys(case.language for case in cases):
        statuses = [_retrieval_status(case) for case in cases if case.language == language]
        successful = statuses.count("成功")
        evaluated = successful + statuses.count("失败")
        rows.append({
            "语言": LANGUAGES.get(language, language), "成功": successful,
            "可评估": evaluated, "无证据": statuses.count("无证据"),
            "完整来源覆盖率": f"{successful / evaluated:.1%}" if evaluated else NO_VALUE,
        })
    if rows:
        st.dataframe(rows, hide_index=True, alt="按语言统计完整覆盖率，无证据题单列")


def _retrieval_analysis(runs: list[RunSummary]) -> None:
    st.header("Retrieval Analysis")
    run = _choose_run([item for item in runs if item.kind == "retrieval"], "Retrieval 报告", "retrieval-run")
    if run is None:
        return
    _language_table(run.cases)
    st.caption("可用 case_id 查看 en-05 和 ja-04，或按「无证据」筛选。成功表示覆盖全部标注来源。")
    with st.container(horizontal=True):
        language = st.selectbox("语言", ["全部", *dict.fromkeys(c.language for c in run.cases)],
                                format_func=lambda value: LANGUAGES.get(value, value))
        status = st.selectbox("检索结果状态", ["全部", "成功", "失败", "无证据", NO_VALUE])
        query = st.text_input("按 case_id 查询").strip().casefold()
    cases = [case for case in run.cases
             if (language == "全部" or case.language == language)
             and (status == "全部" or _retrieval_status(case) == status)
             and query in case.case_id.casefold()]
    case = _select_case(cases, "retrieval-case")
    if case:
        _case_heading(case)
        st.text(f"检索状态 · {_retrieval_status(case)}")
        st.text(f"未检索到的标注来源 · {_items(case.missing_sources)}")
        _show_retrieved(case)


def _show_generation(case: CaseSummary) -> None:
    _case_heading(case)
    st.text(f"RAG 状态 · {case.rag_status or NO_VALUE}    评估结果 · {case.outcome or NO_VALUE}")
    st.text(f"未进入 Context 的标注来源 · {_items(case.missing_sources)}")
    st.subheader("Context")
    if not case.context:
        st.caption("Context 为空。" if case.context == [] else NO_VALUE)
    for source in case.context or []:
        st.text(f"[{_display(source.get('source_id'))}] {_display(source.get('source_name'))}"
                f" · 页码 {_display(source.get('page_number'))}")
        st.text(_display(source.get("text")))
    with st.expander("查看原始检索候选"):
        _show_retrieved(case)
    st.subheader("生成回答")
    st.text(case.answer or NO_VALUE)
    st.subheader("Citation")
    if case.citations:
        st.dataframe(case.citations, hide_index=True, alt="报告记录的引用及来源定位信息")
    else:
        st.caption("无引用。" if case.citations == [] else NO_VALUE)
    if case.citation_validation:
        st.json(case.citation_validation)
    st.subheader("Judge 结果")
    st.caption("N/A（null）表示不可评估或报告未记录。")
    st.dataframe([{"指标": label, "得分": _number(case.metrics.get(key))}
                  for key, label in GENERATION_METRICS.items()],
                 hide_index=True, alt="案例的六项生成指标，保留不可评估状态")
    if case.judge_result:
        st.json(case.judge_result, expanded=1)
    else:
        st.caption(case.judge_error or "N/A · 报告无 Judge 结果。")
    if case.failures:
        st.text("报告失败标记 · " + _items(case.failures))


def _generation_analysis(runs: list[RunSummary]) -> None:
    st.header("Generation Analysis")
    run = _choose_run([item for item in runs if item.kind != "retrieval"], "Generation 报告", "generation-run")
    if run is None:
        return
    if run.kind == "adversarial":
        st.info("Judge 单题对抗快照。页面显示受控答案和原始 Context。")
    case = _select_case(list(run.cases), "generation-case")
    if case:
        _show_generation(case)


def _contrast(runs: list[RunSummary]) -> None:
    st.header("Run Comparison")
    layer = st.segmented_control("评估层", list(LAYERS), default="Retrieval")
    if layer is None:
        return
    choices = {run.report_id: run for run in runs if (run.kind == "retrieval") == (layer == "Retrieval")}
    if not choices:
        st.info("没有可比较的报告。")
        return
    selected = st.multiselect("比较运行", choices, default=list(choices)[:3],
                              format_func=lambda key: _run_label(choices[key]), key=f"compare-{layer}")
    if not selected:
        return
    labels = LAYERS[layer]
    rows = []
    chart_labels = []
    for index, key in enumerate(selected, 1):
        run = choices[key]
        label = f"{index}. {KIND_LABELS[run.kind]}"
        chart_labels.append(label)
        row = {
            "序号": index, "运行 ID": run.run_id, "报告类型": KIND_LABELS[run.kind],
            "Dataset 版本": run.dataset_version or NO_VALUE, "时间戳": run.timestamp or NO_VALUE,
            "Embedding": run.embedding_model or NO_VALUE,
            "Top-K": _display(run.top_k), "案例数": _display(run.total_cases),
        }
        if layer == "Generation":
            row.update({"Generator": "、".join(run.generator_models) or NO_VALUE,
                        "Judge": "、".join(run.judge_models) or NO_VALUE,
                        "Prompt": run.prompt_version or NO_VALUE})
        for metric_key, name in labels.items():
            metric = run.metrics.get(metric_key)
            row[name] = (_number(metric.value) + f" (n={_display(metric.sample_count)})"
                         if metric and metric.value is not None else NO_VALUE)
        rows.append(row)
    st.caption("按所选运行并列展示。比较前请核对数据集、样本数、Top-K 和 Prompt；时间戳仅来自报告。")
    st.dataframe(rows, hide_index=True, alt="各运行的来源、模型、版本、时间与指标")
    metric_key = st.selectbox("绘制指标", labels, format_func=labels.get)
    _chart(chart_labels, [choices[key].metrics[metric_key].value
                         if metric_key in choices[key].metrics else None for key in selected],
           f"{labels[metric_key]} 在所选运行之间的差异，空值留空")


def _failures(runs: list[RunSummary]) -> None:
    st.header("Failure Cases")
    category = st.selectbox("失败类型", ["全部", *FAILURE_LABELS],
                            format_func=lambda value: FAILURE_LABELS.get(value, value))
    choices = {(run.report_id, case.case_id): (run, case) for run in runs for case in run.cases
               if case.failure_categories and (category == "全部" or category in case.failure_categories)}
    if not choices:
        st.info("没有符合条件的失败案例。")
        return
    selected = st.selectbox("查看失败案例", choices,
                            format_func=lambda key: f"{key[1]} · {_run_label(choices[key][0])}")
    run, case = choices[selected]
    if run.kind == "retrieval":
        _case_heading(case)
        st.text(f"未检索到的标注来源 · {_items(case.missing_sources)}")
        _show_retrieved(case)
        st.caption("该报告覆盖检索阶段。生成回答、Citation 与 Judge 结果为 N/A。")
    else:
        _show_generation(case)


def main() -> None:
    st.set_page_config(page_title="Evaluation Dashboard", layout="wide")
    sections = {
        "Overview": _overview,
        "Retrieval Analysis": _retrieval_analysis,
        "Generation Analysis": _generation_analysis,
        "Run Comparison": _contrast,
        "Failure Cases": _failures,
    }
    with st.sidebar:
        section = st.radio("分析区域", sections)
        if st.button("刷新报告"):
            _load_reports.clear()
    st.title("Evaluation Dashboard")
    catalog = _load_reports(DATA_DIR)
    if catalog.warnings:
        st.warning(f"{len(catalog.warnings)} 条报告读取提示", title="报告检查")
        with st.expander("查看报告读取提示"):
            for warning in catalog.warnings:
                st.text(warning)
    if not catalog.runs:
        st.info("暂无可识别的历史报告。请检查 data 下的 retrieval-evaluation 和 generation-evaluation。")
        return
    sections[section](catalog.runs)


if __name__ == "__main__":
    main()
