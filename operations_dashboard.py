"""Read-only Streamlit dashboard for local traces and usage."""

import sqlite3

import streamlit as st

from src.observability import TOKEN_FIELDS, database_path
from src.operations_loader import WINDOW_SIZE, load_operations, summarize

KINDS = {"rag": "RAG 请求", "lifecycle": "生命周期", "evaluation": "评估任务"}


def _show(value, fmt="") -> str:
    return "N/A" if value is None else format(value, fmt)


def _table(rows, alt):
    if rows:
        st.dataframe(rows, hide_index=True, alt=alt)
    else:
        st.caption("N/A")


def _overview(summary):
    st.subheader("请求概览")
    cards = st.columns(5)
    cards[0].metric("总数", summary["requests"])
    cards[1].metric("成功率", _show(summary["success_rate"], ".1%"))
    cards[2].metric("P50", _show(summary["p50"], ".2f"), help="单位为毫秒")
    cards[3].metric("P95", _show(summary["p95"], ".2f"), help="单位为毫秒")
    cards[4].metric("已报告 Token", _show(summary["tokens"], ","))
    st.caption(f'成功 {summary["successes"]} · 失败 {summary["failures"]} · '
               f'已知 Token 的请求 {summary["requests_with_tokens"]} · '
               f'这些请求的平均 Token {_show(summary["mean_tokens"], ".1f")}')


def _latency(summary):
    st.subheader("平均延迟")
    stages = summary["stage_mean"]
    values = {"总耗时": summary["total_mean"], "检索": stages.get("retrieval"),
              "重排序": stages.get("reranking"), "LLM 请求": summary["llm_mean"]}
    _table([{"阶段": label, "平均毫秒": _show(value, ".2f")} for label, value in values.items()],
           "所选范围内的平均总耗时、检索、重排序与 LLM 延迟")


def _usage(summary):
    st.subheader("模型用量")
    usage = summary["usage"]
    _table([{**row, **{key: _show(row[key], ",") for key in TOKEN_FIELDS},
             "provider": row["provider"] or "N/A", "model": row["model"] or "N/A"}
            for row in usage], "按提供方、模型和角色统计请求、失败与可用 Token")
    st.caption("按实际返回的 Token 累计。缺失用量保留为 N/A。")
    _table([{"检索模式": mode, "请求数": count} for mode, count in summary["modes"].items()],
           "各检索模式的请求数")
    if not usage:
        return
    with st.expander("费用估算"):
        selected = st.selectbox("计价范围", range(len(usage)), format_func=lambda idx: (
            f'{usage[idx]["provider"] or "N/A"} / {usage[idx]["model"] or "N/A"} / {usage[idx]["role"]}'
        ))
        input_rate = st.number_input("每百万输入 Token 单价", min_value=0.0, value=None)
        output_rate = st.number_input("每百万输出 Token 单价", min_value=0.0, value=None)
        row = usage[selected]
        if (input_rate is None or output_rate is None or row["priced_calls"] != row["calls"]):
            st.metric("估算费用", "N/A")
        else:
            cost = (row["prompt_tokens"] * input_rate + row["completion_tokens"] * output_rate) / 1_000_000
            st.metric("估算费用", f"{cost:.6f}")
        st.caption("金额采用输入单价的货币单位，不含缓存折扣和税费。")


def _errors_and_trace(traces, summary):
    st.subheader("错误")
    _table([{"类型": kind, "数量": count} for kind, count in summary["errors"].items()],
           "所选追踪范围内按错误类型统计的失败数量")
    _table([{"类型": row["error_type"], "开始时间 UTC": row["started_at"], "Trace ID": row["trace_id"]}
            for row in traces if row["error_type"]], "失败请求及可用于核查的 Trace ID")
    st.subheader("Trace 明细")
    if not traces:
        st.caption("N/A")
        return
    by_id = {row["trace_id"]: row for row in traces}
    trace_id = st.selectbox("选择 Trace", by_id, format_func=lambda key: (
        f'{by_id[key]["started_at"]} · {KINDS[by_id[key]["kind"]]} · {key}'
    ))
    trace = by_id[trace_id]
    st.caption(f'{trace["final_status"]} · 总耗时 {trace["total_duration_ms"]:.2f} ms')
    st.text(f'Request ID {trace["request_id"]}    Parent Trace {trace["parent_trace_id"] or "N/A"}')
    st.text(f'会话 {trace["session_id"] or "N/A"}    知识库 {trace["knowledge_base_id"] or "N/A"}'
            f'    检索模式 {trace["retrieval_mode"] or "N/A"}')
    _table([{"阶段": row["stage_name"], "开始时间 UTC": row["started_at"], "结束时间 UTC": row["completed_at"],
             "毫秒": f'{row["duration_ms"]:.2f}', "状态": row["status"],
             "错误类型": row["error_type"] or "N/A", "元数据": str(row["metadata"])}
            for row in trace["stages"]], "依开始顺序显示本次实际执行阶段的时间、状态与允许记录的元数据")
    if trace["error_message"]:
        st.text(trace["error_message"])


def main():
    st.set_page_config(page_title="运维看板", layout="wide")
    st.title("运维看板")
    try:
        traces, skipped = load_operations(database_path())
    except (sqlite3.Error, OSError):
        st.error("运维数据库无法读取。")
        return
    st.caption(f"最近最多 {WINDOW_SIZE:,} 条 trace。时间使用 UTC。")
    if skipped:
        st.warning(f"已跳过 {skipped} 条格式不合法的记录。")
    scope = st.selectbox("追踪类型", ("全部", *KINDS), format_func=lambda key: KINDS.get(key, key))
    selected = traces if scope == "全部" else [row for row in traces if row["kind"] == scope]
    summary = summarize(selected)
    _overview(summary)
    _latency(summary)
    _usage(summary)
    _errors_and_trace(selected, summary)


if __name__ == "__main__":
    main()
