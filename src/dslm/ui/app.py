"""Streamlit dashboard: benchmark comparison, cascade/cost analysis, live playground, gateway stats, lineage.

    streamlit run src/dslm/ui/app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from dslm.config import get_config
from dslm.evaluation.cascade import simulate_cascade

cfg = get_config()
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", cfg.benchmark.output_dir))
ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", "artifacts"))
LABELS = cfg.domain.label_names
PALETTE = {"base": "#8d99ae", "finetuned": "#2a9d8f", "frontier": "#e76f51", "cascade": "#6a4c93"}

st.set_page_config(page_title="Domain SLM Ops", page_icon=None, layout="wide")


# ----------------------------- helpers -----------------------------
@st.cache_data(show_spinner=False)
def load_summary(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text())


@st.cache_data(show_spinner=False)
def load_predictions(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def api_headers(key: str) -> dict:
    return {"X-API-Key": key} if key else {}


def gw_get(path: str, base: str, key: str):
    r = requests.get(f"{base}{path}", headers=api_headers(key), timeout=10)
    r.raise_for_status()
    return r.json()


def gw_post(path: str, base: str, key: str, body: dict):
    r = requests.post(f"{base}{path}", headers=api_headers(key), json=body, timeout=120)
    r.raise_for_status()
    return r.json()


def color(k: str) -> str:
    return PALETTE.get(k, "#457b9d")


# ----------------------------- sidebar -----------------------------
st.sidebar.title("Domain SLM Ops")
st.sidebar.caption(f"{cfg.domain.name} - v{cfg.project.version}")
runs = sorted([p.name for p in RESULTS_DIR.glob("*") if (p / "summary.json").exists()], reverse=True)
if "latest" in runs:
    runs.remove("latest")
    runs.insert(0, "latest")
run_name = st.sidebar.selectbox("Benchmark run", runs) if runs else None
gateway_url = st.sidebar.text_input("Gateway URL", os.environ.get("GATEWAY_URL", "http://localhost:8000")).rstrip("/")
gateway_key = st.sidebar.text_input("Gateway API key", os.environ.get("GATEWAY_API_KEY", ""), type="password")

summary, preds = None, None
if run_name:
    sp = RESULTS_DIR / run_name / "summary.json"
    summary = load_summary(str(sp), sp.stat().st_mtime)
    pp = RESULTS_DIR / run_name / "predictions.csv"
    if pp.exists():
        preds = load_predictions(str(pp), pp.stat().st_mtime)

tab_bench, tab_cost, tab_play, tab_stats, tab_lineage = st.tabs(
    ["Benchmark", "Cascade & cost", "Playground", "Gateway stats", "Versions & lineage"]
)

# ----------------------------- Benchmark -----------------------------
with tab_bench:
    if not summary:
        st.info("No benchmark results yet. Run `make benchmark` (needs Ollama models and/or a frontier API key).")
    else:
        meta, models = summary["meta"], summary["models"]
        st.caption(
            f"Run `{meta['run_id']}` - {meta['n_samples']} held-out {meta['split']} samples - "
            f"dataset `{(meta.get('dataset_revision') or meta.get('dataset_hash') or 'local')[:12]}` - "
            f"git `{meta.get('git_sha')}` - latency hardware: {meta['platform']}"
        )
        rows = []
        for k, m in models.items():
            lo, hi = m["accuracy_ci95"]
            rows.append({
                "Model": m["display_name"], "key": k, "Accuracy": m["accuracy"], "95% CI": f"[{lo:.3f}, {hi:.3f}]",
                "Macro-F1": m["macro_f1"], "Format OK": m["format_compliance"], "Invalid": m["invalid_rate"],
                "p50 ms": m["latency_ms"]["p50"], "p95 ms": m["latency_ms"]["p95"],
                "$ / 1k req": m["cost_per_1k_usd"], "$ / correct": m["cost_per_correct_usd"], "Errors": m["errors"],
            })
        df = pd.DataFrame(rows)
        st.dataframe(
            df.drop(columns="key"), hide_index=True, use_container_width=True,
            column_config={
                "Accuracy": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
                "Macro-F1": st.column_config.NumberColumn(format="%.3f"),
                "Format OK": st.column_config.NumberColumn(format="%.2f"),
                "Invalid": st.column_config.NumberColumn(format="%.3f"),
                "p50 ms": st.column_config.NumberColumn(format="%.0f"),
                "p95 ms": st.column_config.NumberColumn(format="%.0f"),
                "$ / 1k req": st.column_config.NumberColumn(format="$%.4f"),
                "$ / correct": st.column_config.NumberColumn(format="$%.6f"),
            },
        )

        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Bar(
                x=df["Model"], y=df["Accuracy"], marker_color=[color(k) for k in df["key"]],
                error_y=dict(type="data", symmetric=False,
                             array=[models[k]["accuracy_ci95"][1] - models[k]["accuracy"] for k in df["key"]],
                             arrayminus=[models[k]["accuracy"] - models[k]["accuracy_ci95"][0] for k in df["key"]]),
            ))
            fig.update_layout(title="Accuracy with 95% Wilson CI", yaxis_range=[0, 1], height=360, margin=dict(t=50, b=10))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = go.Figure()
            for _, r in df.iterrows():
                fig.add_trace(go.Scatter(
                    x=[r["p50 ms"]], y=[r["Accuracy"]], mode="markers+text", text=[r["Model"].split(" (")[0]],
                    textposition="top center", marker=dict(size=22, color=color(r["key"])), name=r["Model"],
                    hovertemplate=f"{r['Model']}<br>p50 %{{x:.0f}} ms<br>acc %{{y:.3f}}<br>$/1k {r['$ / 1k req']:.4f}<extra></extra>",
                ))
            fig.update_layout(title="Latency (p50) vs accuracy", xaxis_title="p50 latency (ms)", yaxis_title="accuracy",
                              showlegend=False, height=360, margin=dict(t=50, b=10))
            st.plotly_chart(fig, use_container_width=True)

        f1 = go.Figure()
        for k, m in models.items():
            f1.add_trace(go.Bar(name=m["display_name"], x=LABELS, y=[m["per_class"][lab]["f1"] for lab in LABELS],
                                marker_color=color(k)))
        f1.update_layout(barmode="group", title="Per-class F1", yaxis_range=[0, 1], height=340, margin=dict(t=50, b=10))
        st.plotly_chart(f1, use_container_width=True)

        st.subheader("Confusion matrix")
        sel = st.selectbox("Model", list(models), format_func=lambda k: models[k]["display_name"])
        cm = models[sel]["confusion"]
        z, cols = cm["matrix"], cm["columns"]
        heat = go.Figure(go.Heatmap(z=z, x=cols, y=cm["labels"], text=z, texttemplate="%{text}", colorscale="Blues", showscale=False))
        heat.update_layout(xaxis_title="predicted", yaxis_title="true", yaxis_autorange="reversed", height=380, margin=dict(t=20))
        st.plotly_chart(heat, use_container_width=True)

        st.subheader("Is the difference real? (paired McNemar exact test)")
        pw = [
            {"Comparison": k.replace("__vs__", "  vs  "), "A right / B wrong": v["a_only"], "A wrong / B right": v["b_only"],
             "p-value": v["p_value"], "Verdict": "significant (p<0.05)" if v["p_value"] < 0.05 else "not significant"}
            for k, v in summary["pairwise_mcnemar"].items()
        ]
        if pw:
            st.dataframe(pd.DataFrame(pw), hide_index=True, use_container_width=True)

        if preds is not None:
            st.subheader("Error explorer")
            m_sel = st.selectbox("Model ", sorted(preds["model"].unique()), key="err_model")
            bad = preds[(preds["model"] == m_sel) & (~preds["correct"].astype(bool))]
            st.caption(f"{len(bad)} wrong / failed predictions")
            st.dataframe(bad[["id", "text", "true", "pred", "raw", "confidence", "error"]], hide_index=True, use_container_width=True)

# ----------------------------- Cascade & cost -----------------------------
with tab_cost:
    if not summary:
        st.info("Run the benchmark first.")
    else:
        models = summary["models"]
        st.subheader("Cost projection")
        c1, c2 = st.columns(2)
        volume = c1.number_input("Requests / month", min_value=1000, value=1_000_000, step=50_000)
        hit_rate = c2.slider("Expected cache hit rate", 0.0, 0.95, 0.30, 0.05,
                             help="Cache hits cost $0. Measure your real rate in the 'Gateway stats' tab.")
        proj = [{"Strategy": m["display_name"], "key": k, "Monthly cost (no cache)": m["cost_per_1k_usd"] * volume / 1000,
                 "Monthly cost (with cache)": m["cost_per_1k_usd"] * volume / 1000 * (1 - hit_rate)} for k, m in models.items()]
        sweep_rows = summary.get("cascade_sweep") or []
        pair = summary["meta"].get("cascade_pair", ["finetuned", "frontier"])
        slm_rows = fr_rows = None
        if sweep_rows and preds is not None:
            slm_rows = preds[preds["model"] == pair[0]].to_dict("records")
            fr_rows = preds[preds["model"] == pair[1]].to_dict("records")
            for r in slm_rows + fr_rows:
                for kf in ("confidence", "latency_ms"):
                    if pd.isna(r.get(kf)):
                        r[kf] = None
                r["pred"] = None if pd.isna(r.get("pred")) else r["pred"]
                r["error"] = None if pd.isna(r.get("error")) else r["error"]
            thr = st.slider("Cascade confidence threshold", 0.0, 1.0, float(cfg.serving.cascade.min_confidence), 0.01)
            cur = simulate_cascade(slm_rows, fr_rows, LABELS, thr)
            proj.append({"Strategy": f"Cascade @{thr:.2f}", "key": "cascade",
                         "Monthly cost (no cache)": cur["cost_per_1k_usd"] * volume / 1000,
                         "Monthly cost (with cache)": cur["cost_per_1k_usd"] * volume / 1000 * (1 - hit_rate)})
        pdf = pd.DataFrame(proj)
        st.dataframe(pdf.drop(columns="key"), hide_index=True, use_container_width=True,
                     column_config={c: st.column_config.NumberColumn(format="$%.2f") for c in pdf.columns[2:]})

        if sweep_rows:
            st.subheader("Cascade: how much quality do you keep as you escalate less?")
            sw = pd.DataFrame(sweep_rows)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=sw["threshold"], y=sw["accuracy"], name="accuracy", mode="lines+markers"))
            fig.add_trace(go.Scatter(x=sw["threshold"], y=sw["escalation_rate"], name="escalation rate", mode="lines+markers"))
            fig.update_layout(xaxis_title="min confidence (below -> frontier)", height=340, margin=dict(t=20))
            st.plotly_chart(fig, use_container_width=True)

            fig = go.Figure()
            for k, m in models.items():
                fig.add_trace(go.Scatter(x=[m["cost_per_1k_usd"]], y=[m["accuracy"]], mode="markers+text",
                                         text=[k], textposition="top center", marker=dict(size=16, color=color(k)), name=k))
            fig.add_trace(go.Scatter(x=sw["cost_per_1k_usd"], y=sw["accuracy"], mode="lines+markers", name="cascade sweep",
                                     line=dict(color=color("cascade")), text=[f"thr={t}" for t in sw["threshold"]]))
            fig.update_layout(title="Pareto: cost vs accuracy", xaxis_title="$ per 1k requests", yaxis_title="accuracy",
                              height=420, margin=dict(t=50))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Cascade rows are a replay over recorded predictions (no extra API calls). "
                       "If Ollama returned no logprobs, escalation is driven by invalid outputs only.")
        else:
            st.info("Cascade replay needs both the fine-tuned and frontier models in the same benchmark run.")

# ----------------------------- Playground -----------------------------
SAMPLES = [
    "Tesla shares jump 8% after record quarterly deliveries",
    "Tesla shares surge eight percent following record quarterly deliveries",
    "Tesla shares plunge 8% after record quarterly deliveries",
    "Fed holds interest rates steady, signals no cuts before September",
]
with tab_play:
    st.subheader("Live gateway playground")
    try:
        info = gw_get("/v1/models", gateway_url, gateway_key)
        modes = info["modes"]
        default = info.get("default", modes[0])
    except Exception as e:
        modes, default = [], None
        st.warning(f"Gateway not reachable at {gateway_url}: {e}")
    if modes:
        pick = st.selectbox("Example", ["(custom)"] + SAMPLES)
        text = st.text_area("Headline / tweet", value="" if pick == "(custom)" else pick, height=90)
        c1, c2 = st.columns([2, 1])
        mode = c1.selectbox("Route", modes, index=modes.index(default) if default in modes else 0)
        use_cache = c2.checkbox("Use semantic cache", value=True)
        b1, b2 = st.columns(2)
        if b1.button("Classify", type="primary", disabled=not text.strip()):
            try:
                res = gw_post("/v1/predict", gateway_url, gateway_key, {"text": text, "model": mode, "use_cache": use_cache})
                m = st.columns(5)
                m[0].metric("Label", res["label"] or "INVALID")
                m[1].metric("Served by", res["model_used"])
                cache = res["cache"]
                m[2].metric("Cache", f"{cache['kind']} ({cache['similarity']:.3f})" if cache["hit"] else "miss")
                m[3].metric("Latency", f"{res['latency_ms']:.0f} ms")
                m[4].metric("Cost", f"${res['usage']['cost_usd']:.6f}")
                st.caption(f"route: {' -> '.join(res['route'])}  |  escalated: {res['escalated']}  |  "
                           f"confidence: {res['confidence']}  |  request {res['request_id']}")
                with st.expander("Raw response"):
                    st.json(res)
            except Exception as e:
                st.error(f"Request failed: {e}")
        if b2.button("Compare all models (no cache)", disabled=not text.strip()):
            out = []
            for md in modes:
                try:
                    r = gw_post("/v1/predict", gateway_url, gateway_key, {"text": text, "model": md, "use_cache": False})
                    out.append({"Route": md, "Label": r["label"] or "INVALID", "Raw": r["raw_output"],
                                "Latency ms": r["latency_ms"], "Cost $": r["usage"]["cost_usd"]})
                except Exception as e:
                    out.append({"Route": md, "Label": "ERROR", "Raw": str(e)[:80], "Latency ms": None, "Cost $": None})
            st.dataframe(pd.DataFrame(out), hide_index=True, use_container_width=True)
        st.caption("Try the first two examples back-to-back to see a semantic cache hit, then the third: the guard "
                   "refuses to reuse the answer because 'jump' vs 'plunge' flips the sentiment.")

# ----------------------------- Gateway stats -----------------------------
with tab_stats:
    st.subheader("Production counters (from Redis)")
    if st.button("Refresh"):
        st.cache_data.clear()
    try:
        s = gw_get("/v1/stats", gateway_url, gateway_key)
        m = st.columns(4)
        m[0].metric("Requests", s["requests"])
        m[1].metric("Cache hit rate", f"{s['cache_hit_rate']:.1%}", help=f"exact {s['exact_hits']} / semantic {s['semantic_hits']}")
        m[2].metric("Escalation rate", f"{s['escalation_rate']:.1%}")
        m[3].metric("Avg latency", f"{s['avg_latency_ms']:.0f} ms")
        m = st.columns(3)
        m[0].metric("Actual spend", f"${s['cost_usd']:.4f}")
        m[1].metric("If everything hit the frontier", f"${s['frontier_equivalent_cost_usd']:.4f}")
        m[2].metric("Savings", f"{s['savings_pct']:.1f}%", f"${s['savings_usd']:.4f}")
        if s["by_model"]:
            st.bar_chart(pd.Series(s["by_model"], name="requests served"))
    except Exception as e:
        st.info(f"Stats unavailable ({e}). Start the gateway + Redis and send some traffic.")

# ----------------------------- Lineage -----------------------------
with tab_lineage:
    st.subheader("What exactly produced these numbers?")
    manifest = read_json(ARTIFACTS_DIR / "data_manifest.json")
    train = read_json(ARTIFACTS_DIR / "train_metrics.json")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Dataset**")
        if manifest:
            st.json({k: manifest.get(k) for k in ("source", "hub_repo", "hub_revision", "content_hash", "created_at", "cleaning", "splits")})
            if manifest.get("hub_repo"):
                st.markdown(f"[Open on Hugging Face](https://huggingface.co/datasets/{manifest['hub_repo']})")
        else:
            st.caption("artifacts/data_manifest.json not found (run `make data`).")
    with c2:
        st.markdown("**Training run**")
        if train:
            st.json({k: train.get(k) for k in ("base_model", "chat_family", "dataset_revision", "train_rows", "train_runtime",
                                               "train_loss", "eval_loss", "peak_gpu_mem_gb", "gpu")})
            curve = train.get("eval_loss_curve")
            if curve:
                st.line_chart(pd.Series(curve, name="eval_loss"))
        else:
            st.caption("artifacts/train_metrics.json not found (copy it from your Colab/Kaggle run).")
    st.markdown("**Model repos**")
    st.markdown(f"- Adapter: [{cfg.export.adapter_repo}](https://huggingface.co/{cfg.export.adapter_repo})\n"
                f"- GGUF: [{cfg.export.gguf_repo}](https://huggingface.co/{cfg.export.gguf_repo})\n"
                f"- Version tag: `v{cfg.project.version}`")
