"""
app.py - Streamlit UI. Run with:  streamlit run app.py

Shows the agent's steps live (required by the instructions), then the answer and a chart.
"""
import altair as alt
import pandas as pd
import streamlit as st

import agents
import tools

st.set_page_config(page_title="NYC Open-Data Analyst", page_icon="🗽")
st.title("🗽 NYC Open-Data Analyst")
st.caption("Ask a civic question. Two AI agents find a dataset, query it, check the data, and answer.")

EXAMPLES = [
    "Which boroughs had the most noise complaints in 2025?",
    "How did monthly noise complaints change in 2025 compared with 2024?",
    "Which zip codes had the most rodent complaints in 2025?",
]
choice = st.selectbox("Try an example (or type your own below)", [""] + EXAMPLES)
question = st.text_input("Your question", value=choice)

if st.button("Ask", disabled=not question.strip()):
    with st.status("Agents are working...", expanded=True) as status:
        # live step trace: tools.log_step calls this every time a tool runs
        def show(step):
            label = f"**Step {step['step']} - {step['tool']}**"
            st.markdown(label)
            st.code(f"inputs: {step['inputs']}\n\n{str(step['result'])[:600]}", language="text")

        tools.STEP_HOOK = show
        try:
            result = agents.run_question(question.strip())
        finally:
            tools.STEP_HOOK = None
        status.update(label=f"Done after {result['attempts']} attempt(s)", state="complete")

    # Tools run in background threads, so Streamlit can lose their live output.
    # The saved step log is always complete, so we show the full trace here.
    with st.expander(f"Full step trace ({len(result['steps'])} steps)", expanded=result["status"] != "ok"):
        for step in result["steps"]:
            st.markdown(f"**Step {step['step']} - {step['tool']}**")
            st.code(f"inputs: {step['inputs']}\n\n{str(step['result'])[:800]}", language="text")

    if result["status"] == "ok":
        st.success(result["answer"])
        chart = result["chart"]
        if chart is not None and chart.width >= 2:
            pdf = chart.to_pandas()
            for col in pdf.columns[1:]:   # SQL may return decimals or text; make them real numbers for the chart
                pdf[col] = pd.to_numeric(pdf[col], errors="coerce")
            label = pdf.columns[0]
            pdf[label] = pdf[label].astype(str)   # zip codes and months are labels, not numbers
            x = alt.X(field=label, type="nominal", sort=None, title=label)   # keep the SQL order
            if len(pdf.columns) == 2:              # one number per label: simple bars
                value = pdf.columns[1]
                bars = alt.Chart(pdf).mark_bar().encode(x=x, y=alt.Y(field=value, type="quantitative", title=value))
            else:                                  # several numbers per label (e.g. 2024 and 2025): side-by-side bars
                long = pdf.melt(id_vars=label, var_name="series", value_name="value")
                bars = alt.Chart(long).mark_bar().encode(
                    x=x,
                    xOffset=alt.XOffset(field="series", type="nominal"),
                    y=alt.Y(field="value", type="quantitative", title="complaints"),
                    color=alt.Color(field="series", type="nominal", title=None),
                )
            st.altair_chart(bars, use_container_width=True)
            st.dataframe(pdf, use_container_width=True)
        st.caption(f"Dataset used: {result['dataset']}")
    else:
        st.error(result["answer"])
