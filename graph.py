import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pwlf

st.set_page_config(page_title="Piecewise Function Generator",
                   layout="wide")

st.title("Piecewise Function Generator")

uploaded_file = st.file_uploader(
    "Upload CSV/XLS/XLSX",
    type=["csv", "xls", "xlsx"]
)

num_segments = st.number_input(
    "Number of piecewise segments",
    min_value=2,
    max_value=20,
    value=4
)

if uploaded_file is not None:

    # -------------------------
    # READ FILE
    # -------------------------
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    elif uploaded_file.name.endswith(".xls"):
        df = pd.read_excel(uploaded_file, header=None)
    else:
        df = pd.read_excel(uploaded_file)

    st.subheader("Raw Data Preview")
    st.dataframe(df.head())

    # -------------------------
    # AUTO DETECT NUMERIC COLS
    # -------------------------
    numeric_cols = []

    for col in df.columns:
        temp = pd.to_numeric(df[col], errors="coerce")
        if temp.notna().sum() > 10:
            numeric_cols.append(col)

    if len(numeric_cols) < 2:
        st.error("Could not find at least two numeric columns.")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        x_col = st.selectbox(
            "X Column",
            numeric_cols,
            index=0
        )

    with col2:
        y_col = st.selectbox(
            "Y Column",
            numeric_cols,
            index=min(1, len(numeric_cols)-1)
        )

    # -------------------------
    # CLEAN DATA
    # -------------------------
    x = pd.to_numeric(df[x_col], errors="coerce")
    y = pd.to_numeric(df[y_col], errors="coerce")

    clean = pd.DataFrame({
        "x": x,
        "y": y
    }).dropna()

    clean = clean.sort_values("x")

    x = clean["x"].values
    y = clean["y"].values

    st.write(f"Using {len(x)} valid points")

    # -------------------------
    # FIT PIECEWISE
    # -------------------------
    pwlf_model = pwlf.PiecewiseLinFit(x, y)

    breaks = pwlf_model.fit(num_segments)

    x_hat = np.linspace(x.min(), x.max(), 2000)
    y_hat = pwlf_model.predict(x_hat)

    # -------------------------
    # PLOT
    # -------------------------
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        x,
        y,
        linewidth=1,
        label="Original Data"
    )

    ax.plot(
        x_hat,
        y_hat,
        linewidth=3,
        label="Piecewise Fit"
    )

    for b in breaks[1:-1]:
        ax.axvline(
            b,
            linestyle="--",
            alpha=0.7
        )

    ax.set_xlabel(str(x_col))
    ax.set_ylabel(str(y_col))
    ax.legend()

    st.pyplot(fig)

    # -------------------------
    # BREAKPOINTS
    # -------------------------
    st.subheader("Breakpoints")

    bp_df = pd.DataFrame({
        "Breakpoint": breaks
    })

    st.dataframe(bp_df)

    # -------------------------
    # EQUATIONS
    # -------------------------
    st.subheader("Piecewise Equations")

    slopes = pwlf_model.slopes

    intercepts = []

    for i in range(len(slopes)):
        intercept = (
            pwlf_model.predict([breaks[i]])[0]
            - slopes[i] * breaks[i]
        )
        intercepts.append(intercept)

    equations = []

    for i in range(len(slopes)):

        x_start = breaks[i]
        x_end = breaks[i+1]

        m = slopes[i]
        c = intercepts[i]

        eq = f"y = {m:.6f}x + {c:.6f}"

        equations.append({
            "Segment": i + 1,
            "Range": f"{x_start:.4f} ≤ x < {x_end:.4f}",
            "Equation": eq
        })

    eq_df = pd.DataFrame(equations)

    st.dataframe(eq_df)

    # -------------------------
    # LATEX OUTPUT
    # -------------------------
    st.subheader("LaTeX Piecewise Form")

    latex_parts = []

    for i in range(len(slopes)):

        m = slopes[i]
        c = intercepts[i]

        x1 = breaks[i]
        x2 = breaks[i+1]

        latex_parts.append(
            rf"{m:.4f}x + {c:.4f}, & {x1:.2f}\le x < {x2:.2f}"
        )

    latex_string = (
        r"f(x)=\begin{cases}"
        + r"\\ ".join(latex_parts)
        + r"\end{cases}"
    )

    st.latex(latex_string)
