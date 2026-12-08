"""
iPOS Revenue Sensitivity Analysis — Presentation-Grade Interactive UX (v3)
Calculus for Data Science | 3D Surface, Gradient, Jacobian, Hessian & Taylor App

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# 1. PAGE CONFIG & PRESENTATION-GRADE CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="iPOS Revenue Sensitivity | Multivariable Calculus",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Color palette aligned with the slide deck
TEAL_DARK = "#0F4C5C"
TEAL_MID = "#1F6F82"
TEAL_LIGHT = "#E6F2F5"
AMBER = "#D97706"
AMBER_LIGHT = "#FEF3C7"
CORAL = "#C84B31"
CORAL_LIGHT = "#FEECE8"
SLATE_DARK = "#0F172A"
SLATE_MUTED = "#475569"
BORDER_LIGHT = "#E2E8F0"
GREEN = "#15803D"
GREEN_LIGHT = "#DCFCE7"

st.markdown(
    f"""
    <style>
    /* Clean page spacing for projector & laptop screens */
    .block-container {{
        padding-top: 3.15rem;
        padding-bottom: 1.5rem;
        max-width: 1440px;
    }}

    /* Hide heading anchor links for cleaner presentation slides */
    [data-testid="stHeaderActionElements"] {{
        display: none !important;
    }}

    /* Header banner */
    .hero-bar {{
        background: linear-gradient(135deg, {TEAL_DARK} 0%, #165B6D 100%);
        color: #FFFFFF;
        padding: 0.78rem 1.2rem;
        border-radius: 11px;
        margin-bottom: 0.65rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.6rem;
    }}
    .hero-title {{
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        margin: 0;
        line-height: 1.2;
    }}
    .hero-sub {{
        font-size: 0.84rem;
        color: #CBE4EA;
        margin-top: 0.18rem;
    }}
    .state-pill {{
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.26);
        border-radius: 999px;
        padding: 0.36rem 0.85rem;
        font-size: 0.82rem;
        font-weight: 500;
        color: #FFFFFF;
        white-space: nowrap;
    }}

    /* High-contrast KPI Cards (projector-friendly, no clipping) */
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.6rem;
        margin-bottom: 0.65rem;
    }}
    @media (max-width: 1050px) {{
        .kpi-grid {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
    }}
    .kpi-card {{
        background: #FFFFFF;
        border: 1px solid {BORDER_LIGHT};
        border-top: 4px solid {TEAL_DARK};
        border-radius: 9px;
        padding: 0.56rem 0.82rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }}
    .kpi-card.amber {{ border-top-color: {AMBER}; }}
    .kpi-card.coral {{ border-top-color: {CORAL}; }}
    .kpi-card.green {{ border-top-color: {GREEN}; }}
    .kpi-card.slate {{ border-top-color: {SLATE_DARK}; }}

    .kpi-label {{
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {SLATE_MUTED};
        margin-bottom: 0.14rem;
    }}
    .kpi-val {{
        font-size: 1.3rem;
        font-weight: 700;
        color: {SLATE_DARK};
        line-height: 1.15;
    }}
    .kpi-delta {{
        font-size: 0.77rem;
        font-weight: 600;
        margin-top: 0.16rem;
        color: {SLATE_MUTED};
    }}
    .kpi-delta.pos {{ color: {GREEN}; }}
    .kpi-delta.neg {{ color: {CORAL}; }}
    .kpi-delta.amber {{ color: {AMBER}; }}

    /* Dynamic takeaway bar at top of each tab */
    .takeaway-bar {{
        background: #F8FAFC;
        border: 1px solid {BORDER_LIGHT};
        border-left: 4px solid {TEAL_DARK};
        border-radius: 8px;
        padding: 0.52rem 0.9rem;
        margin-bottom: 0.65rem;
        font-size: 0.88rem;
        color: {SLATE_DARK};
        line-height: 1.4;
    }}

    /* Clean formula & insight cards (pure HTML, no broken raw LaTeX) */
    .card-box {{
        background: #F8FAFC;
        border: 1px solid {BORDER_LIGHT};
        border-left: 4px solid {TEAL_DARK};
        border-radius: 8px;
        padding: 0.8rem 1rem;
        font-size: 0.87rem;
        line-height: 1.55;
        color: {SLATE_DARK};
        margin-bottom: 0.75rem;
    }}
    .card-box.amber {{
        background: #FFFBEB;
        border-left-color: {AMBER};
    }}
    .card-title {{
        font-weight: 700;
        font-size: 0.9rem;
        margin-bottom: 0.35rem;
        color: {SLATE_DARK};
    }}

    /* Surface legend pills above 3D chart */
    .legend-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-bottom: 0.45rem;
    }}
    .legend-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid {BORDER_LIGHT};
        background: #FFFFFF;
        color: {SLATE_DARK};
    }}
    .dot {{
        width: 10px;
        height: 10px;
        border-radius: 50%;
        display: inline-block;
    }}

    /* Sidebar polish — fits all controls without scrolling on 900px displays */
    section[data-testid="stSidebar"] .block-container {{
        padding-top: 0.65rem;
        padding-bottom: 0.75rem;
    }}
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
        gap: 0.42rem;
    }}
    section[data-testid="stSidebar"] hr {{
        margin: 0.28rem 0 !important;
    }}
    .sidebar-summary {{
        background: {TEAL_LIGHT};
        border: 1px solid #B8D9E1;
        border-radius: 8px;
        padding: 0.5rem 0.7rem;
        font-size: 0.8rem;
        color: {TEAL_DARK};
        margin-top: 0.15rem;
        margin-bottom: 0.35rem;
        line-height: 1.4;
    }}

    /* Tab bar readability */
    button[data-baseweb="tab"] {{
        font-size: 0.92rem !important;
        font-weight: 600 !important;
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_signed_usd(val, decimals=2, html=False):
    """Format signed dollar amounts cleanly as +$12.34 or -$12.34."""
    sign = "+" if val >= 0 else "-"
    dollar = "&#36;" if html else "$"
    return f"{sign}{dollar}{abs(val):,.{decimals}f}"


# ---------------------------------------------------------------------------
# 2. CORE MATHEMATICAL MODEL (ANALYTICAL & NUMERICAL)
# ---------------------------------------------------------------------------
def demand_Q(p, d, a):
    """Daily units sold: Q(p, d, a) = 120 - 3p + 100d + 20*sqrt(a)."""
    return 120.0 - 3.0 * p + 100.0 * d + 20.0 * np.sqrt(a)


def revenue_R(p, d, a):
    """Daily revenue: R(p, d, a) = p * (1 - d) * Q(p, d, a)."""
    return p * (1.0 - d) * demand_Q(p, d, a)


def grad_Q(p, d, a):
    """Analytical gradient of Q with respect to (p, d, a)."""
    return np.array([-3.0, 100.0, 10.0 / np.sqrt(a)], dtype=float)


def grad_R(p, d, a):
    """Analytical gradient of R with respect to (p, d, a)."""
    Q = demand_Q(p, d, a)
    R_p = (1.0 - d) * (Q - 3.0 * p)
    R_d = p * (-Q + 100.0 * (1.0 - d))
    R_a = p * (1.0 - d) * (10.0 / np.sqrt(a))
    return np.array([R_p, R_d, R_a], dtype=float)


def jacobian_F(p, d, a):
    """2x3 Jacobian matrix of F(p, d, a) = [Q, R]^T."""
    return np.vstack([grad_Q(p, d, a), grad_R(p, d, a)])


def hessian_R(p, d, a):
    """3x3 symmetric Hessian matrix of R(p, d, a)."""
    Q = demand_Q(p, d, a)
    R_pp = -6.0 * (1.0 - d)
    R_pd = -(Q - 3.0 * p) + 100.0 * (1.0 - d)
    R_pa = (1.0 - d) * (10.0 / np.sqrt(a))
    R_dd = -200.0 * p
    R_da = -p * (10.0 / np.sqrt(a))
    R_aa = p * (1.0 - d) * (-5.0 * (a ** -1.5))

    return np.array(
        [
            [R_pp, R_pd, R_pa],
            [R_pd, R_dd, R_da],
            [R_pa, R_da, R_aa],
        ],
        dtype=float,
    )


def numerical_grad_R(p, d, a, eps=1e-6):
    """Central finite-difference verification of grad_R."""
    x = np.array([p, d, a], dtype=float)
    g = np.zeros(3, dtype=float)
    for i in range(3):
        step = np.zeros(3)
        step[i] = eps
        g[i] = (revenue_R(*(x + step)) - revenue_R(*(x - step))) / (2.0 * eps)
    return g


def numerical_hessian_R(p, d, a, eps=1e-5):
    """Central finite-difference verification of hessian_R."""
    x = np.array([p, d, a], dtype=float)
    H = np.zeros((3, 3), dtype=float)
    for i in range(3):
        step = np.zeros(3)
        step[i] = eps
        g_plus = grad_R(*(x + step))
        g_minus = grad_R(*(x - step))
        H[:, i] = (g_plus - g_minus) / (2.0 * eps)
    return 0.5 * (H + H.T)


def taylor_eval(x0, h):
    """Evaluate exact revenue, 1st-order Taylor, 2nd-order Taylor, and curvature breakdown."""
    R0 = float(revenue_R(*x0))
    g0 = grad_R(*x0)
    H0 = hessian_R(*x0)

    linear_term = float(g0 @ h)
    # Split 2nd-order term into diagonal (diminishing returns) vs off-diagonal (interactions)
    diag_quad = float(0.5 * np.sum(np.diag(H0) * (h ** 2)))
    quad_term = float(0.5 * (h @ H0 @ h))
    inter_quad = quad_term - diag_quad

    t1 = R0 + linear_term
    t2 = R0 + linear_term + quad_term
    exact = float(revenue_R(*(x0 + h)))

    err_t1 = abs(exact - t1)
    err_t2 = abs(exact - t2)
    pct_err_t1 = (err_t1 / abs(exact) * 100.0) if exact != 0 else 0.0
    pct_err_t2 = (err_t2 / abs(exact) * 100.0) if exact != 0 else 0.0
    err_reduction = ((1.0 - err_t2 / err_t1) * 100.0) if err_t1 > 1e-9 else 0.0

    return {
        "R0": R0,
        "linear_term": linear_term,
        "quad_term": quad_term,
        "diag_quad": diag_quad,
        "inter_quad": inter_quad,
        "t1": t1,
        "t2": t2,
        "exact": exact,
        "err_t1": err_t1,
        "err_t2": err_t2,
        "pct_err_t1": pct_err_t1,
        "pct_err_t2": pct_err_t2,
        "err_reduction": err_reduction,
    }


@st.cache_data
def generate_ipos_dataset(n_days=60, seed=42):
    """Generate a realistic 60-day iPOS transaction log around the demand function."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-10-01", periods=n_days, freq="D")
    p = np.round(rng.uniform(16.0, 25.0, size=n_days), 2)
    d = np.round(rng.uniform(0.02, 0.22, size=n_days), 3)
    a = np.round(rng.uniform(1.5, 7.5, size=n_days), 2)

    true_Q = demand_Q(p, d, a)
    noise = rng.normal(0.0, 2.8, size=n_days)
    obs_Q = np.maximum(np.round(true_Q + noise), 10).astype(int)
    obs_R = np.round(p * (1.0 - d) * obs_Q, 2)

    df = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Price ($)": p,
            "Discount Rate": d,
            "Ad Spend ($100s)": a,
            "Units Sold (Q)": obs_Q,
            "Daily Revenue ($)": obs_R,
        }
    )

    X = np.column_stack([np.ones(n_days), p, d, np.sqrt(a)])
    beta_hat, _, _, _ = np.linalg.lstsq(X, obs_Q, rcond=None)
    pred_Q = X @ beta_hat
    pred_R = p * (1.0 - d) * pred_Q

    r2_Q = 1.0 - np.sum((obs_Q - pred_Q) ** 2) / np.sum((obs_Q - np.mean(obs_Q)) ** 2)
    r2_R = 1.0 - np.sum((obs_R - pred_R) ** 2) / np.sum((obs_R - np.mean(obs_R)) ** 2)

    df["Fitted Revenue ($)"] = np.round(pred_R, 2)
    df["Residual ($)"] = np.round(obs_R - pred_R, 2)
    return df, beta_hat, r2_Q, r2_R


# ---------------------------------------------------------------------------
# 3. SESSION STATE & STORY PRESETS
# ---------------------------------------------------------------------------
PRESETS = {
    "Slide Small Step": {
        "vals": (20.0, 10.0, 4.0, 1.0, -2.0, 1.0),
        "desc": "Matches Slide Deck: +\\$1 price, -2% discount, +\\$100 ads. Small move where T1 is close and T2 is near-exact.",
    },
    "Large Campaign": {
        "vals": (20.0, 10.0, 4.0, 5.0, 8.0, 3.0),
        "desc": "Big shift (+\\$5 price, +8% discount, +\\$300 ads). Linear T1 misses badly; Hessian curvature fixes it.",
    },
    "Discount Trap": {
        "vals": (20.0, 10.0, 4.0, 0.0, 10.0, 2.0),
        "desc": "Heavy promo (+10% discount, +\\$200 ads). Shows discount-ad cannibalization (R_da = -100).",
    },
    "Optimal Push": {
        "vals": (20.0, 10.0, 4.0, 3.0, -5.0, 2.0),
        "desc": "Follows gradient direction (+\\$3 price, -5% discount, +\\$200 ads) to climb the revenue surface.",
    },
}

DEFAULTS = {
    "p0": 20.0,
    "d0_pct": 10.0,
    "a0": 4.0,
    "dp": 1.0,
    "dd_pct": -2.0,
    "da": 1.0,
    "active_preset": "Slide Small Step",
}

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def apply_preset(name):
    p0, d0_pct, a0, dp, dd_pct, da = PRESETS[name]["vals"]
    st.session_state["p0"] = p0
    st.session_state["d0_pct"] = d0_pct
    st.session_state["a0"] = a0
    st.session_state["dp"] = dp
    st.session_state["dd_pct"] = dd_pct
    st.session_state["da"] = da
    st.session_state["active_preset"] = name


def follow_gradient_step():
    """Set perturbation h to a practical step aligned with the current gradient ∇R."""
    x0_cur = np.array(
        [st.session_state["p0"], st.session_state["d0_pct"] / 100.0, st.session_state["a0"]]
    )
    g = grad_R(*x0_cur)
    # Practical step sizes aligned with signs/magnitudes of gradient components
    st.session_state["dp"] = float(np.clip(np.round(np.sign(g[0]) * 2.0, 1), -8.0, 8.0))
    st.session_state["dd_pct"] = float(np.clip(np.round(np.sign(g[1]) * 4.0, 0), -15.0, 15.0))
    st.session_state["da"] = float(np.clip(np.round(np.sign(g[2]) * 1.5, 1), -3.0, 5.0))
    st.session_state["active_preset"] = "Custom (Steepest Ascent)"


def reset_step():
    st.session_state["dp"] = 0.0
    st.session_state["dd_pct"] = 0.0
    st.session_state["da"] = 0.0
    st.session_state["active_preset"] = "Zero Step (Baseline)"


# ---------------------------------------------------------------------------
# 4. SIDEBAR: COMPACT, SCROLL-FREE PRESENTATION CONTROLS
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Campaign Simulator")

    st.markdown("**1. Presentation Presets**")
    b1, b2 = st.columns(2)
    with b1:
        st.button("Small Step", use_container_width=True, on_click=apply_preset, args=("Slide Small Step",))
        st.button("Discount Trap", use_container_width=True, on_click=apply_preset, args=("Discount Trap",))
    with b2:
        st.button("Large Shift", use_container_width=True, on_click=apply_preset, args=("Large Campaign",))
        st.button("Optimal Push", use_container_width=True, on_click=apply_preset, args=("Optimal Push",))

    preset_name = st.session_state.get("active_preset", "Custom")
    if preset_name in PRESETS:
        st.caption(f"**{preset_name}:** {PRESETS[preset_name]['desc']}")

    st.divider()
    st.markdown("**2. Campaign Step  h = (Δp, Δd, Δa)**")
    dp = st.slider("Price Change Δp ($)", -8.0, 8.0, step=0.5, key="dp")
    dd_pct = st.slider("Discount Change Δd (% pts)", -15.0, 15.0, step=1.0, key="dd_pct")
    da = st.slider("Ad Spend Change Δa ($100s)", -3.0, 5.0, step=0.5, key="da")

    a1, a2 = st.columns(2)
    with a1:
        st.button("Follow ∇R", use_container_width=True, on_click=follow_gradient_step)
    with a2:
        st.button("Reset h = 0", use_container_width=True, on_click=reset_step)

    # Collapse baseline so sidebar never overflows during live demo
    with st.expander("3. Baseline Settings x₀ (Default: \\$20, 10%, \\$400)", expanded=False):
        p0 = st.slider("Base Price p₀ ($)", 12.0, 30.0, step=0.5, key="p0")
        d0_pct = st.slider("Base Discount d₀ (%)", 0.0, 30.0, step=1.0, key="d0_pct")
        a0 = st.slider("Base Ad Spend a₀ ($100s)", 1.0, 10.0, step=0.5, key="a0")

    d0 = d0_pct / 100.0
    dd = dd_pct / 100.0

    # Domain safety guards
    p_new = max(1.0, p0 + dp)
    d_new = float(np.clip(d0 + dd, 0.0, 0.60))
    a_new = max(0.25, a0 + da)
    x0 = np.array([p0, d0, a0], dtype=float)
    actual_h = np.array([p_new - p0, d_new - d0, a_new - a0], dtype=float)

    st.markdown(
        f"""
        <div class="sidebar-summary">
            <b>Baseline x₀:</b> &#36;{p0:.1f} &nbsp;|&nbsp; {d0_pct:.0f}% &nbsp;|&nbsp; &#36;{a0*100:.0f}<br>
            <b>Campaign x₀+h:</b> &#36;{p_new:.1f} &nbsp;|&nbsp; {d_new*100:.0f}% &nbsp;|&nbsp; &#36;{a_new*100:.0f}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not np.allclose(actual_h, [dp, dd, da]):
        st.warning("Step clipped to keep valid bounds (p > \\$1, 0% ≤ d ≤ 60%, a > \\$25).")


# ---------------------------------------------------------------------------
# 5. HERO HEADER & HIGH-CONTRAST KPI STRIP
# ---------------------------------------------------------------------------
res = taylor_eval(x0, actual_h)
Q0 = float(demand_Q(*x0))
Q_new = float(demand_Q(*(x0 + actual_h)))
delta_R = res["exact"] - res["R0"]
delta_Q = Q_new - Q0

st.markdown(
    f"""
    <div class="hero-bar">
        <div>
            <div class="hero-title">iPOS Revenue Sensitivity Analysis</div>
            <div class="hero-sub">
                Multivariable Calculus Demo &nbsp;•&nbsp;
                Q(p, d, a) = 120 − 3p + 100d + 20√a &nbsp;|&nbsp; R = p(1 − d)Q
            </div>
        </div>
        <div class="state-pill">
            Step h = ({fmt_signed_usd(actual_h[0], 1, html=True)}, {actual_h[1]*100:+.0f}% disc, {fmt_signed_usd(actual_h[2]*100, 0, html=True)} ads)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

delta_cls = "pos" if delta_R >= 0 else "neg"
lin_cls = "pos" if res["linear_term"] >= 0 else "neg"
quad_cls = "pos" if res["quad_term"] >= 0 else "neg"

err_sub = (
    f"T1 err: &#36;{res['err_t1']:.2f} → cut by {res['err_reduction']:.1f}%"
    if res["err_t1"] > 1e-9
    else "Zero perturbation (exact)"
)

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card slate">
            <div class="kpi-label">Baseline Revenue R(x₀)</div>
            <div class="kpi-val">&#36;{res['R0']:,.2f}</div>
            <div class="kpi-delta">{Q0:.1f} units/day</div>
        </div>
        <div class="kpi-card amber">
            <div class="kpi-label">1st-Order Taylor (T₁)</div>
            <div class="kpi-val">&#36;{res['t1']:,.2f}</div>
            <div class="kpi-delta {lin_cls}">{fmt_signed_usd(res['linear_term'], 2, html=True)} linear term</div>
        </div>
        <div class="kpi-card coral">
            <div class="kpi-label">2nd-Order Taylor (T₂)</div>
            <div class="kpi-val">&#36;{res['t2']:,.2f}</div>
            <div class="kpi-delta {quad_cls}">{fmt_signed_usd(res['quad_term'], 2, html=True)} Hessian term</div>
        </div>
        <div class="kpi-card green">
            <div class="kpi-label">Exact Revenue R(x₀+h)</div>
            <div class="kpi-val">&#36;{res['exact']:,.2f}</div>
            <div class="kpi-delta {delta_cls}">{fmt_signed_usd(delta_R, 2, html=True)} ({delta_Q:+.1f} units)</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">T₂ Approximation Error</div>
            <div class="kpi-val">&#36;{res['err_t2']:.2f} <span style="font-size:0.86rem;color:{SLATE_MUTED};">({res['pct_err_t2']:.2f}%)</span></div>
            <div class="kpi-delta amber">{err_sub}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 6. MAIN TABS
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. 3D Surface & Taylor",
        "2. Gradient & Jacobian",
        "3. Hessian & Curvature",
        "4. Step-Size Error",
        "5. 60-Day POS Data Fit",
    ]
)


# ===========================================================================
# TAB 1: INTERACTIVE 3D SURFACE + TANGENT PLANE + QUADRATIC BOWL
# ===========================================================================
with tab1:
    st.markdown(
        f"""
        <div class="takeaway-bar">
            <b>Live Takeaway:</b> Shifting <b>x₀</b> by <b>h</b> changes exact revenue by
            <b>{fmt_signed_usd(delta_R, 2, html=True)}</b> (to <b>&#36;{res['exact']:,.2f}</b>).
            Linear T₁ misses by <b>&#36;{res['err_t1']:.2f}</b>; adding Hessian curvature ({fmt_signed_usd(res['quad_term'], 2, html=True)}) cuts error to
            <b>&#36;{res['err_t2']:.2f}</b> ({res['pct_err_t2']:.2f}%).
        </div>
        """,
        unsafe_allow_html=True,
    )

    ctrl_col, plot_col = st.columns([1, 3.2])

    with ctrl_col:
        st.markdown("#### 3D View Controls")
        axis_pair = st.radio(
            "Choose 2 Axes (3rd Held at x₀)",
            [
                "Price (p) vs. Discount (d)",
                "Price (p) vs. Ad Spend (a)",
                "Discount (d) vs. Ad Spend (a)",
            ],
        )
        show_t1 = st.checkbox("1st-Order Tangent Plane (T₁)", value=True)
        show_t2 = st.checkbox("2nd-Order Curvature Bowl (T₂)", value=True)
        span_mult = st.slider("Surface Zoom Window", 0.5, 1.8, 1.0, 0.1)

        st.caption(
            "Drag to orbit, scroll to zoom. Your view angle stays locked while testing presets & sliders."
        )

    with plot_col:
        g0 = grad_R(*x0)
        H0 = hessian_R(*x0)
        R0 = res["R0"]
        n_grid = 36

        if axis_pair == "Price (p) vs. Discount (d)":
            x_min = max(1.0, min(p0 - 8 * span_mult, p_new - 1.5))
            x_max = max(p0 + 8 * span_mult, p_new + 1.5)
            y_min = max(0.0, min(d0 - 0.14 * span_mult, d_new - 0.02))
            y_max = min(0.60, max(d0 + 0.14 * span_mult, d_new + 0.02, y_min + 0.14))
            x_vals = np.linspace(x_min, x_max, n_grid)
            y_vals = np.linspace(y_min, y_max, n_grid)
            XX, YY = np.meshgrid(x_vals, y_vals)
            Z_exact = revenue_R(XX, YY, a0)
            dx, dy = XX - p0, YY - d0
            Z_t1 = R0 + g0[0] * dx + g0[1] * dy
            Z_t2 = Z_t1 + 0.5 * (H0[0, 0] * dx**2 + 2 * H0[0, 1] * dx * dy + H0[1, 1] * dy**2)
            x_label, y_label = "Price p ($)", "Discount d (%)"
            X_plot, Y_plot = XX, YY * 100.0
            pt0_x, pt0_y = p0, d0 * 100.0
            pt1_x, pt1_y = p_new, d_new * 100.0
            pt1_exact_slice = float(revenue_R(p_new, d_new, a0))
            pt1_t1_slice = float(R0 + g0[0] * actual_h[0] + g0[1] * actual_h[1])
            pt1_t2_slice = float(
                pt1_t1_slice
                + 0.5
                * (
                    H0[0, 0] * actual_h[0] ** 2
                    + 2 * H0[0, 1] * actual_h[0] * actual_h[1]
                    + H0[1, 1] * actual_h[1] ** 2
                )
            )
            fixed_note = f"2D Cross-Section held at Ad Spend a₀ = ${a0*100:.0f}"

        elif axis_pair == "Price (p) vs. Ad Spend (a)":
            x_min = max(1.0, min(p0 - 8 * span_mult, p_new - 1.5))
            x_max = max(p0 + 8 * span_mult, p_new + 1.5)
            y_min = max(0.25, min(a0 - 3.5 * span_mult, a_new - 0.5))
            y_max = max(a0 + 4.5 * span_mult, a_new + 0.5, y_min + 3.0)
            x_vals = np.linspace(x_min, x_max, n_grid)
            y_vals = np.linspace(y_min, y_max, n_grid)
            XX, YY = np.meshgrid(x_vals, y_vals)
            Z_exact = revenue_R(XX, d0, YY)
            dx, dy = XX - p0, YY - a0
            Z_t1 = R0 + g0[0] * dx + g0[2] * dy
            Z_t2 = Z_t1 + 0.5 * (H0[0, 0] * dx**2 + 2 * H0[0, 2] * dx * dy + H0[2, 2] * dy**2)
            x_label, y_label = "Price p ($)", "Ad Spend a ($100s)"
            X_plot, Y_plot = XX, YY
            pt0_x, pt0_y = p0, a0
            pt1_x, pt1_y = p_new, a_new
            pt1_exact_slice = float(revenue_R(p_new, d0, a_new))
            pt1_t1_slice = float(R0 + g0[0] * actual_h[0] + g0[2] * actual_h[2])
            pt1_t2_slice = float(
                pt1_t1_slice
                + 0.5
                * (
                    H0[0, 0] * actual_h[0] ** 2
                    + 2 * H0[0, 2] * actual_h[0] * actual_h[2]
                    + H0[2, 2] * actual_h[2] ** 2
                )
            )
            fixed_note = f"2D Cross-Section held at Discount d₀ = {d0*100:.0f}%"

        else:
            x_min = max(0.0, min(d0 - 0.14 * span_mult, d_new - 0.02))
            x_max = min(0.60, max(d0 + 0.14 * span_mult, d_new + 0.02, x_min + 0.14))
            y_min = max(0.25, min(a0 - 3.5 * span_mult, a_new - 0.5))
            y_max = max(a0 + 4.5 * span_mult, a_new + 0.5, y_min + 3.0)
            x_vals = np.linspace(x_min, x_max, n_grid)
            y_vals = np.linspace(y_min, y_max, n_grid)
            XX, YY = np.meshgrid(x_vals, y_vals)
            Z_exact = revenue_R(p0, XX, YY)
            dx, dy = XX - d0, YY - a0
            Z_t1 = R0 + g0[1] * dx + g0[2] * dy
            Z_t2 = Z_t1 + 0.5 * (H0[1, 1] * dx**2 + 2 * H0[1, 2] * dx * dy + H0[2, 2] * dy**2)
            x_label, y_label = "Discount d (%)", "Ad Spend a ($100s)"
            X_plot, Y_plot = XX * 100.0, YY
            pt0_x, pt0_y = d0 * 100.0, a0
            pt1_x, pt1_y = d_new * 100.0, a_new
            pt1_exact_slice = float(revenue_R(p0, d_new, a_new))
            pt1_t1_slice = float(R0 + g0[1] * actual_h[1] + g0[2] * actual_h[2])
            pt1_t2_slice = float(
                pt1_t1_slice
                + 0.5
                * (
                    H0[1, 1] * actual_h[1] ** 2
                    + 2 * H0[1, 2] * actual_h[1] * actual_h[2]
                    + H0[2, 2] * actual_h[2] ** 2
                )
            )
            fixed_note = f"2D Cross-Section held at Price p₀ = ${p0:.2f}"

        # Clear color legend pills (Plotly surfaces don't show in standard legends)
        st.markdown(
            f"""
            <div class="legend-row">
                <span class="legend-pill"><span class="dot" style="background:{TEAL_MID};"></span>Exact Revenue R</span>
                <span class="legend-pill"><span class="dot" style="background:{AMBER};"></span>Tangent Plane T₁</span>
                <span class="legend-pill"><span class="dot" style="background:{CORAL};"></span>Curvature Bowl T₂</span>
                <span class="legend-pill"><span class="dot" style="background:{SLATE_DARK};"></span>Baseline x₀ &amp; Slice Pin</span>
                <span class="legend-pill" style="background:#F8FAFC;color:{SLATE_MUTED};">{fixed_note}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        fig3d = go.Figure()

        fig3d.add_trace(
            go.Surface(
                x=X_plot,
                y=Y_plot,
                z=Z_exact,
                name="Exact Revenue R",
                colorscale="Tealgrn",
                opacity=0.92,
                contours=dict(
                    x=dict(show=True, color="rgba(255,255,255,0.22)", width=1),
                    y=dict(show=True, color="rgba(255,255,255,0.22)", width=1),
                ),
                showscale=True,
                colorbar=dict(title="Revenue ($)", len=0.58, y=0.58, thickness=12, x=1.01),
            )
        )

        if show_t1:
            fig3d.add_trace(
                go.Surface(
                    x=X_plot,
                    y=Y_plot,
                    z=Z_t1,
                    name="1st-Order Tangent Plane (T1)",
                    colorscale=[[0, AMBER], [1, "#FBBF24"]],
                    opacity=0.38,
                    showscale=False,
                )
            )

        if show_t2:
            fig3d.add_trace(
                go.Surface(
                    x=X_plot,
                    y=Y_plot,
                    z=Z_t2,
                    name="2nd-Order Curvature Bowl (T2)",
                    colorscale=[[0, CORAL], [1, "#FB7185"]],
                    opacity=0.34,
                    showscale=False,
                )
            )

        # Baseline marker — concise label so it never clips inside 3D bounds
        fig3d.add_trace(
            go.Scatter3d(
                x=[pt0_x],
                y=[pt0_y],
                z=[R0],
                mode="markers+text",
                text=["x₀"],
                textposition="top right",
                textfont=dict(size=14, color="#0F172A"),
                marker=dict(size=8, color="#FFFFFF", symbol="diamond", line=dict(color="#0F172A", width=2)),
                hovertemplate=f"Baseline x₀: ${R0:,.2f}<extra></extra>",
                name="Baseline x₀",
            )
        )

        # Target vertical comparison pin on the 2D slice
        fig3d.add_trace(
            go.Scatter3d(
                x=[pt1_x, pt1_x, pt1_x],
                y=[pt1_y, pt1_y, pt1_y],
                z=[pt1_exact_slice, pt1_t1_slice, pt1_t2_slice],
                mode="markers+lines",
                marker=dict(size=7, color=["#2DD4BF", "#F59E0B", "#F43F5E"], line=dict(color="#FFFFFF", width=1.5)),
                line=dict(color="#94A3B8", width=4, dash="dot"),
                text=[
                    f"Exact (slice): ${pt1_exact_slice:,.2f}",
                    f"T1 (slice): ${pt1_t1_slice:,.2f}",
                    f"T2 (slice): ${pt1_t2_slice:,.2f}",
                ],
                hovertemplate="%{text}<extra></extra>",
                name="Slice Target (Exact / T1 / T2)",
            )
        )

        fig3d.update_layout(
            height=455,
            margin=dict(l=0, r=0, t=4, b=0),
            showlegend=False,
            uirevision=f"3d-{axis_pair}",
            scene=dict(
                xaxis=dict(title=x_label, backgroundcolor="rgba(148,163,184,0.08)", gridcolor="rgba(148,163,184,0.28)"),
                yaxis=dict(title=y_label, backgroundcolor="rgba(148,163,184,0.08)", gridcolor="rgba(148,163,184,0.28)"),
                zaxis=dict(title="Daily Revenue ($)", backgroundcolor="rgba(148,163,184,0.08)", gridcolor="rgba(148,163,184,0.28)"),
                camera=dict(eye=dict(x=1.45, y=-1.05, z=0.68)),
            ),
        )
        st.plotly_chart(fig3d, use_container_width=True)

        # Transparent note on 2D slice vs. full 3D KPI strip
        st.caption(
            f"2D slice at x₀ + h (3rd axis fixed): "
            f"Exact = \\${pt1_exact_slice:,.2f}  |  T₁ = \\${pt1_t1_slice:,.2f}  |  T₂ = \\${pt1_t2_slice:,.2f}. "
            "Top KPI cards reflect the full 3-variable step."
        )


# ===========================================================================
# TAB 2: 2D CONTOUR MAP, GRADIENT VERIFICATION & JACOBIAN TRADE-OFF
# ===========================================================================
with tab2:
    g_ana = grad_R(*x0)
    g_num = numerical_grad_R(*x0)
    J = jacobian_F(*x0)

    disc_msg = (
        f"hurts revenue by &#36;{abs(g_ana[1]*0.01):.2f}/day per +1% discount"
        if g_ana[1] < 0
        else f"adds &#36;{g_ana[1]*0.01:.2f}/day per +1% discount"
    )
    st.markdown(
        f"""
        <div class="takeaway-bar">
            <b>Gradient Insight at x₀:</b> Raising price by &#36;1 adds <b>{fmt_signed_usd(g_ana[0], 2, html=True)}/day</b>,
            adding &#36;100 in ads adds <b>{fmt_signed_usd(g_ana[2], 2, html=True)}/day</b>, while increasing discounts
            <b>{disc_msg}</b> because margin loss outweighs extra unit volume.
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_c, right_c = st.columns([1.3, 1])

    with left_c:
        st.markdown("#### 2D Revenue Contours & Steepest Ascent (∇R)")
        p_grid = np.linspace(max(6.0, p0 - 10), p0 + 10, 65)
        d_grid = np.linspace(0.0, 0.35, 65)
        PP, DD = np.meshgrid(p_grid, d_grid)
        RR = revenue_R(PP, DD, a0)

        # Normalize gradient arrow in (price $, discount %) visual coordinates
        g_vec_p = g_ana[0]
        g_vec_dpct = g_ana[1] / 100.0
        norm_2d = np.hypot(g_vec_p, g_vec_dpct) + 1e-9
        arrow_scale = 3.8
        end_p = p0 + arrow_scale * (g_vec_p / norm_2d)
        end_dpct = d0 * 100.0 + arrow_scale * (g_vec_dpct / norm_2d)

        fig_contour = go.Figure()
        fig_contour.add_trace(
            go.Contour(
                x=p_grid,
                y=d_grid * 100.0,
                z=RR,
                colorscale="Teal",
                contours=dict(showlabels=True, labelfont=dict(size=11, color="white")),
                colorbar=dict(title="Revenue ($)", thickness=14),
            )
        )
        fig_contour.add_trace(
            go.Scatter(
                x=[p0, p_new],
                y=[d0 * 100.0, d_new * 100.0],
                mode="lines+markers+text",
                text=["x₀", "x₀ + h"],
                textposition=["top left", "bottom left"],
                textfont=dict(size=13, color="#FFFFFF"),
                line=dict(color=AMBER, width=3.5),
                marker=dict(size=10, color=[SLATE_DARK, AMBER], line=dict(width=1.5, color="white")),
                name="Your Campaign Step h",
            )
        )
        fig_contour.add_annotation(
            x=end_p,
            y=end_dpct,
            ax=p0,
            ay=d0 * 100.0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.4,
            arrowwidth=3.5,
            arrowcolor=CORAL,
        )
        fig_contour.add_trace(
            go.Scatter(
                x=[end_p],
                y=[end_dpct],
                mode="text",
                text=["∇R (Steepest Ascent)"],
                textfont=dict(color="#FFF1EE", size=12),
                textposition="top right",
                showlegend=False,
            )
        )
        fig_contour.update_layout(
            xaxis_title="Price p ($)",
            yaxis_title="Discount Rate d (%)",
            height=435,
            margin=dict(l=10, r=10, t=28, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_contour, use_container_width=True)

    with right_c:
        st.markdown("#### Analytical vs. Finite-Difference ∇R")
        grad_df = pd.DataFrame(
            {
                "Partial": ["∂R / ∂p  (+$1)", "∂R / ∂d  (+1.0)", "∂R / ∂a  (+$100)"],
                "Analytical": np.round(g_ana, 4),
                "Numerical": np.round(g_num, 4),
                "|Diff|": [f"{v:.1e}" for v in np.abs(g_ana - g_num)],
            }
        )
        st.dataframe(grad_df, use_container_width=True, hide_index=True)

        st.markdown("#### Vector-Valued Jacobian J_F(x₀)")
        jac_df = pd.DataFrame(
            np.round(J, 2),
            index=["Units Sold Q", "Revenue R ($)"],
            columns=["∂ / ∂p", "∂ / ∂d", "∂ / ∂a"],
        )
        st.dataframe(jac_df, use_container_width=True)

        practical_dQ = [J[0, 0] * 1.0, J[0, 1] * 0.01, J[0, 2] * 1.0]
        practical_dR = [J[1, 0] * 1.0, J[1, 1] * 0.01, J[1, 2] * 1.0]
        levers = ["Price (+$1)", "Discount (+1% pt)", "Ad Spend (+$100)"]

        fig_jac = go.Figure()
        fig_jac.add_trace(
            go.Bar(
                name="ΔQ (Units/day)",
                x=levers,
                y=practical_dQ,
                text=[f"{v:+.1f}" for v in practical_dQ],
                textposition="outside",
                cliponaxis=False,
                marker_color=TEAL_MID,
            )
        )
        fig_jac.add_trace(
            go.Bar(
                name="ΔR ($/day)",
                x=levers,
                y=practical_dR,
                text=[f"{v:+.1f}" for v in practical_dR],
                textposition="outside",
                cliponaxis=False,
                marker_color=AMBER,
            )
        )
        st.markdown("#### Volume vs. Revenue Trade-Off (+1 Step)")
        fig_jac.update_layout(
            barmode="group",
            height=230,
            margin=dict(l=10, r=10, t=30, b=10),
            yaxis=dict(zeroline=True, zerolinecolor=SLATE_MUTED),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_jac, use_container_width=True)


# ===========================================================================
# TAB 3: HESSIAN MATRIX HEATMAP, SYMMETRY & CURVATURE DECOMPOSITION
# ===========================================================================
with tab3:
    H_ana = hessian_R(*x0)
    H_num = numerical_hessian_R(*x0)
    sym_err = float(np.max(np.abs(H_ana - H_ana.T)))
    num_err = float(np.max(np.abs(H_ana - H_num)))
    eigvals = np.linalg.eigvalsh(H_ana)
    is_concave = bool(np.all(eigvals < 0))

    st.markdown(
        f"""
        <div class="takeaway-bar">
            <b>Hessian Curvature Takeaway:</b> The Hessian is symmetric (max|H − H<sup>T</sup>| = {sym_err:.0e})
            and locally <b>{"strictly concave" if is_concave else "indefinite (mixed curvature)"}</b>
            (eigenvalues: {', '.join(f'{ev:,.1f}' for ev in eigvals)}).
            For your current step, diminishing returns contribute <b>{fmt_signed_usd(res['diag_quad'], 2, html=True)}</b> and cross-lever interactions contribute <b>{fmt_signed_usd(res['inter_quad'], 2, html=True)}</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    h_left, h_right = st.columns([1.15, 1])

    with h_left:
        st.markdown("#### 3×3 Symmetric Hessian Heatmap H_R(x₀)")
        labels = ["Price (p)", "Discount (d)", "Ad Spend (a)"]
        # Signed log color scale so R_dd = -4000 doesn't wash out smaller entries
        z_color = np.sign(H_ana) * np.log1p(np.abs(H_ana))
        text_vals = [[f"{H_ana[i, j]:,.2f}" for j in range(3)] for i in range(3)]

        fig_hess = go.Figure(
            data=go.Heatmap(
                z=z_color,
                x=labels,
                y=labels,
                text=text_vals,
                texttemplate="<b>%{text}</b>",
                textfont={"size": 16},
                colorscale="RdBu",
                zmid=0,
                showscale=False,
                hovertemplate="Row: %{y}<br>Col: %{x}<br>Exact H entry: %{text}<extra></extra>",
            )
        )
        fig_hess.update_layout(
            height=385,
            margin=dict(l=10, r=10, t=10, b=10),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_hess, use_container_width=True)

    with h_right:
        st.markdown("#### Curvature Term Breakdown: ½ hᵀ H_R h")
        fig_quad = go.Figure()
        parts = ["Diminishing Returns<br>(Diagonal)", "Lever Interactions<br>(Off-Diagonal)", "Total Curvature<br>(½ hᵀ H h)"]
        vals = [res["diag_quad"], res["inter_quad"], res["quad_term"]]
        colors = [CORAL if v < 0 else GREEN for v in vals]
        fig_quad.add_trace(
            go.Bar(
                x=parts,
                y=vals,
                marker_color=colors,
                text=[fmt_signed_usd(v) for v in vals],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_quad.update_layout(
            height=225,
            margin=dict(l=10, r=10, t=24, b=10),
            yaxis=dict(title="Revenue Correction ($)", zeroline=True, zerolinecolor=SLATE_MUTED),
        )
        st.plotly_chart(fig_quad, use_container_width=True)

        st.markdown(
            f"""
            <div class="card-box amber">
                <div class="card-title">Business Meaning of Key Entries</div>
                • <b>Diagonal ({H_ana[0,0]:.1f}, {H_ana[1,1]:,.0f}, {H_ana[2,2]:.2f}):</b> All negative → every single lever experiences <i>diminishing returns</i>.<br>
                • <b>Discount × Ads (R<sub>da</sub> = {H_ana[1,2]:.1f}):</b> Negative cross-term → running heavy discounts and heavy ads simultaneously <i>cannibalizes revenue</i>.<br>
                • <b>Price × Discount (R<sub>pd</sub> = {H_ana[0,1]:+.1f}):</b> Positive cross-term → a higher base price partially cushions discount impact.<br>
                • <b>Verification:</b> Finite-difference match within <code>{num_err:.1e}</code>.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# TAB 4: STEP-SIZE ERROR DECAY (WHEN LINEAR APPROXIMATION BREAKS DOWN)
# ===========================================================================
with tab4:
    if np.linalg.norm(actual_h) < 1e-9:
        st.warning("Move at least one campaign slider (Δp, Δd, or Δa) away from 0 to sweep step-size error.")
    else:
        st.markdown(
            f"""
            <div class="takeaway-bar">
                <b>Why the Hessian Matters:</b> Sweeping your campaign direction along <b>x₀ + t·h</b>
                shows 1st-order error growing quadratically (~t²), while 2nd-order error stays tight (~t³).
                At <b>t = 1.0</b>, T₂ cuts error by <b>{res['err_reduction']:.1f}%</b>
                (&#36;{res['err_t1']:.2f} → &#36;{res['err_t2']:.2f}).
            </div>
            """,
            unsafe_allow_html=True,
        )

        t_vals = np.linspace(0.0, 3.0, 75)
        exact_curve, t1_curve, t2_curve = [], [], []
        err1_curve, err2_curve = [], []
        valid_t = []

        for t in t_vals:
            cand = x0 + t * actual_h
            if cand[0] <= 1.0 or cand[1] < 0.0 or cand[1] > 0.80 or cand[2] <= 0.15:
                continue
            out = taylor_eval(x0, t * actual_h)
            valid_t.append(t)
            exact_curve.append(out["exact"])
            t1_curve.append(out["t1"])
            t2_curve.append(out["t2"])
            err1_curve.append(out["err_t1"])
            err2_curve.append(out["err_t2"])

        col_l, col_r = st.columns(2)

        with col_l:
            st.markdown("#### Revenue Along Campaign Ray")
            fig_path = go.Figure()
            fig_path.add_trace(go.Scatter(x=valid_t, y=exact_curve, name="Exact R(x₀ + th)", line=dict(color=TEAL_DARK, width=3.5)))
            fig_path.add_trace(go.Scatter(x=valid_t, y=t1_curve, name="1st-Order T₁", line=dict(color=AMBER, width=2.5, dash="dash")))
            fig_path.add_trace(go.Scatter(x=valid_t, y=t2_curve, name="2nd-Order T₂", line=dict(color=CORAL, width=2.5, dash="dot")))
            fig_path.add_vline(x=1.0, line_dash="dot", line_color=SLATE_MUTED, annotation_text="Current Step (t=1)")
            fig_path.update_layout(
                xaxis_title="Step Scale Multiplier (t)",
                yaxis_title="Daily Revenue ($)",
                height=345,
                margin=dict(l=10, r=10, t=30, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig_path, use_container_width=True)

        with col_r:
            hdr_r, chk_r = st.columns([3.2, 1])
            with hdr_r:
                st.markdown("#### Approximation Error vs. Step Scale")
            with chk_r:
                log_scale = st.checkbox("Log Y-Axis", value=False)
            fig_err = go.Figure()
            fig_err.add_trace(go.Scatter(x=valid_t, y=err1_curve, name="|Exact − T₁| (Linear Error)", line=dict(color=AMBER, width=3)))
            fig_err.add_trace(go.Scatter(x=valid_t, y=err2_curve, name="|Exact − T₂| (Quadratic Error)", line=dict(color=CORAL, width=3)))
            fig_err.add_vline(x=1.0, line_dash="dot", line_color=SLATE_MUTED, annotation_text="Current Step (t=1)")
            fig_err.update_layout(
                xaxis_title="Step Scale Multiplier (t)",
                yaxis_title="Absolute Revenue Error ($)",
                yaxis_type="log" if log_scale else "linear",
                height=345,
                margin=dict(l=10, r=10, t=30, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig_err, use_container_width=True)

        # Clean comparison table across 3 step scales
        rows = []
        for t_pt in [0.5, 1.0, 2.0]:
            cand = x0 + t_pt * actual_h
            if cand[0] > 1.0 and 0.0 <= cand[1] <= 0.80 and cand[2] > 0.15:
                o = taylor_eval(x0, t_pt * actual_h)
                rows.append(
                    {
                        "Scale": f"{t_pt:.1f}×h",
                        "Exact R": f"${o['exact']:,.2f}",
                        "1st-Order T₁": f"${o['t1']:,.2f}",
                        "T₁ Error": f"${o['err_t1']:.2f} ({o['pct_err_t1']:.2f}%)",
                        "2nd-Order T₂": f"${o['t2']:,.2f}",
                        "T₂ Error": f"${o['err_t2']:.2f} ({o['pct_err_t2']:.2f}%)",
                        "Error Cut": f"{o['err_reduction']:.1f}%",
                    }
                )
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 5: 60-DAY iPOS DATASET & OLS MODEL GROUNDING
# ===========================================================================
with tab5:
    df_pos, beta_hat, r2_Q, r2_R = generate_ipos_dataset()

    st.markdown(
        f"""
        <div class="takeaway-bar">
            <b>Data Science Grounding:</b> Fitting OLS to 60 days of noisy iPOS transaction logs
            recovers the demand parameters cleanly (<b>Demand R² = {r2_Q:.3f}</b>,
            <b>Revenue R² = {r2_R:.3f}</b>), bridging empirical data modeling directly to multivariable sensitivity analysis.
        </div>
        """,
        unsafe_allow_html=True,
    )

    d_left, d_right = st.columns([1.25, 1])

    with d_left:
        view_mode = st.radio(
            "Plot View",
            ["Observed vs. Fitted Revenue", "Daily Residuals Over Time"],
            horizontal=True,
        )
        if view_mode == "Observed vs. Fitted Revenue":
            st.markdown(f"#### Observed vs. Model-Predicted Revenue (R² = {r2_R:.3f})")
            fig_fit = go.Figure()
            fig_fit.add_trace(
                go.Scatter(
                    x=df_pos["Daily Revenue ($)"],
                    y=df_pos["Fitted Revenue ($)"],
                    mode="markers",
                    marker=dict(size=8.5, color=TEAL_MID, opacity=0.85, line=dict(width=1, color="white")),
                    text=df_pos["Date"],
                    hovertemplate="Date: %{text}<br>Observed: $%{x:,.2f}<br>Fitted: $%{y:,.2f}<extra></extra>",
                    name="Daily POS Observations",
                )
            )
            min_r = min(df_pos["Daily Revenue ($)"].min(), df_pos["Fitted Revenue ($)"].min())
            max_r = max(df_pos["Daily Revenue ($)"].max(), df_pos["Fitted Revenue ($)"].max())
            fig_fit.add_trace(
                go.Scatter(
                    x=[min_r, max_r],
                    y=[min_r, max_r],
                    mode="lines",
                    line=dict(color=CORAL, dash="dash", width=2.5),
                    name="Perfect Fit (y = x)",
                )
            )
            fig_fit.update_layout(
                xaxis_title="Observed iPOS Revenue ($)",
                yaxis_title="Fitted Revenue ($)",
                height=370,
                margin=dict(l=10, r=10, t=30, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig_fit, use_container_width=True)
        else:
            st.markdown("#### Daily Revenue Residuals Across 60-Day Log")
            fig_res = go.Figure()
            fig_res.add_trace(
                go.Bar(
                    x=df_pos["Date"],
                    y=df_pos["Residual ($)"],
                    marker_color=[TEAL_MID if r >= 0 else CORAL for r in df_pos["Residual ($)"]],
                    name="Residual (Observed − Fitted)",
                )
            )
            fig_res.add_hline(y=0, line_color=SLATE_DARK, line_width=1.5)
            fig_res.update_layout(
                xaxis_title="Date",
                yaxis_title="Residual ($)",
                height=370,
                margin=dict(l=10, r=10, t=12, b=10),
            )
            st.plotly_chart(fig_res, use_container_width=True)

    with d_right:
        st.markdown("#### Recovered OLS Parameters vs. Analytical Model")
        st.latex(r"\hat{Q} = \hat{\beta}_0 + \hat{\beta}_1 p + \hat{\beta}_2 d + \hat{\beta}_3 \sqrt{a}")
        coef_df = pd.DataFrame(
            {
                "Parameter": ["Intercept (β₀)", "Price p (β₁)", "Discount d (β₂)", "√Ad Spend (β₃)"],
                "Analytical": [120.0, -3.0, 100.0, 20.0],
                "OLS Fitted (60 Days)": np.round(beta_hat, 2),
            }
        )
        st.dataframe(coef_df, use_container_width=True, hide_index=True)

        with st.expander("View Sample 60-Day iPOS Transaction Log", expanded=False):
            st.dataframe(df_pos.head(10), use_container_width=True, hide_index=True)
