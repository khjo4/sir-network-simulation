"""
محاكاة انتشار الأوبئة على الشبكات الاجتماعية
مشروع مقرر النمذجة والمحاكاة
"""
#الإعدادات اللي بتختاريها، متل β و γ والدرجة المستهدفة.
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.epidemic import SimulationConfig
from src.experiments import ExperimentRunner
from src.fonts import cairo_font_face_css, cairo_font_stamp
from src.metrics import compute_metrics
from src.network import NetworkGenerator
from src.plots import (
    plot_aggregated_sir,
    plot_attack_rate_by_network,
    plot_comparison_curves,
    plot_degree_distribution,
    plot_metrics_bars,
    plot_network,
    plot_sensitivity_heatmap,
    plot_sir_curves,
)

# ---------------------------------------------------------------------------
# إعداد الصفحة والمظهر
# ---------------------------------------------------------------------------

_FAVICON = Path(__file__).resolve().parent / "assets" / "favicon.png"
st.set_page_config(
    page_title="محاكاة انتشار الأوبئة",
    page_icon=str(_FAVICON) if _FAVICON.exists() else "🦠",
    layout="wide",
    initial_sidebar_state="expanded",
)

_APP_CSS = """
    :root {
      --bg0: #070d0b;
      --bg1: #0c1612;
      --bg2: #12201a;
      --card: #121c18;
      --card2: #17241e;
      --ink: #e8f8ef;
      --muted: #9db8a9;
      --g3: #34d399;
      --g4: #10b981;
      --g5: #059669;
      --g6: #047857;
      --line: rgba(52, 211, 153, 0.22);
      --s: #38bdf8;
      --i: #f87171;
      --r: #4ade80;
    }

    html, body, [data-testid="stAppViewContainer"], .stApp {
      direction: rtl !important;
      text-align: right !important;
    }

    html, body, .stApp, [class*="css"],
    .stMarkdown, .stText, .stCaption, label, p, span, div, li, td, th,
    h1, h2, h3, h4, h5, h6, button, input, textarea, select,
    [data-testid="stWidgetLabel"],
    [data-testid="stMetricValue"],
    [data-testid="stMetricLabel"],
    [data-testid="stSidebar"],
    [data-testid="stMarkdownContainer"],
    .stSelectbox, .stSlider, .stButton, .stTabs, .stRadio, .stCheckbox {
      font-family: 'Cairo', sans-serif !important;
    }

    .stApp {
      background:
        radial-gradient(900px 420px at 100% -10%, rgba(16, 185, 129, 0.18) 0%, transparent 55%),
        radial-gradient(700px 360px at 0% 15%, rgba(4, 120, 87, 0.22) 0%, transparent 50%),
        linear-gradient(180deg, #070d0b 0%, #0c1612 45%, #101a16 100%);
      color: var(--ink);
    }

    [data-testid="stAppViewContainer"],
    [data-testid="stHeader"],
    header[data-testid="stHeader"] {
      background: transparent !important;
    }

    /* إخفاء شريط Streamlit العلوي (Deploy وغيرها) */
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    header[data-testid="stHeader"],
    .stAppHeader,
    .stAppToolbar,
    #MainMenu,
    footer {
      visibility: hidden !important;
      height: 0 !important;
      min-height: 0 !important;
      max-height: 0 !important;
      padding: 0 !important;
      margin: 0 !important;
      opacity: 0 !important;
      pointer-events: none !important;
    }

    [data-testid="stAppViewContainer"] > .main {
      padding-top: 0.5rem !important;
    }

    .stApp, .stApp p, .stApp span, .stApp label, .stApp li {
      color: var(--ink);
    }

    .block-container {
      padding-top: 1rem !important;
      padding-bottom: 2.8rem !important;
      padding-left: 1.5rem !important;
      padding-right: 1.5rem !important;
      max-width: 100% !important;
      width: 100% !important;
      direction: rtl !important;
    }

    section.main > div.block-container,
    [data-testid="stMainBlockContainer"] {
      max-width: 100% !important;
      width: 100% !important;
    }

    /* فرض الاتجاه يمين→يسار على النصوص والعناصر */
    [data-testid="stMarkdownContainer"],
    [data-testid="stHeader"],
    [data-testid="stWidgetLabel"],
    [data-testid="stCaptionContainer"],
    .stMarkdown, .stCaption, label, p, h1, h2, h3, h4 {
      direction: rtl !important;
      text-align: right !important;
    }

    [data-testid="stHorizontalBlock"] {
      direction: rtl !important;
    }

    /* الرسوم والجداول تبقى قابلة للقراءة */
    .stPlotlyChart, .stDataFrame, code, pre, .katex, .stLatex {
      direction: ltr !important;
      text-align: left !important;
    }

    /* هيدر بتدرج أخضر فاتح */
    .hero {
      direction: rtl;
      text-align: right;
      background: linear-gradient(225deg, #10b981 0%, #34d399 40%, #6ee7b7 75%, #a7f3d0 100%);
      color: #fff;
      padding: 2rem 1.7rem;
      border-radius: 22px;
      margin-bottom: 1.15rem;
      box-shadow: 0 18px 40px rgba(16, 185, 129, 0.28);
      position: relative;
      overflow: hidden;
      border: 1px solid rgba(209, 250, 229, 0.55);
    }
    .hero::before {
      content: "";
      position: absolute;
      width: 280px; height: 280px;
      right: -70px; top: -90px;
      background: radial-gradient(circle, rgba(255, 255, 255, 0.35), transparent 70%);
      pointer-events: none;
    }
    .hero::after {
      content: "";
      position: absolute;
      width: 200px; height: 200px;
      left: -40px; bottom: -80px;
      background: radial-gradient(circle, rgba(5, 150, 105, 0.28), transparent 70%);
      pointer-events: none;
    }
    .hero-kicker {
      display: inline-block;
      background: rgba(255, 255, 255, 0.28);
      backdrop-filter: blur(8px);
      border: 1px solid rgba(255, 255, 255, 0.45);
      padding: 0.28rem 0.85rem;
      border-radius: 999px;
      font-size: 0.86rem;
      font-weight: 700;
      margin-bottom: 0.75rem;
      color: #064e3b;
    }
    .hero h1 {
      color: #052e1c !important;
      margin: 0;
      font-size: clamp(1.35rem, 2.4vw, 1.9rem);
      font-weight: 800;
      line-height: 1.5;
      position: relative;
      z-index: 1;
    }
    .hero p {
      margin: 0.65rem 0 0;
      opacity: 0.92;
      font-size: 1.05rem;
      font-weight: 500;
      position: relative;
      z-index: 1;
      max-width: 52rem;
      color: #065f46 !important;
    }

    /* بطاقات داكنة */
    .soft-card {
      direction: rtl;
      text-align: right;
      background: linear-gradient(180deg, #15231d, #101a16);
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 1.05rem 1.15rem;
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
      height: 100%;
      transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
    }
    .soft-card:hover {
      transform: translateY(-2px);
      border-color: rgba(52, 211, 153, 0.45);
      box-shadow: 0 14px 32px rgba(16, 185, 129, 0.12);
    }
    .soft-card h3 {
      margin: 0 0 0.45rem;
      font-size: 1.08rem;
      font-weight: 800;
      color: #6ee7b7 !important;
    }
    .soft-card p {
      margin: 0;
      color: var(--muted) !important;
      line-height: 1.8;
      font-weight: 500;
    }

    .state-s { border-top: 4px solid var(--s); }
    .state-i { border-top: 4px solid var(--i); }
    .state-r { border-top: 4px solid var(--r); }

    /* شريط التبويبات فقط — تصميم حديث داكن */
    .stTabs [role="tablist"],
    .stTabs [data-baseweb="tab-list"] {
      direction: rtl !important;
      display: flex !important;
      flex-wrap: wrap !important;
      gap: 0.35rem !important;
      justify-content: flex-start !important;
      align-items: center !important;
      width: 100% !important;
      padding: 0.4rem !important;
      margin-bottom: 0.85rem !important;
      background: linear-gradient(180deg, #0f1a15 0%, #0a1410 100%) !important;
      border: 1px solid rgba(52, 211, 153, 0.22) !important;
      border-radius: 16px !important;
      box-shadow: inset 0 1px 0 rgba(255,255,255,0.04), 0 10px 24px rgba(0,0,0,0.35) !important;
    }

    .stTabs [role="tab"],
    .stTabs [data-baseweb="tab"] {
      position: relative !important;
      background: transparent !important;
      border: 1px solid transparent !important;
      border-radius: 12px !important;
      padding: 0.7rem 1.15rem !important;
      margin: 0 !important;
      min-height: 42px !important;
      font-family: 'Cairo', sans-serif !important;
      font-weight: 700 !important;
      font-size: 0.95rem !important;
      color: #8eae9c !important;
      transition: all .18s ease !important;
      white-space: nowrap !important;
    }

    .stTabs [role="tab"]:hover,
    .stTabs [data-baseweb="tab"]:hover {
      background: rgba(16, 185, 129, 0.10) !important;
      color: #d1fae5 !important;
      border-color: rgba(52, 211, 153, 0.18) !important;
    }

    .stTabs [role="tab"][aria-selected="true"],
    .stTabs [data-baseweb="tab"][aria-selected="true"],
    .stTabs [aria-selected="true"] {
      background: linear-gradient(135deg, #047857 0%, #10b981 100%) !important;
      color: #ffffff !important;
      border-color: rgba(167, 243, 208, 0.25) !important;
      box-shadow: 0 8px 18px rgba(16, 185, 129, 0.28), inset 0 1px 0 rgba(255,255,255,0.18) !important;
    }

    /* إخفاء الخط السفلي الافتراضي للتبويب */
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
      display: none !important;
      height: 0 !important;
    }

    .stTabs [data-baseweb="tab-panel"],
    .stTabs [role="tabpanel"] {
      padding-top: 0.35rem !important;
    }

    /* أزرار */
    .stButton > button {
      background: linear-gradient(135deg, #047857, #10b981) !important;
      color: #fff !important;
      border: none !important;
      border-radius: 12px !important;
      font-weight: 800 !important;
      padding: 0.55rem 1.1rem !important;
      box-shadow: 0 10px 20px rgba(0, 0, 0, 0.35);
      transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton > button:hover {
      background: linear-gradient(135deg, #065f46, #059669) !important;
      color: #fff !important;
      transform: translateY(-1px);
      box-shadow: 0 14px 24px rgba(16, 185, 129, 0.25);
    }

    /* المقاييس */
    div[data-testid="stMetric"] {
      direction: rtl;
      text-align: right;
      background: linear-gradient(180deg, #15231d, #101a16);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 0.9rem 1rem;
      box-shadow: 0 8px 20px rgba(0, 0, 0, 0.3);
      border-right: 4px solid #10b981;
    }
    div[data-testid="stMetric"] label {
      color: var(--muted) !important;
      font-weight: 700 !important;
      direction: rtl !important;
      text-align: right !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
      color: #6ee7b7 !important;
      font-weight: 800 !important;
      direction: rtl !important;
      text-align: right !important;
    }

    /* الشريط الجانبي */
    section[data-testid="stSidebar"] {
      background: linear-gradient(180deg, #06110d 0%, #0b1a14 50%, #0f241c 100%);
      border-left: 1px solid rgba(52, 211, 153, 0.15);
    }
    section[data-testid="stSidebar"] * {
      color: #e8f8ef !important;
      font-family: 'Cairo', sans-serif !important;
      direction: rtl !important;
      text-align: right !important;
    }

    h1, h2, h3, h4 {
      color: #a7f3d0 !important;
      font-weight: 800 !important;
      direction: rtl !important;
      text-align: right !important;
    }

    .stAlert, [data-testid="stAlert"] {
      border-radius: 14px !important;
      font-family: 'Cairo', sans-serif !important;
      direction: rtl !important;
      text-align: right !important;
      background: #15231d !important;
      color: #e8f8ef !important;
      border: 1px solid var(--line) !important;
    }

    /* حقول الإدخال */
    .stSelectbox label, .stSlider label, .stNumberInput label,
    .stRadio label, .stCheckbox label, .stMultiSelect label {
      direction: rtl !important;
      text-align: right !important;
      font-weight: 700 !important;
      color: #a7f3d0 !important;
    }

    div[data-baseweb="select"] > div,
    .stTextInput input, .stNumberInput input {
      border-radius: 10px !important;
      border-color: rgba(52, 211, 153, 0.3) !important;
      background: #101a16 !important;
      color: #e8f8ef !important;
      font-family: 'Cairo', sans-serif !important;
    }

    [data-baseweb="menu"],
    [data-baseweb="popover"] {
      background: #15231d !important;
      color: #e8f8ef !important;
    }

    /* جداول */
    .stDataFrame, [data-testid="stDataFrame"] {
      background: #121c18 !important;
      border-radius: 12px;
    }

    /* شريط التقدم */
    .stProgress > div > div > div > div {
      background: linear-gradient(90deg, #047857, #34d399) !important;
    }

    hr {
      border-color: rgba(52, 211, 153, 0.18) !important;
    }
"""


@st.cache_data(show_spinner=False)
def _app_stylesheet(font_stamp: str) -> str:
    """صفحة الأنماط مع خط القاهرة مضمّناً، بلا طلب خارجي عند أول فتح."""
    if not font_stamp:
        raise RuntimeError("ملفات خط القاهرة غير موجودة")
    return "<style>\n" + cairo_font_face_css() + "\n" + _APP_CSS + "\n</style>"


st.markdown(_app_stylesheet(cairo_font_stamp()), unsafe_allow_html=True)

NET_NAMES = {
    "erdos_renyi": "عشوائية (Erdős–Rényi)",
    "watts_strogatz": "عالم صغير (Watts–Strogatz)",
    "barabasi_albert": "خالية من المقياس (Barabási–Albert)",
}


def _fmt_mean_std(exp, key: str, digits: int = 2) -> str:
    """Format a repeated-run metric as mean ± std, matching the mean curve."""
    mean = exp.mean_metrics.get(key)
    std = exp.std_metrics.get(key, 0.0)
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return "—"
    if std is None or (isinstance(std, float) and np.isnan(std)):
        std = 0.0
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _clean_numbers(mapping: dict) -> dict:
    cleaned = {}
    for key, value in mapping.items():
        if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
            cleaned[key] = None
        else:
            cleaned[key] = value
    return cleaned


def _warn_disconnected(exp, label: str) -> None:
    n_disc = exp.disconnected_run_count()
    if n_disc <= 0:
        return
    st.warning(
        f"تحذير: شبكة {label} غير متصلة في {n_disc} من {exp.n_repetitions} تكرارات. "
        "العدوى لا تنتقل بين المكوّنات المنفصلة، فقد يعكس معدل الهجوم تجزؤ الشبكة "
        "لا طوبولوجيتها فقط."
    )


def _warn_step_limit(count: int, total: int, label: str | None = None) -> None:
    """Arabic warning when a run stops at max_steps with infected nodes left."""
    if count <= 0:
        return
    where = f"في شبكة {label}: " if label else ""
    if total <= 1:
        st.warning(
            "تحذير: توقفت المحاكاة عند الحد الأقصى للخطوات وما زال هناك مصابون. "
            "معدل الهجوم ونسبة الإصابة النهائية هنا حدّ أدنى فقط، لأن الوباء لم يكتمل بعد."
        )
        return
    st.warning(
        f"تحذير: {where}{count} من {total} تكرارات بلغت الحد الأقصى للخطوات مع بقاء مصابين. "
        "في هذه التكرارات معدل الهجوم ونسبة الإصابة النهائية حدّ أدنى فقط، "
        "لأن الوباء لم يكتمل بعد."
    )


def _consume_flag(name: str) -> bool:
    if not st.session_state.get(name):
        return False
    del st.session_state[name]
    return True

for key, default in {
    "graph": None,
    "stats": None,
    "net_type": "watts_strogatz",
    "net_params": {},
    "result": None,
    "metrics": None,
    "experiment": None,
    "comparison": None,
    "sensitivity": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# نوايا التلوين تُطبَّق قبل إنشاء مربع الاختيار حتى لا يُعاد ضبطه وحده
if _consume_flag("disarm_network_coloring"):
    st.session_state["net_show_final"] = False
if _consume_flag("arm_network_coloring"):
    st.session_state["net_show_final"] = True

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Modeling &amp; Simulation</div>
      <h1>محاكاة قائمة على الوكلاء لانتشار الأوبئة في الشبكات الاجتماعية</h1>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_overview, tab_network, tab_sim, tab_compare, tab_sens = st.tabs(
    [
        "نظرة عامة",
        "الشبكة",
        "المحاكاة والنتائج",
        "مقارنة الشبكات",
        "تحليل الحساسية",
    ]
)

# ===========================================================================
# تبويب: نظرة عامة
# ===========================================================================
with tab_overview:
    st.subheader("فكرة المشروع")
    st.write(
        "ندرس كيف ينتشر مرض وفق نموذج SIR عبر شبكة اجتماعية حقيقية، "
        "وليس عبر معادلات مجمّعة فقط. كل شخص = وكيل، والعدوى تتم عبر الجيران."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="soft-card state-s"><h3>S — قابل للإصابة</h3>'
            "<p>لم يُصب بعد، ويمكن أن ينتقل إليه المرض من جيرانه المصابين.</p></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="soft-card state-i"><h3>I — مصاب</h3>'
            "<p>يحمل المرض وينقله محلياً إلى الجيران القابلين للإصابة.</p></div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="soft-card state-r"><h3>R — متعافٍ</h3>'
            "<p>تعافى واكتسب مناعة دائمة، فلا يعود للإصابة في هذا النموذج.</p></div>",
            unsafe_allow_html=True,
        )

    st.subheader("قانون العدوى المحلي")
    st.latex(r"P_i = 1 - (1 - \beta)^{k_i}")
    st.caption(
        "kᵢ = عدد الجيران المصابين للوكيل i — β احتمال انتقال العدوى من جار واحد — "
        "γ احتمال التعافي في كل خطوة"
    )

    st.subheader("الشبكات الثلاث")
    n1, n2, n3 = st.columns(3)
    with n1:
        st.markdown(
            '<div class="soft-card"><h3>عشوائية</h3>'
            "<p>كل زوج من الأفراد يتصل باحتمال معيّن بشكل عشوائي.</p></div>",
            unsafe_allow_html=True,
        )
    with n2:
        st.markdown(
            '<div class="soft-card"><h3>عالم صغير</h3>'
            "<p>جيران قريبون مع إعادة توصيل بسيطة → مسارات قصيرة.</p></div>",
            unsafe_allow_html=True,
        )
    with n3:
        st.markdown(
            '<div class="soft-card"><h3>خالية من المقياس</h3>'
            "<p>وجود محاور (hubs) عالية الاتصال تؤثر بقوة على الانتشار.</p></div>",
            unsafe_allow_html=True,
        )

    st.subheader("لماذا ABM وليس SIR فقط؟")
    st.markdown(
        '<div class="soft-card"><p>'
        "في النموذج التجميعي نفترض خلطاً متجانساً بلا شبكة. هنا البنية مهمة: "
        "من يتصل بمن يغيّر سرعة الانتشار وذروته. منحنيات S/I/R ناتج عن محاكاة الوكلاء."
        "</p></div>",
        unsafe_allow_html=True,
    )

# ===========================================================================
# تبويب: الشبكة
# ===========================================================================
with tab_network:
    st.subheader("توليد الشبكة")
    st.info(
        "ابنِ الشبكة هنا ثم فعّل **استخدم الشبكة الجاهزة** في تبويب المحاكاة "
        "ليتم تشغيل الوباء على **نفس الشبكة حرفياً**. بعد المحاكاة يظهر المتعافون R بالأخضر."
    )
    left, right = st.columns([1, 2])

    with left:
        net_type = st.selectbox(
            "نوع الشبكة",
            list(NET_NAMES.keys()),
            format_func=lambda x: NET_NAMES[x],
        )
        n = st.slider("عدد الأفراد N", 20, 300, 80, 10)
        seed = st.number_input("البذرة العشوائية", 0, 99999, 42)
        max_show = st.slider("حد العرض للرسم", 30, 200, 100, 10)
        fair = st.checkbox("درجة متوسطة متقاربة للمقارنة", value=True)#درجة متوسطة متقاربة للمقارنة
        target_k = st.slider("الدرجة المستهدفة", 2.0, 10.0, 4.0, 0.5) if fair else 4.0#الدرجة المستهدفة

        params = {}
        if fair:
            params = {
                k: v
                for k, v in NetworkGenerator.comparable_parameters(n, target_k)[net_type].items()
                if k != "n"
            }
            st.caption(f"المعاملات: {params}")
        elif net_type == "erdos_renyi":
            params = {"p": st.slider("احتمال الاتصال p", 0.01, 0.5, 0.05, 0.01)}
        elif net_type == "watts_strogatz":
            k = st.slider("عدد الجيران k", 2, min(20, n - 1 if n > 2 else 2), 4, 2)
            params = {"k": k if k % 2 == 0 else k - 1, "p": st.slider("إعادة التوصيل", 0.0, 1.0, 0.1, 0.05)}
        else:
            params = {"m": st.slider("عدد الحواف الجديدة m", 1, min(10, n - 1), 2)}

        preview_infected = st.slider(
            "مصابون أوليون للعرض (قبل المحاكاة)",
            0,
            min(20, n),
            2,
            help="للتوضيح قبل التشغيل فقط",
        )

        result_for_color = st.session_state.result
        sim_graph = getattr(result_for_color, "graph", None) if result_for_color is not None else None
        same_graph = (
            st.session_state.graph is not None
            and sim_graph is not None
            and st.session_state.graph is sim_graph
        )
        show_sim_states = False
        if same_graph:
            if "net_show_final" not in st.session_state:
                st.session_state.net_show_final = True
            show_sim_states = st.checkbox(
                "عرض نتائج آخر محاكاة على الشبكة (S/I/R بما فيهم المتعافون)",
                key="net_show_final",
            )
        elif result_for_color is not None and st.session_state.graph is not None:
            st.caption(
                "تلوين S/I/R يُرسم على الشبكة التي نُفِّذت عليها المحاكاة. "
                "الشبكة الحالية في هذا التبويب مختلفة، لذلك لا نلوّنها بنتائج تشغيل آخر."
            )

        if st.button("توليد الشبكة", type="primary"):
            try:
                g, used = NetworkGenerator.generate(net_type, n, seed=int(seed), **params)
                st.session_state.graph = g
                st.session_state.stats = NetworkGenerator.compute_stats(g, net_type, used)
                st.session_state.net_type = net_type
                st.session_state.net_params = {k: v for k, v in used.items() if k not in ("n", "seed")}
                st.session_state.network_seed = int(seed)
                # شبكة جديدة: نتائج المحاكاة السابقة لم تَعُد تصف هذا الرسم
                st.session_state.result = None
                st.session_state.metrics = None
                st.session_state.experiment = None
                st.session_state.network_state_counts = None
                st.session_state.show_final_states = False
                st.session_state.disarm_network_coloring = True
                st.session_state.arm_network_coloring = False
                st.success("تم توليد الشبكة — يمكن استخدامها حرفياً من تبويب المحاكاة")
            except Exception as exc:
                st.error(f"خطأ: {exc}")

    # بعد التوليد قد تتغير الشبكة أو تُمسح النتائج؛ لا نلوّن رسماً قديماً
    sim_graph = getattr(st.session_state.result, "graph", None) if st.session_state.result is not None else None
    same_graph = (
        st.session_state.graph is not None
        and sim_graph is not None
        and st.session_state.graph is sim_graph
    )
    if not same_graph:
        show_sim_states = False

    with right:
        if st.session_state.stats is None:
            st.info("ولّد شبكة من اللوحة اليسرى.")
        else:
            s = st.session_state.stats
            g = st.session_state.graph
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("العقد", s.n_nodes)
            m2.metric("الحواف", s.n_edges)
            m3.metric("متوسط الدرجة", f"{s.average_degree:.2f}")
            m4.metric("التكتل", f"{s.average_clustering:.3f}")
            m5, m6, m7 = st.columns(3)
            m5.metric("الكثافة", f"{s.density:.4f}")
            m6.metric(
                "متوسط أقصر مسار",
                f"{s.average_shortest_path:.3f}" if s.average_shortest_path else "غير معرّف",
            )
            m7.metric("متصلة؟", "نعم" if s.is_connected else f"لا ({s.n_components})")
            if not s.is_connected:
                st.warning("الشبكة غير متصلة — يُحسب أقصر مسار على أكبر مكوّن فقط.")

            if show_sim_states and same_graph and st.session_state.result is not None:
                states = dict(st.session_state.result.final_states)
                counts = {"S": 0, "I": 0, "R": 0}
                for v in states.values():
                    counts[v] = counts.get(v, 0) + 1
                title = (
                    f"بعد المحاكاة — S={counts['S']} | I={counts['I']} | R={counts['R']}"
                )
                cs, ci, cr = st.columns(3)
                cs.metric("قابل للإصابة S", counts["S"])
                ci.metric("مصاب I", counts["I"])
                cr.metric("متعافٍ R", counts["R"])
            else:
                n_inf = int(preview_infected)
                nodes = list(g.nodes())
                rng = np.random.default_rng(int(seed) + 17) #seed زيادة بـ 17 لتجنب التطابق في المحاكاة.
                chosen = (
                    [int(x) for x in rng.choice(nodes, size=min(n_inf, len(nodes)), replace=False)]
                    if n_inf > 0 and nodes
                    else []
                )
                states = {int(nid): ("I" if int(nid) in chosen else "S") for nid in nodes}
                title = f"قبل المحاكاة — {len(chosen)} مصاب أولي (لا متعافين بعد)"

            st.plotly_chart(
                plot_network(
                    g,
                    states=states,
                    max_display_nodes=max_show,
                    title=title,
                    seed=int(seed),
                ),
                use_container_width=True,
            )
            st.caption(
                "الأزرق = S · الأحمر = I · الأخضر = R. "
                "بعد تشغيل المحاكاة فعّل عرض النتائج أو ارجع لهذا التبويب لرؤية المتعافين."
            )
            st.plotly_chart(
                plot_degree_distribution(s.degree_distribution),
                use_container_width=True,
            )

# ===========================================================================
# تبويب: المحاكاة والنتائج
# ===========================================================================
with tab_sim:
    st.subheader("تشغيل المحاكاة")
    sc1, sc2 = st.columns([1, 2])

    with sc1:
        has_graph = st.session_state.graph is not None
        use_ready = False
        if has_graph:
            use_ready = st.checkbox("استخدم الشبكة الجاهزة", value=True, key="use_ready_net")

        ready_graph = None
        if use_ready and has_graph:
            ready_graph = st.session_state.graph
            n_sim = int(ready_graph.number_of_nodes())
            net_sim = st.session_state.net_type
            params_sim = dict(st.session_state.net_params or {})
            st.success(
                f"سيتم استخدام **نفس الشبكة** المولَّدة في تبويب الشبكة "
                f"({NET_NAMES.get(net_sim, net_sim)} — N={n_sim})"
            )
        else:
            if has_graph:
                st.caption("الخيار غير مفعّل — سيتم توليد شبكة جديدة عند التشغيل.")
            net_sim = st.selectbox(
                "الشبكة",
                list(NET_NAMES.keys()),
                format_func=lambda x: NET_NAMES[x],
                key="sim_net",
            )
            n_sim = st.slider("N", 20, 250, 60, 10, key="sim_n")
            params_sim = {
                k: v
                for k, v in NetworkGenerator.comparable_parameters(n_sim, 4.0)[net_sim].items()
                if k != "n"
            }

        beta = st.slider("احتمال العدوى β", 0.0, 1.0, 0.3, 0.01)
        gamma = st.slider("احتمال التعافي γ", 0.0, 1.0, 0.1, 0.01)
        init_i = st.slider(
            "مصابون في البداية",
            min_value=0,
            max_value=int(n_sim),
            value=min(2, int(n_sim)),
        )
        steps = st.slider("عدد الخطوات", 10, 300, 80, 10)
        seed_sim = st.number_input(
            "بذرة عشوائية الوباء",
            0,
            99999,
            42,
            key="sim_seed",
            help="تؤثر على مسار العدوى/التعافي. عند استخدام الشبكة الجاهزة لا تُعاد توليد الروابط.",
        )
        reps = st.slider("عدد التكرارات", 1, 20, 5)

        cfg = SimulationConfig(
            n=n_sim,
            beta=float(beta),
            gamma=float(gamma),
            initial_infected=int(init_i),
            max_steps=int(steps),
            seed=int(seed_sim),
            network_type=net_sim,
            network_params=params_sim,
        )
        runner = ExperimentRunner(base_seed=int(seed_sim))

        def _store_result_states(res) -> None:
            """حدّث تلوين تبويب الشبكة بالحالات النهائية S/I/R."""
            st.session_state.result = res
            st.session_state.metrics = compute_metrics(res)
            st.session_state.show_final_states = True
            # يُفعَّل في بداية التشغيل التالي، قبل إنشاء مربع الاختيار
            st.session_state.arm_network_coloring = True
            counts = {"S": 0, "I": 0, "R": 0}
            for v in res.final_states.values():
                counts[v] = counts.get(v, 0) + 1
            st.session_state.network_state_counts = counts

        b1, b2 = st.columns(2)
        if b1.button("تشغيل مرة واحدة", type="primary"):
            try:
                cfg.validate()
                res = runner.run_single(cfg, graph=ready_graph)
                st.session_state.experiment = None
                _store_result_states(res)
                st.success(
                    "انتهت المحاكاة — الحالات النهائية (بما فيها المتعافون R) "
                    "صارت متاحة على رسم الشبكة."
                )
            except Exception as exc:
                st.error(str(exc))

        if b2.button(f"تشغيل {reps} تكرارات"):
            try:
                cfg.validate()
                bar = st.progress(0.0)

                def _cb(done, total):
                    bar.progress(done / total)

                exp = runner.run_repeated(
                    cfg,
                    n_repetitions=int(reps),
                    progress_callback=_cb,
                    graph=ready_graph,
                )
                st.session_state.experiment = exp
                _store_result_states(exp.raw_results[-1])
                st.success("انتهت التكرارات — آخر تشغيل ملوّن على الشبكة بـ S/I/R")
            except Exception as exc:
                st.error(str(exc))

    with sc2:
        if st.session_state.result is None:
            st.info("شغّل محاكاة لعرض النتائج هنا.")
        else:
            exp = st.session_state.experiment
            m = st.session_state.metrics
            k1, k2, k3, k4 = st.columns(4)
            if exp is not None:
                k1.metric("إجمالي المصابين", _fmt_mean_std(exp, "total_infected"))
                k2.metric("ذروة الإصابة", _fmt_mean_std(exp, "peak_infected"))
                k3.metric("زمن الذروة", _fmt_mean_std(exp, "time_to_peak"))
                k4.metric("معدل الهجوم", _fmt_mean_std(exp, "attack_rate", 3))
                st.caption(
                    "البطاقات والمنحنى يعرضان متوسط التكرارات ± الانحراف المعياري، "
                    "بما يتوافق مع منحنى المتوسط."
                )
                _warn_step_limit(exp.censored_run_count(), exp.n_repetitions)
            else:
                k1.metric("إجمالي المصابين", m.total_infected)
                k2.metric("ذروة الإصابة", m.peak_infected)
                k3.metric("زمن الذروة", m.time_to_peak if m.time_to_peak is not None else "—")
                k4.metric("معدل الهجوم", f"{m.attack_rate:.3f}")
                _warn_step_limit(
                    1 if st.session_state.result.reached_step_limit() else 0,
                    1,
                )

            if exp is not None:
                st.plotly_chart(
                    plot_aggregated_sir(exp.aggregated_history),
                    use_container_width=True,
                )
                st.dataframe(exp.summary_table(), use_container_width=True)
            else:
                st.plotly_chart(
                    plot_sir_curves(st.session_state.result.history),
                    use_container_width=True,
                )
                st.dataframe(st.session_state.result.history, use_container_width=True)

            # شبكة ملونة بالحالات النهائية للشبكة التي نُفِّذت عليها المحاكاة فعلاً
            simulated = getattr(st.session_state.result, "graph", None)
            if simulated is not None:
                counts = st.session_state.get("network_state_counts") or {}
                c1, c2, c3 = st.columns(3)
                c1.metric("S", counts.get("S", "—"))
                c2.metric("I", counts.get("I", "—"))
                c3.metric("R متعافون", counts.get("R", "—"))
                if exp is not None:
                    st.caption("ألوان العقد لحالات آخر تكرار؛ المؤشرات أعلاه هي المتوسط.")
                st.plotly_chart(
                    plot_network(
                        simulated,
                        states=dict(st.session_state.result.final_states),
                        max_display_nodes=120,
                        title="الشبكة بعد المحاكاة (S / I / R)",
                        seed=int(st.session_state.result.config.seed or 42),
                    ),
                    use_container_width=True,
                )

            out = Path("outputs")
            out.mkdir(exist_ok=True)
            if st.button("تصدير النتائج"):
                stored_exp = st.session_state.experiment
                stored_res = st.session_state.result
                if stored_exp is not None:
                    export_cfg = stored_exp.config
                    extra = {
                        "n_repetitions": stored_exp.n_repetitions,
                        "metrics_mean": _clean_numbers(stored_exp.mean_metrics),
                        "metrics_std": _clean_numbers(stored_exp.std_metrics),
                        "replication_seeds": [
                            int(stored_exp.config.seed or 0) + i
                            for i in range(stored_exp.n_repetitions)
                        ],
                    }
                    ExperimentRunner.export_metrics_csv(
                        stored_exp, out / "مؤشرات_التكرارات.csv"
                    )
                    stats_source = stored_exp.raw_results[-1]
                else:
                    export_cfg = stored_res.config
                    extra = {
                        "n_repetitions": 1,
                        "metrics": m.to_dict(),
                    }
                    stats_source = stored_res
                used_params = {}
                if stats_source.network_stats:
                    used_params = stats_source.network_stats.get("parameters") or {}
                extra["reused_graph"] = bool(used_params.get("reused_graph"))
                ExperimentRunner.export_timeseries_csv(
                    stored_exp or stored_res,
                    out / "سلاسل_زمنية.csv",
                )
                ExperimentRunner.export_config_json(
                    export_cfg,
                    out / "إعدادات.json",
                    extra=extra,
                )
                st.success("تم الحفظ في مجلد outputs/")

# ===========================================================================
# تبويب: مقارنة الشبكات
# ===========================================================================
with tab_compare:
    st.subheader("مقارنة عادلة بين الشبكات الثلاث")
    st.caption("نفس β و γ و N، مع درجات متوسطة متقاربة.")

    cc1, cc2 = st.columns([1, 2])
    with cc1:
        cn = st.slider("N", 30, 200, 60, 10, key="cmp_n")
        cb = st.slider("β", 0.05, 0.8, 0.3, 0.05, key="cmp_b")
        cg = st.slider("γ", 0.05, 0.5, 0.1, 0.05, key="cmp_g")
        creps = st.slider("تكرارات لكل شبكة", 1, 10, 3, key="cmp_r")
        csteps = st.slider("الخطوات", 20, 150, 60, 10, key="cmp_s")
        cseed = st.number_input("البذرة", 0, 99999, 42, key="cmp_seed")

        if st.button("ابدأ المقارنة", type="primary"):
            try:
                bar = st.progress(0.0)
                done_nets = {"i": 0}

                def _pcb(nt, done, total):
                    bar.progress(min((done_nets["i"] + done / total) / 3, 1.0))
                    if done == total:
                        done_nets["i"] += 1

                st.session_state.comparison = ExperimentRunner(base_seed=int(cseed)).compare_networks(
                    n=cn,
                    beta=float(cb),
                    gamma=float(cg),
                    initial_infected=2,
                    max_steps=int(csteps),
                    target_avg_degree=4.0,
                    n_repetitions=int(creps),
                    seed=int(cseed),
                    progress_callback=_pcb,
                )
                st.success("اكتملت المقارنة")
            except Exception as exc:
                st.error(str(exc))

    with cc2:
        comp = st.session_state.comparison
        if comp is None:
            st.info("اضغط «ابدأ المقارنة».")
        else:
            for nt, exp in comp.items():
                label = NET_NAMES[nt]
                _warn_disconnected(exp, label)
                _warn_step_limit(exp.censored_run_count(), exp.n_repetitions, label)
            st.plotly_chart(
                plot_comparison_curves({k: v.aggregated_history for k, v in comp.items()}),
                use_container_width=True,
            )
            rows = []
            for nt, exp in comp.items():
                label = NET_NAMES[nt]
                rows.append(
                    {
                        "الشبكة": label,
                        "network_type": nt,
                        "معدل الهجوم": exp.mean_metrics.get("attack_rate"),
                        "ذروة الإصابة": exp.mean_metrics.get("peak_infected"),
                        "زمن الذروة": exp.mean_metrics.get("time_to_peak"),
                        "متوسط الدرجة": exp.average_degree_across_runs(),
                        "attack_rate_mean": exp.mean_metrics.get("attack_rate"),
                        "peak_infected_mean": exp.mean_metrics.get("peak_infected"),
                        "time_to_peak_mean": exp.mean_metrics.get("time_to_peak"),
                    }
                )
            sdf = pd.DataFrame(rows)
            st.dataframe(
                sdf[["الشبكة", "معدل الهجوم", "ذروة الإصابة", "زمن الذروة", "متوسط الدرجة"]],
                use_container_width=True,
            )
            st.plotly_chart(plot_metrics_bars(sdf), use_container_width=True)
            if st.button("تصدير المقارنة"):
                Path("outputs").mkdir(exist_ok=True)
                ExperimentRunner.export_comparison_csv(comp, Path("outputs/مقارنة_الشبكات.csv"))
                st.success("تم الحفظ")

# ===========================================================================
# تبويب: تحليل الحساسية
# ===========================================================================
with tab_sens:
    st.subheader("تأثير β و γ ونوع الشبكة")
    mode = st.radio("نوع التحليل", ["مسح β × γ لشبكة واحدة", "مقارنة الشبكات عبر β"], horizontal=True)

    sn = st.slider("N", 30, 120, 50, 10, key="sens_n")
    sreps = st.slider("تكرارات لكل نقطة", 1, 8, 2, key="sens_r")
    sseed = st.number_input("البذرة", 0, 99999, 42, key="sens_seed")
    runner = ExperimentRunner(base_seed=int(sseed))

    if mode.startswith("مسح"):
        snet = st.selectbox(
            "الشبكة",
            list(NET_NAMES.keys()),
            format_func=lambda x: NET_NAMES[x],
            index=1,
            key="sens_net",
        )
        heat_params = {
            k: v
            for k, v in NetworkGenerator.comparable_parameters(sn, 4.0)[snet].items()
            if k != "n"
        }
        st.caption(
            "معاملات الشبكة مضبوطة على متوسط درجة مستهدف ≈ 4، كما في المقارنة، "
            "حتى لا يختلط أثر الطوبولوجيا باختلاف الكثافة بين ER و WS و BA. "
            f"المعاملات: {heat_params}"
        )
        betas = st.multiselect("قيم β", [0.1, 0.2, 0.3, 0.5], default=[0.1, 0.2, 0.3, 0.5])
        gammas = st.multiselect("قيم γ", [0.05, 0.1, 0.2, 0.4], default=[0.05, 0.1, 0.2, 0.4])
        if st.button("تشغيل المسح", type="primary") and betas and gammas:
            bar = st.progress(0.0)
            df = runner.sensitivity_analysis(
                n=sn,
                network_type=snet,
                network_params=heat_params,
                beta_values=betas,
                gamma_values=gammas,
                max_steps=50,
                n_repetitions=int(sreps),
                seed=int(sseed),
                target_avg_degree=4.0,
                progress_callback=lambda d, t: bar.progress(d / t),
            )
            st.session_state.sensitivity = ("heat", df)
            st.success("تم")
    else:
        st.caption(
            "تُقارَن الشبكات الثلاث عند متوسط درجة مستهدف ≈ 4 حتى تبقى المقارنة عادلة."
        )
        betas = st.multiselect(
            "قيم β",
            [0.1, 0.2, 0.3, 0.5, 0.7],
            default=[0.1, 0.2, 0.3, 0.5],
            key="sens_b2",
        )
        if st.button("تشغيل مقارنة الحساسية", type="primary") and betas:
            bar = st.progress(0.0)
            df = runner.sensitivity_by_network(
                n=sn,
                beta_values=betas,
                gamma=0.1,
                max_steps=50,
                n_repetitions=int(sreps),
                seed=int(sseed),
                progress_callback=lambda d, t: bar.progress(d / t),
            )
            st.session_state.sensitivity = ("net", df)
            st.success("تم")

    sens = st.session_state.sensitivity
    if sens is not None:
        kind, df = sens
        if kind == "heat":
            st.plotly_chart(plot_sensitivity_heatmap(df), use_container_width=True)
        else:
            st.plotly_chart(plot_attack_rate_by_network(df), use_container_width=True)
        st.dataframe(df, use_container_width=True)
        if st.button("تصدير الحساسية"):
            Path("outputs").mkdir(exist_ok=True)
            df.to_csv(Path("outputs/تحليل_الحساسية.csv"), index=False)
            st.success("تم الحفظ")
