"""Look and feel of the Streamlit app."""
import altair as alt
import streamlit as st

VIOLET, TEAL, RED, AMBER, MUTED = "#8B7CFF", "#2DD4BF", "#FB7185", "#FBBF24", "#93A0C2"

CSS = """<style>
.stApp {background:
  radial-gradient(900px 500px at 90% -10%, rgba(139,124,255,.20), transparent 60%),
  radial-gradient(700px 500px at -10% 30%, rgba(45,212,191,.10), transparent 60%), #0B1020;}
.block-container {padding-top:3.5rem; max-width:1200px;}
header[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {background:#0E1428; border-right:1px solid #222B4A;}
.hero {padding:6px 0 18px;}
.hero small {color:#2DD4BF; letter-spacing:.14em; font-weight:700; font-size:.72rem;}
.hero h1 {margin:4px 0 0; padding:0; font-size:2.35rem; line-height:1.2;
  background:linear-gradient(90deg,#fff,#B9B0FF 60%,#2DD4BF);
  -webkit-background-clip:text; background-clip:text; color:transparent;}
.hero p {color:#93A0C2; margin:6px 0 0;}
[data-testid="stMetric"], [class*="st-key-card"] {
  background:linear-gradient(160deg,rgba(34,43,78,.85),rgba(18,24,46,.85));
  border:1px solid #2A3354; border-radius:18px; box-shadow:0 10px 30px rgba(0,0,0,.25);}
[data-testid="stMetric"] {padding:16px 18px; transition:transform .2s, border-color .2s;}
[data-testid="stMetric"]:hover {transform:translateY(-3px); border-color:#8B7CFF;}
[class*="st-key-card"] {padding:18px 20px;}
.title {font-weight:700; font-size:1.05rem; margin-bottom:4px;}
.dial {width:200px; height:200px; border-radius:50%; margin:4px auto 16px;
  display:flex; align-items:center; justify-content:center;}
.dial div {width:162px; height:162px; border-radius:50%; background:#121830; display:flex;
  flex-direction:column; align-items:center; justify-content:center;}
.dial b {font-size:2.7rem; line-height:1;} .dial span {color:#93A0C2; font-size:.85rem;}
.pill {text-align:center; padding:10px; border-radius:12px; font-weight:700; margin-bottom:6px;}
.why {margin:11px 0;} .why .row {display:flex; justify-content:space-between; gap:10px;
  font-size:.9rem;}
.bar {height:7px; background:#232C4D; border-radius:6px; margin-top:5px;}
.bar div {height:7px; border-radius:6px;}
</style>"""


def setup():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(kicker, title, subtitle):
    st.markdown(f'<div class="hero"><small>{kicker}</small><h1>{title}</h1>'
                f'<p>{subtitle}</p></div>', unsafe_allow_html=True)


def card(key, title=None):
    box = st.container(key=f"card_{key}")
    if title:
        box.markdown(f'<div class="title">{title}</div>', unsafe_allow_html=True)
    return box


def style(chart, height):
    return (chart.properties(height=height, background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#232C4D",
                            domain=False, ticks=False, labelLimit=220)
            .configure_legend(labelColor=MUTED, titleColor=MUTED))


def show(chart, height=240):
    st.altair_chart(style(chart, height), width="stretch", theme=None)


def bars(data, x, y, fmt=".0%", color=VIOLET, height=220):
    show(alt.Chart(data).mark_bar(color=color, cornerRadiusEnd=7).encode(
        x=alt.X(f"{x}:Q", axis=alt.Axis(format=fmt, title=None, tickCount=5)),
        y=alt.Y(f"{y}:N", sort=None, title=None),
        tooltip=[y, alt.Tooltip(f"{x}:Q", format=fmt)]), height)


def dial(probability, color, label):
    st.markdown(
        f'<div class="dial" style="background:conic-gradient({color} '
        f'{probability * 360:.0f}deg,#232C4D 0);box-shadow:0 0 45px {color}45">'
        f'<div><b style="color:{color}">{probability:.0%}</b><span>chance of leaving</span>'
        f'</div></div><div class="pill" style="background:{color}22;color:{color}">{label}'
        f'</div>', unsafe_allow_html=True)


def reasons(items):
    """items: (text, SHAP value). Red raises risk, teal lowers it."""
    biggest = max(abs(v) for _, v in items) or 1
    html = ""
    for text, value in items:
        color, word = (RED, "▲ raises") if value > 0 else (TEAL, "▼ lowers")
        html += (f'<div class="why"><div class="row"><span>{text}</span>'
                 f'<span style="color:{color};white-space:nowrap">{word}</span></div>'
                 f'<div class="bar"><div style="width:{abs(value) / biggest:.0%};'
                 f'background:{color}"></div></div></div>')
    st.markdown(html, unsafe_allow_html=True)
