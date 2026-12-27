"""Lightning Alley — Florida.

Where lightning hits people: NOAA lightning strikes intersected with
Census tracts and ACS demographics, Florida 2024.

Data: BigQuery public data, 0.1% block sample of the 125.8B-row NOAA
lightning table, joined to Census tracts and ACS 5-year 2020. Counts are
sampled estimates (x1000 scaling); rankings and relative patterns are
the reliable signal, not the absolute totals. See "How the numbers work".
"""

import json
import math

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Lightning Alley — Florida 2024",
    page_icon="⚡",
    layout="wide",
)

SCORES_CSV = "florida_tract_strikes_2024.csv"
GEOJSON = "florida_tracts.geojson"

FLORIDA_TRACTS = 4245


@st.cache_data
def load_data(scores_csv, geojson_path):
    # File paths are arguments (not globals) so the cache key changes
    # whenever the data files change; otherwise a redeploy can serve stale
    # data after the file names switch.
    df = pd.read_csv(
        scores_csv,
        dtype={"geo_id": str, "county_fips_code": str, "tract_name": str},
    )
    with open(geojson_path) as fh:
        geo = json.load(fh)
    return df, geo


df, geo = load_data(SCORES_CSV, GEOJSON)
df = df.sort_values("est_strikes", ascending=False).reset_index(drop=True)
df["rank"] = df.index + 1
N = len(df)

# Log scale for the map: estimated strikes span four orders of magnitude.
df["log_est"] = np.log10(df["est_strikes"].clip(lower=1))
df["label"] = df["tract_name"] + ", " + df["county_name"]
df["est_fmt"] = df["est_strikes"].map(lambda v: f"{int(v):,}")
df["sampled_fmt"] = df["sampled_strikes"].map(lambda v: f"{int(v):,}")
df["income_fmt"] = df["median_income"].map(
    lambda v: f"${int(v):,}" if pd.notna(v) else "—"
)
df["pop_fmt"] = df["total_pop"].map(
    lambda v: f"{int(v):,}" if pd.notna(v) else "—"
)
df["per1000_fmt"] = df["est_strikes_per_1000_people"].map(
    lambda v: f"{v:,.0f}" if pd.notna(v) and v < 1_000_000 else "—"
)

# --- Header ---
st.markdown(
    '<div style="font-size:12px;letter-spacing:0.18em;font-weight:600;'
    'opacity:0.6;margin-bottom:2px">LIGHTNING ALLEY &middot; NOAA + CENSUS</div>'
    '<div style="font-size:42px;font-weight:800;line-height:1.05">'
    'Where Lightning Hits People</div>'
    '<div style="font-size:19px;font-weight:600;opacity:0.85;margin-top:6px">'
    'Florida census tracts, 2024 &mdash; lightning strikes crossed with '
    'who lives there</div>'
    '<div style="font-size:13px;opacity:0.6;margin-top:4px">'
    'NOAA lightning, 0.1% sample &middot; Census tracts &middot; ACS '
    '5-year 2020 &middot; Counts are sampled estimates, rankings are the '
    f"story &middot; {N:,} tracts with lightning of {FLORIDA_TRACTS:,}</div>"
    '<div style="height:3px;width:120px;border-radius:2px;margin:14px 0 18px 0;'
    'background:linear-gradient(90deg,#5EEAD4,#7C6FF0)"></div>',
    unsafe_allow_html=True,
)

# --- KPIs ---
# Rounded cards (not st.metric: metric values never wrap, so a long tract
# label gets cut off with an ellipsis). The strip shares the map's dark
# surface language, so it reads as one band flowing into the map below.
def kpi_card(label, value, sub="", accent=False):
    accent_css = "border-top:3px solid #5EEAD4;" if accent else ""
    value_css = "color:#5EEAD4;" if accent else ""
    st.markdown(
        f'<div style="background:rgba(127,127,127,0.08);'
        f'border:1px solid rgba(127,127,127,0.18);border-radius:14px;'
        f'padding:14px 16px;line-height:1.25;{accent_css}">'
        f'<div style="font-size:12px;letter-spacing:0.08em;font-weight:600;'
        f'opacity:0.65">{label.upper()}</div>'
        f'<div style="font-size:30px;font-weight:700;line-height:1.15;'
        f'{value_css}">{value}</div>'
        f'<div style="font-size:13px;opacity:0.8">{sub}</div></div>',
        unsafe_allow_html=True,
    )


top = df.iloc[0]
county_totals = df.groupby("county_name")["est_strikes"].sum().sort_values(
    ascending=False
)
top_county = county_totals.index[0]
top_county_total = int(county_totals.iloc[0])
total_sampled = int(df["sampled_strikes"].sum())
median_est = int(df["est_strikes"].median())

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card(
        "Most-struck tract",
        f"Tract {top['tract_name']}",
        f"{top['county_name']} · {top['est_fmt']} est. strikes",
        accent=True,
    )
with c2:
    kpi_card(
        "Tracts with lightning",
        f"{N:,}",
        f"of {FLORIDA_TRACTS:,} Florida tracts",
    )
with c3:
    kpi_card("Sampled strikes", f"{total_sampled:,}", "0.1% sample, 2024")
with c4:
    kpi_card(
        "Most-struck county",
        top_county,
        f"{top_county_total:,} est. strikes",
    )

# --- Map ---
st.markdown(
    '<div style="font-size:12px;letter-spacing:0.14em;font-weight:600;'
    'opacity:0.55;margin:20px 0 6px 0">WHERE THE LIGHTNING IS &middot; '
    'HOVER A TRACT FOR DETAIL &middot; COLOR IS LOG-SCALED</div>',
    unsafe_allow_html=True,
)
# Editorial Florida map: bright mint = most struck on a dark map.
# log10 scale because estimated strikes span four orders of magnitude.
fig = px.choropleth(
    df,
    geojson=geo,
    locations="geo_id",
    featureidkey="properties.geo_id",
    locationmode="geojson-id",
    color="log_est",
    color_continuous_scale=[
        (0.0, "#2D2A4A"),
        (0.35, "#7C6FF0"),
        (0.7, "#5EEAD4"),
        (1.0, "#E6FFF9"),
    ],
    range_color=(df["log_est"].min(), df["log_est"].max()),
    hover_name="label",
    custom_data=["est_fmt", "sampled_fmt", "income_fmt", "pop_fmt", "per1000_fmt"],
)
fig.update_traces(
    hovertemplate=(
        "<b style=\"font-size:15px\">%{hovertext}</b><br><br>"
        "<span style=\"font-size:20px;color:#5EEAD4\"><b>%{customdata[0]}</b></span>"
        "<span style=\"font-size:12px;color:#C7C5D6\"> est. strikes</span><br>"
        "<span style=\"color:#A8A5BC\">Sampled strikes</span> · %{customdata[1]}<br>"
        "<span style=\"color:#A8A5BC\">Median income</span> · %{customdata[2]}<br>"
        "<span style=\"color:#A8A5BC\">Population</span> · %{customdata[3]}<br>"
        "<span style=\"color:#A8A5BC\">Est. strikes / 1,000 people</span> · %{customdata[4]}<br>"
        "<extra></extra>"
    ),
    marker_line_color="#0E0D16",
    marker_line_width=0.3,
)
fig.update_layout(
    margin={"r": 0, "t": 0, "l": 0, "b": 50},
    height=560,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    hoverlabel=dict(
        bgcolor="#1E1B2E",
        bordercolor="#5EEAD4",
        font=dict(color="#FFFFFF", size=14, family="Inter, system-ui, sans-serif"),
        align="left",
    ),
    coloraxis_colorbar=dict(
        orientation="h",
        y=-0.12,
        x=0.5,
        xanchor="center",
        len=0.45,
        thickness=14,
        title=dict(text="log10 estimated strikes", side="top"),
    ),
)
fig.update_geos(
    fitbounds="locations",
    visible=False,
    bgcolor="#0E0D16",
    landcolor="#1E1B2E",
    oceancolor="#0E0D16",
    lakecolor="#0E0D16",
    subunitcolor="#3A3654",
    showland=True,
    showocean=True,
    showlakes=True,
    showsubunits=True,
    subunitwidth=0.5,
)
st.plotly_chart(fig, use_container_width=True)

# --- Ranked table ---
st.markdown("### Most-struck tracts")
table = df.head(15)[
    [
        "rank",
        "tract_name",
        "county_name",
        "est_strikes",
        "sampled_strikes",
        "median_income",
        "total_pop",
    ]
].rename(
    columns={
        "rank": "Rank",
        "tract_name": "Tract",
        "county_name": "County",
        "est_strikes": "Est. strikes",
        "sampled_strikes": "Sampled strikes",
        "median_income": "Median income ($)",
        "total_pop": "Population",
    }
)
st.dataframe(table, use_container_width=True, hide_index=True)

# --- Exposure vs income ---
st.markdown("### Exposure vs income")
st.markdown(
    "Each dot is a tract. Do richer tracts get struck more, or less? "
    "The pattern is the point — lightning does not check a pay stub."
)
scatter_df = df.dropna(subset=["median_income"]).copy()
corr = float(
    np.corrcoef(
        np.log10(scatter_df["median_income"]),
        scatter_df["log_est"],
    )[0, 1]
)
sfig = px.scatter(
    scatter_df,
    x="median_income",
    y="log_est",
    hover_name="label",
    custom_data=["est_fmt", "pop_fmt"],
    color="log_est",
    color_continuous_scale=[
        (0.0, "#2D2A4A"),
        (0.35, "#7C6FF0"),
        (0.7, "#5EEAD4"),
        (1.0, "#E6FFF9"),
    ],
    range_color=(df["log_est"].min(), df["log_est"].max()),
    labels={
        "median_income": "Median household income ($)",
        "log_est": "log10 estimated strikes",
    },
)
sfig.update_traces(
    hovertemplate=(
        "<b style=\"font-size:14px\">%{hovertext}</b><br>"
        "Median income · $%{x:,.0f}<br>"
        "Est. strikes · %{customdata[0]}<br>"
        "Population · %{customdata[1]}<br>"
        "<extra></extra>"
    ),
    marker=dict(size=6, opacity=0.75, line=dict(width=0)),
)
sfig.update_layout(
    height=420,
    margin={"r": 0, "t": 10, "l": 0, "b": 0},
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    hoverlabel=dict(
        bgcolor="#1E1B2E",
        bordercolor="#5EEAD4",
        font=dict(color="#FFFFFF", size=13, family="Inter, system-ui, sans-serif"),
        align="left",
    ),
    coloraxis_showscale=False,
    xaxis=dict(gridcolor="rgba(127,127,127,0.15)"),
    yaxis=dict(gridcolor="rgba(127,127,127,0.15)"),
)
st.plotly_chart(sfig, use_container_width=True)
corr_word = "rises" if corr > 0.15 else ("falls" if corr < -0.15 else "barely moves")
st.markdown(
    f"Correlation between log income and log strikes: **r = {corr:.2f}** — "
    f"as tract income rises, strikes {corr_word}. "
    f"The most-struck tracts skew coastal ({top_county} leads the state), "
    f"and coastal Florida skews higher-income — geography, not wealth, "
    f"is the driver."
)

# --- Tract detail ---
st.markdown("### Look closer at a tract")
# Default to the most-struck tract in Hillsborough County (Tampa).
hills_idx = df[df["county_fips_code"] == "057"].index
default_idx = int(hills_idx[0]) if len(hills_idx) else 0
choice = st.selectbox(
    "Tract",
    df["label"].tolist(),
    index=default_idx,
)
row = df[df["label"] == choice].iloc[0]
d1, d2, d3, d4 = st.columns(4)
d1.metric("Estimated strikes", f"{int(row['est_strikes']):,}")
d2.metric("Rank", f"#{int(row['rank'])} of {N:,}")
d3.metric(
    "Median household income",
    f"${int(row['median_income']):,}" if pd.notna(row["median_income"]) else "—",
)
d4.metric(
    "Population",
    f"{int(row['total_pop']):,}" if pd.notna(row["total_pop"]) else "—",
)
per1000 = row["est_strikes_per_1000_people"]
per1000_txt = (
    f"{per1000:,.0f}"
    if pd.notna(per1000) and per1000 < 1_000_000
    else "not meaningful here (tiny or missing population)"
)
st.markdown(
    f"**Tract {row['tract_name']}, {row['county_name']}** had "
    f"{int(row['sampled_strikes']):,} strikes in the 0.1% sample, scaling to "
    f"about {int(row['est_strikes']):,} estimated strikes in 2024 — rank "
    f"#{int(row['rank'])} of {N:,} tracts with lightning. Estimated strikes "
    f"per 1,000 residents: {per1000_txt}."
)

# --- Ask the data ---
st.markdown("### Ask the data")
st.markdown(
    "A demo of the NLP-to-SQL pattern: pick a question (or type your own) "
    "and it runs against the Florida extract below. The live version will "
    "have Claude write the SQL and run it against BigQuery with a dry-run "
    "guardrail first."
)


def _fmt_int(v):
    return f"{int(v):,}"


QUESTIONS = [
    "Which census tract got struck the most?",
    "Which county has the most lightning?",
    "Do richer tracts get struck more or less?",
    "How many Florida tracts had lightning in 2024?",
    "Where does Tampa rank?",
    "What's the typical (median) tract's strike count?",
]


def answer_question(q):
    """Return (answer markdown, SQL text) for a canned question."""
    if q == QUESTIONS[0]:
        r = df.iloc[0]
        return (
            f"**Tract {r['tract_name']}, {r['county_name']}** — "
            f"{_fmt_int(r['est_strikes'])} estimated strikes in 2024 "
            f"({_fmt_int(r['sampled_strikes'])} in the sample).",
            "SELECT tract_name, county_fips_code, est_strikes\n"
            "FROM `vlad-project-280618.lightning_demo"
            ".florida_tract_strikes_2024_sample001`\n"
            "ORDER BY est_strikes DESC LIMIT 1",
        )
    if q == QUESTIONS[1]:
        ct = (
            df.groupby("county_name")["est_strikes"]
            .sum()
            .sort_values(ascending=False)
        )
        lines = [
            f"{i + 1}. {name} — {_fmt_int(val)} est. strikes"
            for i, (name, val) in enumerate(ct.head(5).items())
        ]
        return (
            "**Top 5 counties by estimated strikes:**\n\n" + "\n\n".join(lines),
            "SELECT county_fips_code, SUM(est_strikes) AS total_strikes\n"
            "FROM `vlad-project-280618.lightning_demo"
            ".florida_tract_strikes_2024_sample001`\n"
            "GROUP BY county_fips_code ORDER BY total_strikes DESC LIMIT 5",
        )
    if q == QUESTIONS[2]:
        return (
            f"Correlation between log income and log strikes is **r = {corr:.2f}**"
            f" — as tract income rises, strikes {corr_word}. Lightning "
            f"does not favor rich or poor tracts in any strong way; where "
            f"you live in Florida matters far more than what you earn.",
            "SELECT CORR(LOG10(median_income), LOG10(est_strikes)) AS r\n"
            "FROM `vlad-project-280618.lightning_demo"
            ".florida_tract_strikes_2024_sample001`\n"
            "WHERE median_income IS NOT NULL AND est_strikes > 0",
        )
    if q == QUESTIONS[3]:
        return (
            f"**{N:,} of {FLORIDA_TRACTS:,}** Florida tracts had lightning "
            f"in the sampled 2024 days. The other "
            f"{FLORIDA_TRACTS - N:,} tracts had no strikes in the sample — "
            f"that means none on the sampled days, not necessarily none "
            f"all year.",
            "SELECT COUNT(*) AS tracts_with_lightning\n"
            "FROM `vlad-project-280618.lightning_demo"
            ".florida_tract_strikes_2024_sample001`",
        )
    if q == QUESTIONS[4]:
        hills = df[df["county_fips_code"] == "057"]
        if len(hills) == 0:
            return ("No Hillsborough County tracts in the sample.", "")
        h = hills.iloc[0]
        return (
            f"Tampa's most-struck tract is **{h['tract_name']}, "
            f"Hillsborough County** — {_fmt_int(h['est_strikes'])} "
            f"estimated strikes, rank **#{int(h['rank'])} of {N:,}**. "
            f"Hillsborough has {len(hills)} tracts with lightning in the "
            f"sample.",
            "SELECT tract_name, est_strikes\n"
            "FROM `vlad-project-280618.lightning_demo"
            ".florida_tract_strikes_2024_sample001`\n"
            "WHERE county_fips_code = '057'\n"
            "ORDER BY est_strikes DESC LIMIT 1",
        )
    if q == QUESTIONS[5]:
        return (
            f"The median tract with lightning had **{_fmt_int(median_est)}** "
            f"estimated strikes in 2024. The top tract "
            f"({df.iloc[0]['tract_name']}, "
            f"{df.iloc[0]['county_name']}) had "
            f"{_fmt_int(df.iloc[0]['est_strikes'])} — about "
            f"{int(df.iloc[0]['est_strikes'] / max(median_est, 1)):,}x the median.",
            "SELECT APPROX_QUANTILES(est_strikes, 2)[OFFSET(1)] "
            "AS median_strikes\n"
            "FROM `vlad-project-280618.lightning_demo"
            ".florida_tract_strikes_2024_sample001`",
        )
    return (None, "")


picked = st.selectbox("Example questions", QUESTIONS, index=0)
typed = st.text_input(
    "Or type your own question",
    placeholder="e.g. which county has the most lightning?",
)
q = typed.strip() if typed.strip() else picked
# Keyword match for free text: most/which county/income/rich/tampa/how many/median/typical.
low = q.lower()
if low != picked.lower() and typed.strip():
    if "tampa" in low or "hillsborough" in low:
        q = QUESTIONS[4]
    elif "county" in low or "counties" in low:
        q = QUESTIONS[1]
    elif "income" in low or "rich" in low or "poor" in low or "earn" in low:
        q = QUESTIONS[2]
    elif "how many" in low or "tracts had" in low:
        q = QUESTIONS[3]
    elif "median" in low or "typical" in low or "average" in low:
        q = QUESTIONS[5]
    elif "most" in low or "top" in low:
        q = QUESTIONS[0]
    else:
        q = None

if q is None:
    st.info(
        "I can answer the example questions above for now — try one of "
        "those. The full natural-language layer is next."
    )
else:
    ans, sql = answer_question(q)
    st.markdown(ans)
    if sql:
        st.code(sql, language="sql")

# --- Methodology ---
with st.expander("How the numbers work"):
    st.markdown(
        """
        **The lightning table is enormous.** NOAA's public lightning table
        is a single 125.8-billion-row, ~18 TB table (1990–2025), not
        per-year tables, and it is not partitioned — so an exact Florida
        join would scan ~5.5 TB and cost real money. This dashboard uses
        a **0.1% block sample** of that table for 2024, joined to Census
        tracts and ACS 5-year 2020 demographics.

        **What the sample means.** TABLESAMPLE SYSTEM takes whole storage
        blocks, so the sample is lumpy by time and place — it is roughly
        0.1% of days, with full spatial coverage on those days. Each
        tract's `est_strikes` is its sampled count × 1000. The absolute
        totals run high next to published lightning counts, so treat them
        as rough estimates: **rankings and relative patterns are the
        reliable signal**, not the exact totals. A 1% sample (10× sharper)
        is planned for January on the fresh free tier.

        **Per-1,000-people needs care.** Tracts 9800/9900 are water or
        special tracts with no ACS population, so the figure is blank
        there. Where a tract has only a handful of residents, the ratio
        explodes (the top tract shows over a billion per 1,000) — those
        are shown as not meaningful. Tracts with no strikes in the sample
        simply have no row; that means none on the sampled days, not
        necessarily none all year.

        **Sources:** NOAA lightning via BigQuery public data
        (`bigquery-public-data.noaa_lightning.lightning_strikes`);
        U.S. Census Bureau tract boundaries
        (`bigquery-public-data.geo_census_tracts`); American Community
        Survey 5-year 2020 (`bigquery-public-data.census_bureau_acs`).
        BigQuery spend to date: $0 (free tier).
        """
    )

st.caption(
    "Built by Vlad Dakev · Public data only · "
    "Code and data: github.com/vladdakev/lightning-alley-dashboard"
)
