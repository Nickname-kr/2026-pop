import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# =========================================================
# 기본 설정
# =========================================================
st.set_page_config(
    page_title="지역별 인구 구조 분석",
    page_icon="📊",
    layout="wide",
)

CSV_FILENAME = "202606_202606_연령별인구현황_월간.csv"
DATA_PERIOD = "2026년 6월"

AGE_COLUMN_PATTERN = re.compile(
    r"^2026년06월_계_(\d+)세(?:\s*이상)?$"
)


# =========================================================
# 화면 스타일
# =========================================================
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }

    div[data-testid="stMetric"] {
        background-color: #f7f8fa;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 16px;
    }

    div[data-testid="stMetricLabel"] {
        font-size: 0.95rem;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.55rem;
    }

    .small-note {
        color: #6b7280;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 공통 함수
# =========================================================
def clean_region_name(region_name):
    """
    행정구역명 뒤의 10자리 행정구역 코드를 제거합니다.

    예:
    서울특별시 종로구 (1111000000)
    -> 서울특별시 종로구
    """

    return re.sub(
        r"\s*\(\d+\)\s*$",
        "",
        str(region_name),
    ).strip()


def extract_region_code(region_name):
    """
    괄호 안의 행정구역 코드를 추출합니다.
    """

    match = re.search(
        r"\((\d+)\)\s*$",
        str(region_name),
    )

    if match:
        return match.group(1)

    return ""


def determine_region_level(region_code):
    """
    행정구역 코드의 뒷자리 형태를 이용해 행정구역 단계를 구분합니다.

    주민등록 인구 데이터의 일반적인 코드 구조:
    - 시도: 뒤 8자리가 0
    - 시군구: 뒤 5자리가 0
    - 읍면동: 나머지
    """

    code = str(region_code).strip()

    if not code:
        return "기타"

    if len(code) < 10:
        code = code.zfill(10)

    if code[2:] == "00000000":
        return "시도"

    if code[5:] == "00000":
        return "시군구"

    return "읍면동"


def format_age_label(age):
    if int(age) == 100:
        return "100세 이상"

    return f"{int(age)}세"


# =========================================================
# 데이터 불러오기 및 전처리
# =========================================================
@st.cache_data(show_spinner="인구 데이터를 불러오는 중입니다.")
def load_and_prepare_data():
    """
    CSV를 불러온 뒤 분석에 필요한 숫자형 데이터와
    연령별 인구 비율 행렬을 한 번에 생성합니다.
    """

    csv_path = Path(__file__).parent / CSV_FILENAME

    if not csv_path.exists():
        raise FileNotFoundError(
            f"'{CSV_FILENAME}' 파일을 찾을 수 없습니다. "
            "app.py와 같은 폴더에 CSV 파일을 넣어주세요."
        )

    try:
        data = pd.read_csv(
            csv_path,
            encoding="cp949",
            dtype=str,
            low_memory=False,
        )
    except UnicodeDecodeError:
        data = pd.read_csv(
            csv_path,
            encoding="utf-8-sig",
            dtype=str,
            low_memory=False,
        )

    data.columns = data.columns.str.strip()

    if "행정구역" not in data.columns:
        raise ValueError(
            "CSV 파일에서 '행정구역' 열을 찾을 수 없습니다."
        )

    data = data.dropna(subset=["행정구역"]).copy()
    data["행정구역"] = data["행정구역"].astype(str).str.strip()

    # -----------------------------------------------------
    # 지역 정보
    # -----------------------------------------------------
    data["지역명"] = data["행정구역"].apply(clean_region_name)
    data["행정구역코드"] = data["행정구역"].apply(
        extract_region_code
    )
    data["행정구역단계"] = data["행정구역코드"].apply(
        determine_region_level
    )

    # 같은 지역명이 존재할 경우 원본 코드까지 표시
    duplicate_mask = data["지역명"].duplicated(keep=False)

    data["표시지역"] = data["지역명"]

    data.loc[duplicate_mask, "표시지역"] = data.loc[
        duplicate_mask,
        "행정구역",
    ]

    # -----------------------------------------------------
    # 연령 열 탐색
    # -----------------------------------------------------
    age_column_pairs = []

    for column in data.columns:
        match = AGE_COLUMN_PATTERN.match(column)

        if match:
            age = int(match.group(1))
            age_column_pairs.append((age, column))

    age_column_pairs.sort(key=lambda item: item[0])

    if not age_column_pairs:
        raise ValueError(
            "2026년 6월 연령별 전체 인구 열을 찾지 못했습니다."
        )

    ages = [item[0] for item in age_column_pairs]
    age_columns = [item[1] for item in age_column_pairs]

    # -----------------------------------------------------
    # 인구 열 숫자 변환
    # -----------------------------------------------------
    total_column = "2026년06월_계_총인구수"
    male_column = "2026년06월_남_총인구수"
    female_column = "2026년06월_여_총인구수"

    required_columns = [
        total_column,
        male_column,
        female_column,
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"필수 열 '{column}'을 찾을 수 없습니다."
            )

    numeric_columns = age_columns + required_columns

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.strip(),
            errors="coerce",
        ).fillna(0)

    data[required_columns] = data[required_columns].astype(
        "int64"
    )

    age_counts = data[age_columns].to_numpy(
        dtype=np.float64
    )

    total_population = data[total_column].to_numpy(
        dtype=np.float64
    )

    # 연령별 인구 비율
    # 총인구가 0인 지역은 0으로 유지
    age_ratios = np.divide(
        age_counts,
        total_population[:, np.newaxis],
        out=np.zeros_like(age_counts),
        where=total_population[:, np.newaxis] > 0,
    )

    return (
        data.reset_index(drop=True),
        ages,
        age_columns,
        age_counts,
        age_ratios,
    )


# =========================================================
# 유사 지역 계산
# =========================================================
@st.cache_data(show_spinner=False)
def find_similar_regions(
    selected_index,
    comparison_scope,
    minimum_population,
    number_of_results,
    data,
    age_ratios,
):
    """
    선택 지역과 전국 지역의 연령별 인구 비율을 비교합니다.

    거리:
    연령별 인구 비율 벡터의 유클리드 거리

    유사도:
    거리의 상대적 크기를 0~100점으로 변환한 표시용 점수

    실제 순위는 거리의 오름차순으로 결정합니다.
    """

    selected_index = int(selected_index)
    selected_vector = age_ratios[selected_index]

    # 각 지역과 선택 지역 사이의 거리
    differences = age_ratios - selected_vector
    distances = np.sqrt(
        np.sum(differences ** 2, axis=1)
    )

    candidates = data[
        [
            "표시지역",
            "지역명",
            "행정구역",
            "행정구역코드",
            "행정구역단계",
            "2026년06월_계_총인구수",
        ]
    ].copy()

    candidates["원본인덱스"] = np.arange(len(data))
    candidates["거리"] = distances

    selected_level = data.loc[
        selected_index,
        "행정구역단계",
    ]

    # 선택 지역 자신 제외
    candidates = candidates[
        candidates["원본인덱스"] != selected_index
    ]

    # 인구가 0인 지역 제외
    candidates = candidates[
        candidates["2026년06월_계_총인구수"] > 0
    ]

    # 최소 인구수 적용
    candidates = candidates[
        candidates["2026년06월_계_총인구수"]
        >= minimum_population
    ]

    # 비교 범위 적용
    if comparison_scope == "선택 지역과 같은 단계만":
        candidates = candidates[
            candidates["행정구역단계"] == selected_level
        ]

    elif comparison_scope == "읍면동만":
        candidates = candidates[
            candidates["행정구역단계"] == "읍면동"
        ]

    elif comparison_scope == "시군구만":
        candidates = candidates[
            candidates["행정구역단계"] == "시군구"
        ]

    elif comparison_scope == "시도만":
        candidates = candidates[
            candidates["행정구역단계"] == "시도"
        ]

    candidates = candidates.sort_values(
        by="거리",
        ascending=True,
    ).head(number_of_results)

    if candidates.empty:
        return candidates

    # 표시용 유사도 점수
    # 거리 0이면 100점이며, 거리가 커질수록 낮아집니다.
    candidates["유사도"] = (
        100 / (1 + candidates["거리"] * 100)
    )

    candidates["순위"] = np.arange(
        1,
        len(candidates) + 1,
    )

    return candidates.reset_index(drop=True)


# =========================================================
# 그래프 생성 함수
# =========================================================
def create_selected_region_chart(
    selected_name,
    ages,
    total_values,
    male_values,
    female_values,
    selected_categories,
    display_mode,
    total_population,
):
    figure = go.Figure()

    series_data = {
        "전체": total_values,
        "남성": male_values,
        "여성": female_values,
    }

    line_settings = {
        "전체": {
            "width": 4,
            "dash": "solid",
        },
        "남성": {
            "width": 2.5,
            "dash": "solid",
        },
        "여성": {
            "width": 2.5,
            "dash": "solid",
        },
    }

    for category in selected_categories:
        values = np.asarray(
            series_data[category],
            dtype=float,
        )

        if display_mode == "인구수":
            graph_values = values
            hover_template = (
                f"<b>{category}</b><br>"
                "연령: %{x}<br>"
                "인구: %{y:,.0f}명"
                "<extra></extra>"
            )

        else:
            if total_population > 0:
                graph_values = (
                    values / total_population * 100
                )
            else:
                graph_values = np.zeros_like(values)

            hover_template = (
                f"<b>{category}</b><br>"
                "연령: %{x}<br>"
                "인구: %{customdata:,.0f}명<br>"
                "전체 인구 대비: %{y:.3f}%"
                "<extra></extra>"
            )

        figure.add_trace(
            go.Scatter(
                x=[
                    format_age_label(age)
                    for age in ages
                ],
                y=graph_values,
                customdata=values,
                mode="lines",
                name=category,
                line=line_settings[category],
                hovertemplate=hover_template,
            )
        )

    y_title = (
        "인구수(명)"
        if display_mode == "인구수"
        else "전체 인구 대비 비율(%)"
    )

    figure.update_layout(
        title={
            "text": f"{selected_name} 연령별 인구 구조",
            "x": 0.5,
            "xanchor": "center",
        },
        xaxis_title="연령",
        yaxis_title=y_title,
        height=610,
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={
            "l": 40,
            "r": 20,
            "t": 100,
            "b": 40,
        },
    )

    figure.update_xaxes(
        tickmode="array",
        tickvals=list(range(0, len(ages), 5)),
        ticktext=[
            format_age_label(ages[index])
            for index in range(0, len(ages), 5)
        ],
        showgrid=True,
        rangeslider={
            "visible": True,
            "thickness": 0.07,
        },
    )

    figure.update_yaxes(
        rangemode="tozero",
        showgrid=True,
    )

    return figure


def create_similarity_line_chart(
    selected_name,
    selected_index,
    similar_regions,
    data,
    ages,
    age_ratios,
):
    """
    선택 지역과 유사 지역 Top 5의 연령별 인구 비율을
    하나의 꺾은선 그래프에 표시합니다.
    """

    figure = go.Figure()

    age_labels = [
        format_age_label(age)
        for age in ages
    ]

    selected_ratio = (
        age_ratios[selected_index] * 100
    )

    # 선택 지역을 가장 굵은 선으로 표시
    figure.add_trace(
        go.Scatter(
            x=age_labels,
            y=selected_ratio,
            mode="lines",
            name=f"선택: {selected_name}",
            line={
                "width": 5,
            },
            hovertemplate=(
                "<b>%{fullData.name}</b><br>"
                "연령: %{x}<br>"
                "인구 비율: %{y:.3f}%"
                "<extra></extra>"
            ),
        )
    )

    for _, region in similar_regions.iterrows():
        region_index = int(region["원본인덱스"])
        similarity = float(region["유사도"])

        figure.add_trace(
            go.Scatter(
                x=age_labels,
                y=age_ratios[region_index] * 100,
                mode="lines",
                name=(
                    f"{int(region['순위'])}위 "
                    f"{region['표시지역']} "
                    f"({similarity:.1f}점)"
                ),
                line={
                    "width": 2,
                },
                opacity=0.78,
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "연령: %{x}<br>"
                    "인구 비율: %{y:.3f}%"
                    "<extra></extra>"
                ),
            )
        )

    figure.update_layout(
        title={
            "text": "선택 지역과 유사 지역의 인구 구조 비교",
            "x": 0.5,
            "xanchor": "center",
        },
        xaxis_title="연령",
        yaxis_title="지역 총인구 대비 연령별 인구 비율(%)",
        height=680,
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={
            "l": 40,
            "r": 20,
            "t": 140,
            "b": 40,
        },
    )

    figure.update_xaxes(
        tickmode="array",
        tickvals=list(range(0, len(ages), 5)),
        ticktext=[
            format_age_label(ages[index])
            for index in range(0, len(ages), 5)
        ],
        showgrid=True,
        rangeslider={
            "visible": True,
            "thickness": 0.07,
        },
    )

    figure.update_yaxes(
        rangemode="tozero",
        showgrid=True,
        tickformat=".2f",
    )

    return figure


def create_similarity_score_chart(similar_regions):
    """
    Top 5 지역의 유사도 점수를 가로 막대그래프로 표시합니다.
    """

    chart_data = similar_regions.sort_values(
        "순위",
        ascending=False,
    )

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            x=chart_data["유사도"],
            y=chart_data["표시지역"],
            orientation="h",
            text=chart_data["유사도"].map(
                lambda value: f"{value:.1f}점"
            ),
            textposition="outside",
            customdata=np.column_stack(
                [
                    chart_data["행정구역단계"],
                    chart_data[
                        "2026년06월_계_총인구수"
                    ],
                ]
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "유사도: %{x:.2f}점<br>"
                "행정구역 단계: %{customdata[0]}<br>"
                "총인구: %{customdata[1]:,.0f}명"
                "<extra></extra>"
            ),
        )
    )

    minimum_score = max(
        0,
        float(chart_data["유사도"].min()) - 5,
    )

    figure.update_layout(
        title={
            "text": "유사 지역 Top 5",
            "x": 0.5,
            "xanchor": "center",
        },
        xaxis_title="유사도 점수",
        yaxis_title="",
        height=430,
        margin={
            "l": 20,
            "r": 90,
            "t": 80,
            "b": 40,
        },
        showlegend=False,
    )

    figure.update_xaxes(
        range=[minimum_score, 101],
        ticksuffix="점",
        showgrid=True,
    )

    return figure


# =========================================================
# 데이터 로딩
# =========================================================
try:
    (
        df,
        ages,
        age_columns,
        age_counts,
        age_ratios,
    ) = load_and_prepare_data()

except Exception as error:
    st.error(
        f"데이터를 불러오지 못했습니다.\n\n{error}"
    )
    st.stop()


# =========================================================
# 제목
# =========================================================
st.title("📊 지역별 인구 구조 분석")

st.write(
    "지역을 선택하면 해당 지역의 연령별 인구 구조와 "
    "전국에서 인구 구조가 가장 비슷한 지역 Top 5를 "
    "확인할 수 있습니다."
)

st.caption(
    f"데이터 기준: {DATA_PERIOD} · "
    f"사용 파일: {CSV_FILENAME}"
)


# =========================================================
# 사이드바
# =========================================================
with st.sidebar:
    st.header("지역 선택")

    region_keyword = st.text_input(
        "지역명 검색",
        placeholder="예: 서울, 수원시, 역삼동",
        help=(
            "시도, 시군구, 읍면동 이름의 일부를 "
            "입력해도 검색할 수 있습니다."
        ),
    )

    level_filter = st.multiselect(
        "선택 목록에 표시할 단계",
        options=[
            "시도",
            "시군구",
            "읍면동",
        ],
        default=[
            "시도",
            "시군구",
            "읍면동",
        ],
    )

    region_candidates = df.copy()

    if level_filter:
        region_candidates = region_candidates[
            region_candidates["행정구역단계"].isin(
                level_filter
            )
        ]
    else:
        region_candidates = region_candidates.iloc[0:0]

    if region_keyword.strip():
        region_candidates = region_candidates[
            region_candidates["표시지역"].str.contains(
                region_keyword.strip(),
                case=False,
                regex=False,
                na=False,
            )
        ]

    region_options = region_candidates[
        "표시지역"
    ].tolist()

    if not region_options:
        st.warning(
            "검색 조건에 맞는 지역이 없습니다."
        )
        st.stop()

    selected_region_name = st.selectbox(
        "지역 선택",
        options=region_options,
        index=0,
        help=(
            "선택창을 연 상태에서 지역명을 입력해 "
            "목록 안에서 다시 검색할 수도 있습니다."
        ),
    )

    selected_index = int(
        df.index[
            df["표시지역"] == selected_region_name
        ][0]
    )

    st.caption(
        f"선택 지역 단계: "
        f"{df.loc[selected_index, '행정구역단계']}"
    )

    st.divider()

    st.header("기본 그래프")

    selected_categories = st.multiselect(
        "표시 항목",
        options=[
            "전체",
            "남성",
            "여성",
        ],
        default=[
            "전체",
            "남성",
            "여성",
        ],
    )

    display_mode = st.radio(
        "세로축 표시 방식",
        options=[
            "인구수",
            "전체 인구 대비 비율",
        ],
    )

    st.divider()

    st.header("유사 지역 설정")

    comparison_scope = st.selectbox(
        "비교할 행정구역 범위",
        options=[
            "전국 모든 단계",
            "선택 지역과 같은 단계만",
            "읍면동만",
            "시군구만",
            "시도만",
        ],
        index=0,
        help=(
            "전국 모든 단계를 선택하면 시도, 시군구, "
            "읍면동을 모두 비교합니다."
        ),
    )

    minimum_population = st.number_input(
        "비교 지역 최소 총인구",
        min_value=0,
        max_value=1_000_000,
        value=100,
        step=100,
        help=(
            "인구가 매우 적은 지역은 몇 명의 차이만으로도 "
            "비율이 크게 달라질 수 있습니다. "
            "읍면동 비교에는 100명 이상을 권장합니다."
        ),
    )

    st.caption(
        f"전체 데이터 지역 수: {len(df):,}개"
    )


# =========================================================
# 선택 지역 데이터 준비
# =========================================================
selected_row = df.loc[selected_index]

total_population = int(
    selected_row["2026년06월_계_총인구수"]
)
male_population = int(
    selected_row["2026년06월_남_총인구수"]
)
female_population = int(
    selected_row["2026년06월_여_총인구수"]
)

total_age_values = selected_row[
    age_columns
].to_numpy(dtype=float)

male_age_columns = [
    column.replace("_계_", "_남_")
    for column in age_columns
]

female_age_columns = [
    column.replace("_계_", "_여_")
    for column in age_columns
]

male_age_values = selected_row[
    male_age_columns
].to_numpy(dtype=float)

female_age_values = selected_row[
    female_age_columns
].to_numpy(dtype=float)


# =========================================================
# 지역 기본 정보
# =========================================================
st.subheader(selected_region_name)

metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(
    4
)

with metric_col1:
    st.metric(
        "총인구",
        f"{total_population:,}명",
    )

with metric_col2:
    male_ratio = (
        male_population / total_population * 100
        if total_population > 0
        else 0
    )

    st.metric(
        "남성",
        f"{male_population:,}명",
        f"전체의 {male_ratio:.1f}%",
        delta_color="off",
    )

with metric_col3:
    female_ratio = (
        female_population / total_population * 100
        if total_population > 0
        else 0
    )

    st.metric(
        "여성",
        f"{female_population:,}명",
        f"전체의 {female_ratio:.1f}%",
        delta_color="off",
    )

with metric_col4:
    st.metric(
        "행정구역 단계",
        selected_row["행정구역단계"],
    )


# =========================================================
# 선택 지역 연령별 그래프
# =========================================================
st.subheader("선택 지역의 연령별 인구 구조")

if not selected_categories:
    st.info(
        "사이드바에서 표시 항목을 한 개 이상 선택하세요."
    )

else:
    selected_chart = create_selected_region_chart(
        selected_name=selected_region_name,
        ages=ages,
        total_values=total_age_values,
        male_values=male_age_values,
        female_values=female_age_values,
        selected_categories=selected_categories,
        display_mode=display_mode,
        total_population=total_population,
    )

    st.plotly_chart(
        selected_chart,
        use_container_width=True,
        config={
            "displaylogo": False,
            "responsive": True,
            "scrollZoom": True,
            "modeBarButtonsToRemove": [
                "lasso2d",
                "select2d",
            ],
        },
    )


# =========================================================
# 유사 지역 Top 5 계산
# =========================================================
st.divider()
st.header("🔎 전국 유사 인구 구조 Top 5")

st.write(
    "각 지역의 총인구 규모를 직접 비교하지 않고, "
    "0세부터 100세 이상까지 각 연령이 지역 전체 인구에서 "
    "차지하는 비율을 비교합니다."
)

with st.spinner(
    "전국 행정구역과 인구 구조를 비교하는 중입니다."
):
    similar_regions = find_similar_regions(
        selected_index=selected_index,
        comparison_scope=comparison_scope,
        minimum_population=int(minimum_population),
        number_of_results=5,
        data=df,
        age_ratios=age_ratios,
    )


if similar_regions.empty:
    st.warning(
        "현재 조건을 만족하는 비교 지역이 없습니다. "
        "최소 총인구를 낮추거나 비교 범위를 변경하세요."
    )

else:
    comparison_count = len(
        df[
            df["2026년06월_계_총인구수"]
            >= minimum_population
        ]
    ) - 1

    st.caption(
        f"비교 범위: {comparison_scope} · "
        f"최소 총인구: {minimum_population:,}명"
    )

    # -----------------------------------------------------
    # 1위 지역 주요 정보
    # -----------------------------------------------------
    best_match = similar_regions.iloc[0]

    best_col1, best_col2, best_col3, best_col4 = st.columns(
        4
    )

    with best_col1:
        st.metric(
            "가장 비슷한 지역",
            best_match["표시지역"],
        )

    with best_col2:
        st.metric(
            "유사도",
            f"{best_match['유사도']:.1f}점",
        )

    with best_col3:
        st.metric(
            "해당 지역 총인구",
            (
                f"{int(best_match['2026년06월_계_총인구수']):,}명"
            ),
        )

    with best_col4:
        st.metric(
            "행정구역 단계",
            best_match["행정구역단계"],
        )

    # -----------------------------------------------------
    # 유사도 막대그래프
    # -----------------------------------------------------
    score_chart = create_similarity_score_chart(
        similar_regions
    )

    st.plotly_chart(
        score_chart,
        use_container_width=True,
        config={
            "displaylogo": False,
            "responsive": True,
        },
    )

    # -----------------------------------------------------
    # 인구 구조 비교 꺾은선 그래프
    # -----------------------------------------------------
    similarity_line_chart = create_similarity_line_chart(
        selected_name=selected_region_name,
        selected_index=selected_index,
        similar_regions=similar_regions,
        data=df,
        ages=ages,
        age_ratios=age_ratios,
    )

    st.plotly_chart(
        similarity_line_chart,
        use_container_width=True,
        config={
            "displaylogo": False,
            "responsive": True,
            "scrollZoom": True,
            "modeBarButtonsToRemove": [
                "lasso2d",
                "select2d",
            ],
        },
    )

    st.caption(
        "선택 지역은 굵은 선으로 표시됩니다. "
        "선들이 가까울수록 연령별 인구 구성 비율이 비슷합니다."
    )

    # -----------------------------------------------------
    # Top 5 상세 표
    # -----------------------------------------------------
    st.subheader("유사 지역 상세 순위")

    display_table = similar_regions[
        [
            "순위",
            "표시지역",
            "행정구역단계",
            "2026년06월_계_총인구수",
            "유사도",
            "거리",
        ]
    ].copy()

    display_table = display_table.rename(
        columns={
            "표시지역": "지역",
            "행정구역단계": "단계",
            "2026년06월_계_총인구수": "총인구",
            "거리": "구조 차이",
        }
    )

    st.dataframe(
        display_table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "순위": st.column_config.NumberColumn(
                "순위",
                format="%d위",
                width="small",
            ),
            "지역": st.column_config.TextColumn(
                "지역",
                width="large",
            ),
            "단계": st.column_config.TextColumn(
                "단계",
                width="small",
            ),
            "총인구": st.column_config.NumberColumn(
                "총인구",
                format="%d명",
            ),
            "유사도": st.column_config.ProgressColumn(
                "유사도",
                min_value=0,
                max_value=100,
                format="%.1f점",
            ),
            "구조 차이": st.column_config.NumberColumn(
                "구조 차이",
                format="%.6f",
                help=(
                    "연령별 인구 비율 벡터 간의 거리입니다. "
                    "작을수록 더 비슷합니다."
                ),
            ),
        },
    )

    # -----------------------------------------------------
    # Top 5 다운로드
    # -----------------------------------------------------
    download_table = display_table.copy()

    download_data = download_table.to_csv(
        index=False,
        encoding="utf-8-sig",
    ).encode("utf-8-sig")

    safe_region_name = re.sub(
        r'[\\/:*?"<>|]',
        "_",
        selected_region_name,
    )

    st.download_button(
        label="유사 지역 Top 5 CSV 다운로드",
        data=download_data,
        file_name=(
            f"{safe_region_name}_"
            "전국_유사인구구조_Top5.csv"
        ),
        mime="text/csv",
    )


# =========================================================
# 선택 지역 연령 구간 요약
# =========================================================
st.divider()
st.subheader("선택 지역 연령 구간별 요약")


def sum_age_range(
    age_values,
    minimum_age,
    maximum_age=None,
):
    age_array = np.asarray(ages)
    value_array = np.asarray(age_values)

    if maximum_age is None:
        condition = age_array >= minimum_age
    else:
        condition = (
            (age_array >= minimum_age)
            & (age_array <= maximum_age)
        )

    return int(value_array[condition].sum())


age_0_14 = sum_age_range(
    total_age_values,
    0,
    14,
)

age_15_64 = sum_age_range(
    total_age_values,
    15,
    64,
)

age_65_plus = sum_age_range(
    total_age_values,
    65,
)

age_80_plus = sum_age_range(
    total_age_values,
    80,
)


def ratio_of_total(value):
    if total_population <= 0:
        return 0

    return value / total_population * 100


summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(
    4
)

with summary_col1:
    st.metric(
        "유소년 인구",
        f"{age_0_14:,}명",
        f"전체의 {ratio_of_total(age_0_14):.1f}%",
        delta_color="off",
        help="0세부터 14세까지입니다.",
    )

with summary_col2:
    st.metric(
        "생산연령 인구",
        f"{age_15_64:,}명",
        f"전체의 {ratio_of_total(age_15_64):.1f}%",
        delta_color="off",
        help="15세부터 64세까지입니다.",
    )

with summary_col3:
    st.metric(
        "65세 이상",
        f"{age_65_plus:,}명",
        f"전체의 {ratio_of_total(age_65_plus):.1f}%",
        delta_color="off",
    )

with summary_col4:
    st.metric(
        "80세 이상",
        f"{age_80_plus:,}명",
        f"전체의 {ratio_of_total(age_80_plus):.1f}%",
        delta_color="off",
    )


# =========================================================
# 상세 데이터
# =========================================================
with st.expander("선택 지역의 연령별 상세 데이터"):
    detail_data = pd.DataFrame(
        {
            "연령": [
                format_age_label(age)
                for age in ages
            ],
            "전체": total_age_values.astype(int),
            "남성": male_age_values.astype(int),
            "여성": female_age_values.astype(int),
        }
    )

    detail_data["전체 인구 대비 비율(%)"] = np.divide(
        detail_data["전체"],
        total_population,
        out=np.zeros(
            len(detail_data),
            dtype=float,
        ),
        where=total_population > 0,
    ) * 100

    st.dataframe(
        detail_data,
        use_container_width=True,
        hide_index=True,
        column_config={
            "연령": st.column_config.TextColumn(
                "연령",
                width="small",
            ),
            "전체": st.column_config.NumberColumn(
                "전체",
                format="%d명",
            ),
            "남성": st.column_config.NumberColumn(
                "남성",
                format="%d명",
            ),
            "여성": st.column_config.NumberColumn(
                "여성",
                format="%d명",
            ),
            "전체 인구 대비 비율(%)":
                st.column_config.NumberColumn(
                    "인구 비율",
                    format="%.3f%%",
                ),
        },
    )


# =========================================================
# 분석 방법 설명
# =========================================================
with st.expander("유사 지역은 어떻게 계산하나요?"):
    st.markdown(
        """
        1. 각 지역의 0세부터 100세 이상까지 인구를 가져옵니다.
        2. 각 연령의 인구를 해당 지역의 총인구로 나눕니다.
        3. 지역마다 101개의 연령별 인구 비율을 만듭니다.
        4. 선택 지역과 다른 지역의 연령별 비율 차이를 계산합니다.
        5. 전체 연령에서 차이가 가장 작은 지역을 유사 지역으로 선정합니다.

        따라서 총인구가 크게 다른 지역도 연령별 구성 비율이 비슷하면
        높은 순위에 나타날 수 있습니다.

        `구조 차이`는 유클리드 거리이며, 값이 작을수록 비슷합니다.
        화면의 `유사도 점수`는 이 거리를 보기 쉬운 0~100점 형태로
        변환한 표시용 점수입니다.
        """
    )


# =========================================================
# 원본 정보
# =========================================================
with st.expander("원본 데이터 정보"):
    st.write(f"원본 파일명: `{CSV_FILENAME}`")
    st.write(f"전체 행 개수: `{len(df):,}`개")
    st.write(f"전체 열 개수: `{len(df.columns):,}`개")
    st.write(
        f"선택한 원본 행정구역: "
        f"`{selected_row['행정구역']}`"
    )


st.divider()

st.caption(
    "유소년 인구는 0~14세, 생산연령 인구는 15~64세, "
    "고령 인구는 65세 이상으로 계산했습니다."
)
