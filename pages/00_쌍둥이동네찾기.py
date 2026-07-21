import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# =========================================================
# 기본 설정
# =========================================================
st.set_page_config(
    page_title="지역별 연령 인구 구조",
    page_icon="📊",
    layout="wide",
)

CSV_FILENAME = "202606_202606_연령별인구현황_월간.csv"
DATA_PREFIX = "2026년06월"
DATA_PERIOD = "2026년 6월"


# =========================================================
# 화면 스타일
# =========================================================
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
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
        font-size: 1.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 데이터 불러오기
# =========================================================
@st.cache_data
def load_data():
    """
    main.py와 같은 폴더에 있는 CSV 파일을 불러옵니다.
    """

    base_dir = Path(__file__).resolve().parent.parent
    csv_path = base_dir / CSV_FILENAME

    if not csv_path.is_file():
        available_files = sorted(
            path.name
            for path in base_dir.iterdir()
            if path.is_file()
        )

        file_list = "\n".join(
            f"- {filename}" for filename in available_files
        )

        if not file_list:
            file_list = "- 확인된 파일 없음"

        raise FileNotFoundError(
            f"'{CSV_FILENAME}' 파일을 찾을 수 없습니다.\n\n"
            f"main.py가 실행되는 폴더:\n{base_dir}\n\n"
            f"현재 폴더에서 확인된 파일:\n{file_list}\n\n"
            "CSV 파일을 main.py와 같은 폴더에 넣어주세요."
        )

    # 주민등록 인구 CSV는 보통 CP949 인코딩입니다.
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

    # 열 이름 앞뒤 공백 제거
    data.columns = data.columns.str.strip()

    if "행정구역" not in data.columns:
        raise ValueError(
            "CSV 파일에서 '행정구역' 열을 찾을 수 없습니다."
        )

    data = data.dropna(subset=["행정구역"]).copy()
    data["행정구역"] = (
        data["행정구역"]
        .astype(str)
        .str.strip()
    )

    return data


# =========================================================
# 숫자 변환
# =========================================================
def to_number(value):
    """
    쉼표가 포함된 문자열을 정수로 변환합니다.

    예:
    '9,289,813' -> 9289813
    """

    if pd.isna(value):
        return 0

    cleaned = str(value).replace(",", "").strip()

    if cleaned in {"", "-", "nan", "None"}:
        return 0

    number = pd.to_numeric(
        cleaned,
        errors="coerce",
    )

    if pd.isna(number):
        return 0

    return int(number)


# =========================================================
# 지역명 정리
# =========================================================
def clean_region_name(region_name):
    """
    행정구역 코드 부분을 제거합니다.

    예:
    서울특별시 종로구 (1111000000)
    -> 서울특별시 종로구
    """

    return re.sub(
        r"\s*\(\d+\)\s*$",
        "",
        str(region_name),
    ).strip()


@st.cache_data
def prepare_region_data(data):
    region_data = data[["행정구역"]].copy()

    region_data["표시지역"] = (
        region_data["행정구역"]
        .apply(clean_region_name)
    )

    # 같은 표시 이름이 여러 개라면 행정구역 코드가 포함된
    # 원본 이름을 사용해 구분합니다.
    duplicate_mask = region_data["표시지역"].duplicated(
        keep=False
    )

    region_data.loc[
        duplicate_mask,
        "표시지역",
    ] = region_data.loc[
        duplicate_mask,
        "행정구역",
    ]

    return region_data


# =========================================================
# 연령별 데이터 추출
# =========================================================
def extract_age_population(row, columns, category):
    """
    category:
    계 = 전체
    남 = 남성
    여 = 여성
    """

    pattern = re.compile(
        rf"^{DATA_PREFIX}_{category}_(\d+)세(?:\s*이상)?$"
    )

    records = []

    for column in columns:
        match = pattern.match(column)

        if match is None:
            continue

        age = int(match.group(1))
        population = to_number(row[column])

        records.append(
            {
                "연령": age,
                "인구수": population,
            }
        )

    result = pd.DataFrame(records)

    if result.empty:
        return result

    return (
        result
        .sort_values("연령")
        .reset_index(drop=True)
    )


def get_total_population(row, category):
    column_name = (
        f"{DATA_PREFIX}_{category}_총인구수"
    )

    if column_name not in row.index:
        return 0

    return to_number(row[column_name])


def calculate_age_group(
    age_data,
    minimum_age,
    maximum_age=None,
):
    if age_data.empty:
        return 0

    if maximum_age is None:
        condition = (
            age_data["연령"] >= minimum_age
        )
    else:
        condition = age_data["연령"].between(
            minimum_age,
            maximum_age,
            inclusive="both",
        )

    return int(
        age_data.loc[
            condition,
            "인구수",
        ].sum()
    )


# =========================================================
# Plotly 선 그래프 추가
# =========================================================
def add_population_line(
    figure,
    age_data,
    line_name,
    display_mode,
    total_population,
    show_markers,
):
    if age_data.empty:
        return

    graph_data = age_data.copy()

    if display_mode == "인구수":
        graph_data["그래프값"] = (
            graph_data["인구수"]
        )

        hover_template = (
            "<b>%{fullData.name}</b><br>"
            "연령: %{x}세<br>"
            "인구: %{y:,.0f}명"
            "<extra></extra>"
        )

    else:
        if total_population > 0:
            graph_data["그래프값"] = (
                graph_data["인구수"]
                / total_population
                * 100
            )
        else:
            graph_data["그래프값"] = 0

        hover_template = (
            "<b>%{fullData.name}</b><br>"
            "연령: %{x}세<br>"
            "인구: %{customdata:,.0f}명<br>"
            "지역 총인구 대비: %{y:.3f}%"
            "<extra></extra>"
        )

    graph_mode = (
        "lines+markers"
        if show_markers
        else "lines"
    )

    figure.add_trace(
        go.Scatter(
            x=graph_data["연령"],
            y=graph_data["그래프값"],
            customdata=graph_data["인구수"],
            mode=graph_mode,
            name=line_name,
            line={
                "width": 3
                if line_name == "전체"
                else 2
            },
            marker={
                "size": 5,
            },
            hovertemplate=hover_template,
        )
    )


# =========================================================
# 데이터 로딩
# =========================================================
try:
    df = load_data()
    region_df = prepare_region_data(df)

except Exception as error:
    st.error("데이터를 불러오지 못했습니다.")
    st.code(str(error))
    st.stop()


# =========================================================
# 제목
# =========================================================
st.title("📊 지역별 연령 인구 구조")

st.write(
    "지역을 검색하고 선택하면 "
    "0세부터 100세 이상까지의 인구 구조를 "
    "꺾은선 그래프로 확인할 수 있습니다."
)

st.caption(
    f"데이터 기준: {DATA_PERIOD} · "
    f"파일명: {CSV_FILENAME}"
)


# =========================================================
# 사이드바
# =========================================================
with st.sidebar:
    st.header("조회 조건")

    region_keyword = st.text_input(
        "지역명 검색",
        placeholder="예: 서울, 종로구, 수원시",
        help=(
            "지역명의 일부만 입력해도 "
            "검색할 수 있습니다."
        ),
    )

    if region_keyword.strip():
        matched_regions = region_df[
            region_df["표시지역"].str.contains(
                region_keyword.strip(),
                case=False,
                na=False,
                regex=False,
            )
        ]
    else:
        matched_regions = region_df

    region_options = (
        matched_regions["표시지역"]
        .tolist()
    )

    if not region_options:
        st.warning(
            "입력한 검색어와 일치하는 "
            "지역이 없습니다."
        )
        st.stop()

    selected_region_name = st.selectbox(
        "지역 선택",
        options=region_options,
        index=0,
        help=(
            "검색 결과에서 원하는 지역을 "
            "선택하세요."
        ),
    )

    st.divider()

    selected_categories = st.multiselect(
        "그래프 표시 항목",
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
            "지역 총인구 대비 비율",
        ],
    )

    show_markers = st.checkbox(
        "연령별 점 표시",
        value=False,
    )

    st.divider()

    st.caption(
        f"검색 결과: {len(region_options):,}개"
    )

    st.caption(
        f"전체 지역: {len(region_df):,}개"
    )


# =========================================================
# 선택 지역 데이터
# =========================================================
selected_region_index = region_df.index[
    region_df["표시지역"]
    == selected_region_name
][0]

selected_row = df.loc[selected_region_index]

total_age_data = extract_age_population(
    selected_row,
    df.columns,
    "계",
)

male_age_data = extract_age_population(
    selected_row,
    df.columns,
    "남",
)

female_age_data = extract_age_population(
    selected_row,
    df.columns,
    "여",
)

total_population = get_total_population(
    selected_row,
    "계",
)

male_population = get_total_population(
    selected_row,
    "남",
)

female_population = get_total_population(
    selected_row,
    "여",
)


# =========================================================
# 기본 인구 정보
# =========================================================
st.subheader(selected_region_name)

metric_col1, metric_col2, metric_col3, metric_col4 = (
    st.columns(4)
)

with metric_col1:
    st.metric(
        label="총인구",
        value=f"{total_population:,}명",
    )

with metric_col2:
    male_ratio = (
        male_population
        / total_population
        * 100
        if total_population > 0
        else 0
    )

    st.metric(
        label="남성",
        value=f"{male_population:,}명",
        delta=f"전체의 {male_ratio:.1f}%",
        delta_color="off",
    )

with metric_col3:
    female_ratio = (
        female_population
        / total_population
        * 100
        if total_population > 0
        else 0
    )

    st.metric(
        label="여성",
        value=f"{female_population:,}명",
        delta=f"전체의 {female_ratio:.1f}%",
        delta_color="off",
    )

with metric_col4:
    # 여성 100명당 남성 수
    gender_ratio = (
        male_population
        / female_population
        * 100
        if female_population > 0
        else 0
    )

    st.metric(
        label="여성 100명당 남성",
        value=f"{gender_ratio:.1f}명",
    )


# =========================================================
# Plotly 그래프
# =========================================================
st.subheader("연령별 인구 구조")

if not selected_categories:
    st.info(
        "사이드바에서 그래프 표시 항목을 "
        "한 개 이상 선택하세요."
    )

else:
    figure = go.Figure()

    if "전체" in selected_categories:
        add_population_line(
            figure=figure,
            age_data=total_age_data,
            line_name="전체",
            display_mode=display_mode,
            total_population=total_population,
            show_markers=show_markers,
        )

    if "남성" in selected_categories:
        add_population_line(
            figure=figure,
            age_data=male_age_data,
            line_name="남성",
            display_mode=display_mode,
            total_population=total_population,
            show_markers=show_markers,
        )

    if "여성" in selected_categories:
        add_population_line(
            figure=figure,
            age_data=female_age_data,
            line_name="여성",
            display_mode=display_mode,
            total_population=total_population,
            show_markers=show_markers,
        )

    if display_mode == "인구수":
        y_axis_title = "인구수(명)"
        y_axis_tick_format = ","
    else:
        y_axis_title = (
            "지역 총인구 대비 비율(%)"
        )
        y_axis_tick_format = ".2f"

    figure.update_layout(
        title={
            "text": (
                f"{selected_region_name} "
                "연령별 인구"
            ),
            "x": 0.5,
            "xanchor": "center",
        },
        height=620,
        xaxis_title="연령",
        yaxis_title=y_axis_title,
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={
            "l": 30,
            "r": 20,
            "t": 100,
            "b": 30,
        },
    )

    figure.update_xaxes(
        tickmode="linear",
        tick0=0,
        dtick=5,
        range=[0, 100],
        showgrid=True,
        rangeslider={
            "visible": True,
            "thickness": 0.08,
        },
    )

    figure.update_yaxes(
        rangemode="tozero",
        tickformat=y_axis_tick_format,
        showgrid=True,
    )

    st.plotly_chart(
        figure,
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
        "그래프에 마우스를 올리면 "
        "각 연령의 인구를 확인할 수 있습니다."
    )


# =========================================================
# 연령 구간별 요약
# =========================================================
st.subheader("연령 구간별 요약")

age_0_14 = calculate_age_group(
    total_age_data,
    0,
    14,
)

age_15_64 = calculate_age_group(
    total_age_data,
    15,
    64,
)

age_65_plus = calculate_age_group(
    total_age_data,
    65,
)

age_80_plus = calculate_age_group(
    total_age_data,
    80,
)


def population_ratio(population):
    if total_population <= 0:
        return 0

    return (
        population
        / total_population
        * 100
    )


summary_col1, summary_col2, summary_col3, summary_col4 = (
    st.columns(4)
)

with summary_col1:
    st.metric(
        label="유소년 인구",
        value=f"{age_0_14:,}명",
        delta=(
            f"전체의 "
            f"{population_ratio(age_0_14):.1f}%"
        ),
        delta_color="off",
        help="0세부터 14세까지입니다.",
    )

with summary_col2:
    st.metric(
        label="생산연령 인구",
        value=f"{age_15_64:,}명",
        delta=(
            f"전체의 "
            f"{population_ratio(age_15_64):.1f}%"
        ),
        delta_color="off",
        help="15세부터 64세까지입니다.",
    )

with summary_col3:
    st.metric(
        label="65세 이상",
        value=f"{age_65_plus:,}명",
        delta=(
            f"전체의 "
            f"{population_ratio(age_65_plus):.1f}%"
        ),
        delta_color="off",
    )

with summary_col4:
    st.metric(
        label="80세 이상",
        value=f"{age_80_plus:,}명",
        delta=(
            f"전체의 "
            f"{population_ratio(age_80_plus):.1f}%"
        ),
        delta_color="off",
    )


# =========================================================
# 가장 인구가 많은 연령
# =========================================================
if not total_age_data.empty:
    peak_row = total_age_data.loc[
        total_age_data["인구수"].idxmax()
    ]

    peak_age = int(peak_row["연령"])
    peak_population = int(
        peak_row["인구수"]
    )

    peak_age_text = (
        "100세 이상"
        if peak_age == 100
        else f"{peak_age}세"
    )

    st.info(
        f"이 지역에서 인구가 가장 많은 연령은 "
        f"**{peak_age_text}**이며, "
        f"인구는 **{peak_population:,}명**입니다."
    )


# =========================================================
# 상세 데이터 표
# =========================================================
with st.expander("연령별 상세 데이터 보기"):
    if (
        total_age_data.empty
        or male_age_data.empty
        or female_age_data.empty
    ):
        st.warning(
            "연령별 상세 데이터를 "
            "구성할 수 없습니다."
        )

    else:
        detail_data = pd.DataFrame(
            {
                "연령": total_age_data["연령"],
                "전체": total_age_data["인구수"],
                "남성": male_age_data["인구수"],
                "여성": female_age_data["인구수"],
            }
        )

        detail_data["남성 비율(%)"] = (
            detail_data["남성"]
            .div(
                detail_data["전체"].replace(
                    0,
                    pd.NA,
                )
            )
            .mul(100)
            .fillna(0)
        )

        detail_data["여성 비율(%)"] = (
            detail_data["여성"]
            .div(
                detail_data["전체"].replace(
                    0,
                    pd.NA,
                )
            )
            .mul(100)
            .fillna(0)
        )

        detail_data["연령"] = (
            detail_data["연령"]
            .apply(
                lambda age: (
                    "100세 이상"
                    if age == 100
                    else f"{age}세"
                )
            )
        )

        st.dataframe(
            detail_data,
            use_container_width=True,
            hide_index=True,
            column_config={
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
                "남성 비율(%)": (
                    st.column_config.NumberColumn(
                        "남성 비율",
                        format="%.1f%%",
                    )
                ),
                "여성 비율(%)": (
                    st.column_config.NumberColumn(
                        "여성 비율",
                        format="%.1f%%",
                    )
                ),
            },
        )

        download_data = detail_data.to_csv(
            index=False,
            encoding="utf-8-sig",
        ).encode("utf-8-sig")

        safe_region_name = re.sub(
            r'[\\/:*?"<>|]',
            "_",
            selected_region_name,
        )

        st.download_button(
            label="선택 지역 데이터 CSV 다운로드",
            data=download_data,
            file_name=(
                f"{safe_region_name}_"
                f"{DATA_PREFIX}_연령별인구.csv"
            ),
            mime="text/csv",
        )


# =========================================================
# 원본 파일 정보
# =========================================================
with st.expander("원본 데이터 정보"):
    st.write(
        f"실행 파일: `main.py`"
    )

    st.write(
        f"원본 파일명: `{CSV_FILENAME}`"
    )

    st.write(
        f"전체 행 개수: `{len(df):,}`개"
    )

    st.write(
        f"전체 열 개수: `{len(df.columns):,}`개"
    )

    st.write(
        "선택한 원본 행정구역: "
        f"`{selected_row['행정구역']}`"
    )


st.divider()

st.caption(
    "유소년 인구는 0~14세, "
    "생산연령 인구는 15~64세, "
    "고령 인구는 65세 이상으로 계산했습니다."
)
