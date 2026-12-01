import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedGroupKFold
import numpy as np
import plotly.graph_objects as go

from train_model import (
    BASE, CLUB, DATA_FILE, FEATURES, GENDER_COLUMNS, GENDERS, GROUPS,
    LEVELS, MODEL_FILE, TARGET, read_data,
)

LEVEL_COLORS = {"Thấp": "#EF4444", "Trung bình": "#F59E0B", "Cao": "#22C55E"}


def chart_group_shares(frame, column, order):
    counts = pd.crosstab(frame[column], frame["Mức độ tham gia"])
    shares = counts.div(counts.sum(axis=1), axis=0).mul(100)
    chart_data = shares.reset_index().melt(
        id_vars=column, var_name="Mức độ", value_name="Tỷ lệ (%)"
    )
    return px.bar(
        chart_data, x=column, y="Tỷ lệ (%)", color="Mức độ", barmode="stack",
        color_discrete_map=LEVEL_COLORS,
        category_orders={column: order, "Mức độ": list(LEVELS.values())},
        range_y=[0, 100],
    )

st.set_page_config(page_title='Dự đoán hoạt động xã hội',page_icon='🎓',layout='wide')

# Đọc CSS từ thư mục assets
css_file = BASE / "assets" / "style.css"

if css_file.exists():
    css_content = css_file.read_text(
        encoding="utf-8"
    )

    st.markdown(
        f"<style>{css_content}</style>",
        unsafe_allow_html=True
    )


st.title("🎓 STUDENT ACTIVITY ANALYTICS")

st.markdown(
    "**Hệ thống phân tích và dự đoán mức độ "
    "tham gia hoạt động xã hội của sinh viên**"
)

st.caption(
    "Dashboard tương tác | Machine Learning | "
    "So sánh nhiều thuật toán phân loại"
)

st.caption(
    "Nguồn dữ liệu: Bộ dữ liệu theo bảng hỏi, đã làm sạch và mã hóa. Nguồn gốc cần được xác nhận trong báo cáo."
)

st.divider()


with st.sidebar:

    st.markdown("## 🎓 STUDENT ANALYTICS")

    st.caption(
        "Hệ thống phân tích và dự đoán "
        "hoạt động xã hội sinh viên"
    )

    st.divider()

    page = st.radio(
        "DANH MỤC CHỨC NĂNG",
        [
            "🏠 Tổng quan",
            "📊 Phân tích dữ liệu",
            "🔮 Dự đoán",
            "🌳 Đánh giá mô hình",
            "📈 So sánh mô hình",
            "ℹ️ Giới thiệu"
        ]
    )

    st.divider()

    st.markdown("**Thông tin hệ thống**")
    st.caption("Mặc định: mô hình tốt nhất theo CV")
    st.caption("Đầu vào: 9 câu hỏi, mã hóa thành 11 cột")
    st.caption("Nhãn dự đoán: 3")

    st.divider()

    st.caption(
        "Đề tài môn Khoa học dữ liệu và ứng dụng"
    )

try:
    numeric_df, data_hash = read_data()
except (OSError, ValueError) as error:
    st.error(f"Không thể đọc `{DATA_FILE.name}`. {error}")
    st.stop()

# Giải mã để hiển thị bảng, bộ lọc và biểu đồ bằng tiếng Việt.
df = pd.DataFrame({
    "Tuổi": numeric_df["tuoi"],
    "Giới tính": numeric_df[GENDER_COLUMNS].idxmax(axis=1).str.removeprefix("gioi_tinh_"),
    "Năm học hiện tại": numeric_df["nam_hoc"].map(dict(enumerate(GROUPS["nam_hoc"], 1))),
    "Thời gian học trung bình mỗi ngày": numeric_df["gio_hoc_ngay"].map(
        dict(enumerate(GROUPS["gio_hoc_ngay"], 1))
    ),
    "Thời gian rảnh trung bình mỗi tuần": numeric_df["gio_ranh_tuan"].map(
        dict(enumerate(GROUPS["gio_ranh_tuan"], 1))
    ),
    "Tham gia CLB": numeric_df["tham_gia_clb"].map(CLUB),
    "Khuyến khích bạn bè": numeric_df["anh_huong_ban_be"],
    "Hỗ trợ nhà trường": numeric_df["ho_tro_nha_truong"],
    "Mức độ quan tâm": numeric_df["muc_quan_tam"].map(
        dict(enumerate(GROUPS["muc_quan_tam"], 1))
    ),
    "Mức độ tham gia": numeric_df[TARGET].map(LEVELS),
})

model = metrics = None
if page in ("🔮 Dự đoán", "🌳 Đánh giá mô hình", "📈 So sánh mô hình"):
    choice = st.sidebar.selectbox("Mô hình sử dụng", ["Tốt nhất theo CV", "Decision Tree"], accept_new_options=False, filter_mode=None)
    path = BASE / "best_model.joblib" if choice == "Tốt nhất theo CV" else MODEL_FILE
    try:
        bundle = joblib.load(path)
        if bundle["data_hash"] == data_hash:
            model, metrics = bundle["model"], bundle["metrics"]
            st.sidebar.caption(metrics["best_model"])
        else:
            st.warning("CSV đã thay đổi. Hãy chạy lại python train_model.py.")
    except Exception as error:
        st.warning(f"Không thể mở mô hình. Hãy huấn luyện lại trong cùng môi trường Python. {error}")

if page == '🏠 Tổng quan':

    st.header("📊 DASHBOARD TỔNG QUAN")
    st.write(
        "Phân tích và thống kê mức độ tham gia "
        "hoạt động xã hội của sinh viên."
    )

    if df is None or df.empty:
        st.warning("Chưa có dữ liệu để hiển thị Dashboard.")

    else:
        # 1. Thống kê số lượng sinh viên
        total = len(df)

        counts = df["Mức độ tham gia"].value_counts()

        low = counts.get("Thấp", 0)
        medium = counts.get("Trung bình", 0)
        high = counts.get("Cao", 0)

        # 2. Hiển thị các thẻ thống kê
        c1, c2, c3, c4 = st.columns(4)

        c1.metric("👥 Tổng mẫu", total)

        c2.metric(
            "🔴 Mức thấp",
            f"{low / total * 100:.1f}%"
        )

        c3.metric(
            "🟡 Trung bình",
            f"{medium / total * 100:.1f}%"
        )

        c4.metric(
            "🟢 Mức cao",
            f"{high / total * 100:.1f}%"
        )

        st.divider()

        # 3. Tạo hai cột biểu đồ
        left, right = st.columns(2)

        with left:
            st.subheader("Phân bố mức độ tham gia")

            chart_data = (
                df["Mức độ tham gia"]
                .value_counts()
                .reset_index()
            )

            chart_data.columns = [
                "Mức độ",
                "Số lượng"
            ]

            fig = px.pie(
                chart_data,
                names="Mức độ",
                values="Số lượng",
                hole=0.45,
                color="Mức độ",
                color_discrete_map={
                    "Thấp": "#EF4444",
                    "Trung bình": "#F59E0B",
                    "Cao": "#22C55E"
                }
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        with right:
            st.subheader("Sinh viên theo năm học")

            year_data = (
                df["Năm học hiện tại"]
                .value_counts()
                .reset_index()
            )

            year_data.columns = [
                "Năm học",
                "Số lượng"
            ]

            fig2 = px.bar(
                year_data,
                x="Năm học",
                y="Số lượng",
                color="Năm học",
                text="Số lượng"
            )

            fig2.update_layout(
                showlegend=False
            )

            st.plotly_chart(
                fig2,
                width="stretch"
            )

        st.divider()

        # 4. Hiển thị dữ liệu
        st.subheader("📋 Dữ liệu khảo sát")

        st.dataframe(
            df,
            width="stretch",
            hide_index=True
        )

elif page == '📊 Phân tích dữ liệu':

    st.header("📊 PHÂN TÍCH DỮ LIỆU SINH VIÊN")
    st.write(
        "Phân tích mối liên hệ giữa thói quen sinh hoạt "
        "và mức độ tham gia hoạt động xã hội."
    )

    if df is None or df.empty:
        st.warning("Chưa có dữ liệu để phân tích.")

    else:
        # ==============================
        # 1. BỘ LỌC DỮ LIỆU
        # ==============================

        st.subheader("🔎 Bộ lọc dữ liệu")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            year_options = sorted(
                df["Năm học hiện tại"].dropna().unique()
            )
            selected_year = st.selectbox(
                "Năm học",
                ["Tất cả"] + list(year_options),
                accept_new_options=False,
                filter_mode=None
            )

        with c2:
            club_options = sorted(
                df["Tham gia CLB"].dropna().unique()
            )
            selected_club = st.selectbox(
                "Tham gia CLB",
                ["Tất cả"] + list(club_options),
                accept_new_options=False,
                filter_mode=None
            )

        with c3:
            selected_level = st.selectbox(
                "Mức độ tham gia",
                ["Tất cả", "Thấp", "Trung bình", "Cao"],
                accept_new_options=False,
                filter_mode=None
            )
            
        
        with c4:
            gender_options = sorted(
                df["Giới tính"].dropna().unique()
            )

            selected_gender = st.selectbox(
                "Giới tính",
                ["Tất cả"] + list(gender_options),
                accept_new_options=False,
                filter_mode=None
            )


        # Tạo bản sao để lọc
        filtered_df = df.copy()

        if selected_year != "Tất cả":
            filtered_df = filtered_df[
                filtered_df["Năm học hiện tại"] == selected_year
            ]

        if selected_club != "Tất cả":
            filtered_df = filtered_df[
                filtered_df["Tham gia CLB"] == selected_club
            ]

        if selected_level != "Tất cả":
            filtered_df = filtered_df[
                filtered_df["Mức độ tham gia"] == selected_level
            ]
            
        
        if selected_gender != "Tất cả":
            filtered_df = filtered_df[
                filtered_df["Giới tính"] == selected_gender
            ]

        st.info(
            f"Đang hiển thị {len(filtered_df)} "
            f"trên tổng số {len(df)} mẫu."
        )

        if filtered_df.empty:
            st.warning("Không có dữ liệu phù hợp với bộ lọc.")
            st.stop()

        # ==============================
        # 2. THẺ THỐNG KÊ
        # ==============================

        counts = filtered_df[
            "Mức độ tham gia"
        ].value_counts()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Tổng mẫu", len(filtered_df))
        c2.metric("Mức thấp", counts.get("Thấp", 0))
        c3.metric("Trung bình", counts.get("Trung bình", 0))
        c4.metric("Mức cao", counts.get("Cao", 0))

        st.divider()

        # ==============================
        # 3. BIỂU ĐỒ NĂM HỌC
        # ==============================

        st.subheader("1. Mức độ tham gia theo năm học")

        year_chart = pd.crosstab(
            filtered_df["Năm học hiện tại"],
            filtered_df["Mức độ tham gia"]
        )

        fig1 = px.bar(
            year_chart.reset_index().melt(
                id_vars="Năm học hiện tại",
                var_name="Mức độ",
                value_name="Số lượng"
            ),
            x="Năm học hiện tại",
            y="Số lượng",
            color="Mức độ",
            barmode="group",
            color_discrete_map={
                "Thấp": "#EF4444",
                "Trung bình": "#F59E0B",
                "Cao": "#22C55E"
            }
        )

        st.plotly_chart(fig1, width="stretch")

        # ==============================
        # 4. BIỂU ĐỒ THAM GIA CLB
        # ==============================

        st.subheader("2. Tham gia CLB và mức độ hoạt động")

        st.plotly_chart(
            chart_group_shares(filtered_df, "Tham gia CLB", list(CLUB.values())),
            width="stretch",
        )

        st.subheader("3. Thời gian rảnh và mức độ tham gia")
        st.plotly_chart(
            chart_group_shares(
                filtered_df, "Thời gian rảnh trung bình mỗi tuần", GROUPS["gio_ranh_tuan"]
            ),
            width="stretch",
        )

        st.subheader("4. Mức độ quan tâm và mức độ tham gia")
        st.plotly_chart(
            chart_group_shares(filtered_df, "Mức độ quan tâm", GROUPS["muc_quan_tam"]),
            width="stretch",
        )

        # ==============================
        # 7. SO SÁNH BẠN BÈ VÀ NHÀ TRƯỜNG
        # ==============================

        st.subheader(
            "5. Khuyến khích bạn bè và hỗ trợ nhà trường"
        )

        comparison = filtered_df[
            ["Khuyến khích bạn bè", "Hỗ trợ nhà trường"]
        ].mean().reset_index()

        comparison.columns = [
            "Yếu tố", "Điểm trung bình"
        ]

        fig5 = px.bar(
            comparison,
            x="Yếu tố",
            y="Điểm trung bình",
            color="Yếu tố",
            text_auto=".2f",
            range_y=[0, 5]
        )

        st.plotly_chart(fig5, width="stretch")

        # ==============================
        # 8. BẢNG DỮ LIỆU
        # ==============================

        st.subheader("📋 Dữ liệu sau khi lọc")

        st.dataframe(
            filtered_df,
            width="stretch",
            hide_index=True
        )

        # Tải dữ liệu đã lọc
        csv = filtered_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "📥 Tải dữ liệu CSV",
            data=csv,
            file_name="du_lieu_da_loc.csv",
            mime="text/csv"
        )

    st.divider()
    st.subheader("Phân tích liên hệ giữa các thuộc tính (toàn bộ dữ liệu)")
    corr = numeric_df.corr(method="spearman")
    st.plotly_chart(px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f"), width="stretch")
    st.caption("Tương quan Spearman trên mã số; các cột giới tính là biến nhị phân. Không suy ra quan hệ nhân quả.")
    mi = mutual_info_classif(numeric_df[FEATURES], numeric_df[TARGET], discrete_features=True, random_state=42)
    mi_df = pd.DataFrame({"Thuộc tính": FEATURES, "Mutual Information": mi}).sort_values("Mutual Information")
    st.plotly_chart(px.bar(mi_df, x="Mutual Information", y="Thuộc tính", orientation="h"), width="stretch")
    st.caption("Phân tích khám phá, không dùng để lựa chọn đặc trưng sau khi xem tập Test.")

elif page == "📈 So sánh mô hình":
    st.header("So sánh các thuật toán")
    if metrics is None:
        st.warning("Cần mô hình đồng bộ với CSV.")
    else:
        rows = [{"Mô hình": name, "CV F1-Macro": v["cv_f1_macro"], "Accuracy Test": v["accuracy"], "F1-Macro Test": v["f1_macro"], "Tham số": str(v.get("best_params", {}))} for name,v in metrics["comparison"].items() if isinstance(v, dict) and "cv_f1_macro" in v]
        table = pd.DataFrame(rows).sort_values("CV F1-Macro", ascending=False)
        st.success(f"Mô hình được chọn theo CV: {metrics['selected_by_cv']}")
        st.dataframe(table, hide_index=True, width="stretch")
        st.plotly_chart(px.bar(table.melt(id_vars="Mô hình", value_vars=["CV F1-Macro", "Accuracy Test", "F1-Macro Test"], var_name="Chỉ số"), x="Mô hình", y="value", color="Chỉ số", barmode="group", range_y=[0,1]), width="stretch")
        st.caption("Chọn mô hình theo CV trên tập huấn luyện, không theo kết quả Test.")
        st.download_button("Tải bảng so sánh", table.to_csv(index=False).encode("utf-8-sig"), "model_comparison.csv", "text/csv")

elif page == "ℹ️ Giới thiệu":
    st.header("ℹ️ GIỚI THIỆU ĐỀ TÀI")
    st.subheader("Dự đoán mức độ tham gia hoạt động xã hội của sinh viên")
    st.write("Môn học: Khoa học dữ liệu và ứng dụng | Lĩnh vực: Hoạt động xã hội")
    st.divider()
    st.subheader("👥 Bảng phân công nhiệm vụ")
    st.dataframe(pd.DataFrame([
        {"MSSV": "23050142", "Họ và tên": "Hồ Chanh Phát", "Vai trò": "Data Engineer", "Nhiệm vụ chính": "Thu thập, làm sạch, chuẩn hóa, mã hóa và tiền xử lý dữ liệu khảo sát."},
        {"MSSV": "23050181", "Họ và tên": "Nguyễn Quang Hoài Đức", "Vai trò": "Data Analyst", "Nhiệm vụ chính": "Phân tích, khai phá, trực quan hóa dữ liệu và xây dựng Dashboard thống kê."},
        {"MSSV": "23050155", "Họ và tên": "Bùi Anh Dũng", "Vai trò": "Machine Learning Engineer", "Nhiệm vụ chính": "Xây dựng, huấn luyện, đánh giá mô hình học máy và triển khai ứng dụng dự đoán."},
    ]), hide_index=True, width="stretch")
    st.divider()
    st.subheader("🎯 Mục tiêu nghiên cứu")
    st.markdown("- Khám phá các yếu tố liên quan đến mức độ tham gia hoạt động xã hội.\n- So sánh các thuật toán phân loại và lựa chọn mô hình theo F1-Macro kiểm định chéo.\n- Xây dựng ứng dụng trực quan hóa và dự đoán mức độ tham gia.")
    st.subheader("📊 Bộ dữ liệu")
    c1, c2, c3 = st.columns(3)
    c1.metric("Số mẫu", f"{len(numeric_df):,}")
    c2.metric("Câu hỏi đầu vào", 9)
    c3.metric("Nhãn phân loại", len(LEVELS))
    st.dataframe(pd.DataFrame({"Mức độ": ["Thấp", "Trung bình", "Cao"], "Số hoạt động": ["0–2", "3–4", "Từ 5"]}), hide_index=True, width="stretch")
    st.caption("Ngưỡng phân loại là quy ước của đề tài. Nguồn gốc dữ liệu cần được xác nhận trong báo cáo.")
    st.divider()
    st.subheader("🔄 Quy trình thực hiện")
    steps = ["Thu thập dữ liệu", "Làm sạch và mã hóa", "Phân tích và trực quan hóa", "Huấn luyện và tối ưu", "So sánh và đánh giá", "Triển khai Streamlit"]
    for i, step in enumerate(steps, 1):
        st.markdown(f"**{i}. {step}**")
    st.divider()
    st.subheader("🏆 Kết quả đạt được")
    try:
        intro_bundle = joblib.load(BASE / "best_model.joblib")
        if intro_bundle["data_hash"] != data_hash:
            st.warning("Mô hình chưa đồng bộ với dữ liệu hiện tại.")
        else:
            intro_metrics = intro_bundle["metrics"]
            st.write(f"Mô hình được lựa chọn theo CV: **{intro_metrics['selected_by_cv']}**")
            comparisons = intro_metrics["comparison"]
            selected = comparisons[intro_metrics["selected_by_cv"]]
            c1, c2, c3 = st.columns(3)
            c1.metric("Số mô hình học máy", sum(isinstance(v, dict) and "cv_f1_macro" in v for v in comparisons.values()))
            c2.metric("Accuracy Test", f"{selected['accuracy']:.2%}")
            c3.metric("F1-Macro Test", f"{selected['f1_macro']:.2%}")
            st.caption(f"CV F1-Macro: {selected['cv_f1_macro']:.2%}")
    except Exception:
        st.info("Chưa có kết quả mô hình đồng bộ. Hãy kiểm tra file best_model.joblib.")
    st.divider()
    st.subheader("💻 Công nghệ sử dụng")
    st.write("Python · Pandas · NumPy · Scikit-learn · Streamlit · Plotly · Matplotlib · Joblib")
    st.subheader("📌 Hạn chế và hướng phát triển")
    st.write("Dữ liệu khảo sát cắt ngang không chứng minh khả năng dự báo tương lai. Kết quả cần kiểm chứng trên khảo sát độc lập. Có thể mở rộng phạm vi khảo sát và đánh giá khả năng khái quát của mô hình.")

elif page == '🔮 Dự đoán':

    st.header("🔮 DỰ ĐOÁN MỨC ĐỘ THAM GIA")
    st.write(
        "Nhập thông tin sinh viên để dự đoán "
        "mức độ tham gia hoạt động xã hội."
    )

    if model is None:
        st.warning(
            "Chưa có mô hình. "
            "Hãy chạy python train_model.py trước."
        )

    else:
        with st.form("prediction_form"):

            c1, c2 = st.columns(2)

            with c1:
                st.subheader("👤 Thông tin sinh viên")

                age = st.number_input(
                    "1. Tuổi",
                    min_value=int(numeric_df["tuoi"].min()),
                    max_value=int(numeric_df["tuoi"].max()),
                    value=int(numeric_df["tuoi"].median())
                )

                gender = st.selectbox("2. Giới tính", GENDERS, index=1, accept_new_options=False, filter_mode=None)
                year = st.selectbox("3. Năm học hiện tại", GROUPS["nam_hoc"], accept_new_options=False, filter_mode=None)
                study = st.selectbox("4. Thời gian học mỗi ngày", GROUPS["gio_hoc_ngay"], accept_new_options=False, filter_mode=None)
                free = st.selectbox("5. Thời gian rảnh mỗi tuần", GROUPS["gio_ranh_tuan"], accept_new_options=False, filter_mode=None)

            with c2:
                st.subheader("🤝 Hoạt động xã hội")

                club = st.selectbox(
                    "6. Có tham gia CLB, Đoàn, Hội?",
                    ["Có", "Không"],
                    accept_new_options=False,
                    filter_mode=None
                )

                friends = st.selectbox(
                    "7. Mức khuyến khích của bạn bè",
                    options=[1, 2, 3, 4, 5],
                    index=2,
                    format_func=lambda x: {
                        1: "Không ảnh hưởng",
                        2: "Ít ảnh hưởng",
                        3: "Ảnh hưởng trung bình",
                        4: "Ảnh hưởng nhiều",
                        5: "Ảnh hưởng rất nhiều"
                    }[x],
                    accept_new_options=False,
                    filter_mode=None
                )

                school = st.selectbox(
                    "8. Mức hỗ trợ của nhà trường",
                    options=[1, 2, 3, 4, 5],
                    index=2,
                    format_func=lambda x: {
                        1: "Không hỗ trợ",
                        2: "Ít hỗ trợ",
                        3: "Hỗ trợ trung bình",
                        4: "Hỗ trợ nhiều",
                        5: "Hỗ trợ rất nhiều"
                    }[x],
                    accept_new_options=False,
                    filter_mode=None
                )

                interest = st.selectbox("9. Mức quan tâm hoạt động xã hội", GROUPS["muc_quan_tam"], index=2, accept_new_options=False, filter_mode=None)

            submit = st.form_submit_button(
                "🔮 DỰ ĐOÁN NGAY",
                type="primary",
                width="stretch"
            )

        if submit:

            # Dùng cùng quy ước mã hóa và thứ tự cột như tập huấn luyện.
            row = {
                "tuoi": age,
                "nam_hoc": GROUPS["nam_hoc"].index(year) + 1,
                "gio_hoc_ngay": GROUPS["gio_hoc_ngay"].index(study) + 1,
                "gio_ranh_tuan": GROUPS["gio_ranh_tuan"].index(free) + 1,
                "tham_gia_clb": int(club == "Có"),
                "anh_huong_ban_be": friends,
                "ho_tro_nha_truong": school,
                "muc_quan_tam": GROUPS["muc_quan_tam"].index(interest) + 1,
                **{f"gioi_tinh_{value}": int(value == gender) for value in GENDERS},
            }
            input_data = pd.DataFrame([row], columns=FEATURES)
            prediction = LEVELS[model.predict(input_data)[0]]

            # Lấy xác suất dự đoán
            probabilities = model.predict_proba(
                input_data
            )[0]

            st.divider()
            st.subheader("📋 KẾT QUẢ DỰ ĐOÁN")

            # Hiển thị kết quả
            if prediction == "Thấp":
                st.error("🔴 MỨC ĐỘ THAM GIA: THẤP")

            elif prediction == "Trung bình":
                st.warning(
                    "🟡 MỨC ĐỘ THAM GIA: TRUNG BÌNH"
                )

            else:
                st.success("🟢 MỨC ĐỘ THAM GIA: CAO")

            # Tạo bảng xác suất
            prob_df = pd.DataFrame({
                "Mức độ": [LEVELS[code] for code in model.classes_],
                "Xác suất": probabilities * 100
            })

            # Vẽ biểu đồ xác suất
            fig = px.bar(
                prob_df,
                x="Mức độ",
                y="Xác suất",
                color="Mức độ",
                text_auto=".1f",
                color_discrete_map={
                    "Thấp": "#EF4444",
                    "Trung bình": "#F59E0B",
                    "Cao": "#22C55E"
                },
                category_orders={
                    "Mức độ": [
                        "Thấp", "Trung bình", "Cao"
                    ]
                },
                range_y=[0, 100]
            )

            fig.update_layout(
                showlegend=False,
                yaxis_title="Xác suất mô hình (%)",
                xaxis_title="Mức độ tham gia"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            st.caption(
                "Đây là xác suất ước lượng từ mô hình "
                "mô hình, không phải độ chắc chắn "
                "tuyệt đối của kết quả."
            )

            # Gợi ý theo từng mức độ
            st.subheader("💡 Gợi ý tham gia hoạt động")

            if prediction == "Thấp":
                st.info(
                    "Sinh viên có thể bắt đầu bằng "
                    "những hoạt động ngắn, phù hợp "
                    "với thời gian rảnh."
                )

            elif prediction == "Trung bình":
                st.info(
                    "Sinh viên có thể duy trì hoạt động "
                    "hiện tại và thử tham gia thêm "
                    "các chương trình tình nguyện."
                )

            else:
                st.info(
                    "Sinh viên có thể tiếp tục phát huy "
                    "tinh thần tham gia hoạt động xã hội "
                    "và chia sẻ kinh nghiệm với bạn bè."
                )

else:
    st.header("ĐÁNH GIÁ MÔ HÌNH")

    st.write(
        "Đánh giá hiệu quả của thuật toán được chọn "
        "trong việc dự đoán mức độ tham gia hoạt động xã hội."
    )

    if model is None or metrics is None:
        st.warning(
            "Chưa có kết quả huấn luyện. "
            "Hãy chạy python train_model.py trước."
        )

    else:
        # =====================================
        # 1. CÁC CHỈ SỐ ĐÁNH GIÁ
        # =====================================
        
        # =====================================
        # # SO SÁNH 3 MÔ HÌNH HỌC MÁY
        # =====================================

        st.subheader("📈 So sánh các mô hình trên cùng tập kiểm tra")

        comparison = metrics.get("comparison", {})
        comparison_rows = []
        for model_name in comparison:
            result = comparison.get(model_name)
            if isinstance(result, dict):
                comparison_rows.append({
                    "Mô hình": model_name,
                    "Accuracy (%)": result.get("accuracy", 0) * 100,
                    "F1 Macro (%)": result.get("f1_macro", 0) * 100
                })

        if comparison_rows:
            comparison_df = pd.DataFrame(comparison_rows)
            comparison_chart = comparison_df.melt(
                id_vars="Mô hình",
                var_name="Chỉ số",
                value_name="Giá trị (%)"
            )
            fig_comparison = px.bar(
                comparison_chart,
                x="Mô hình",
                y="Giá trị (%)",
                color="Chỉ số",
                barmode="group",
                text_auto=".1f",
                range_y=[0, 100]
            )
            fig_comparison.update_layout(
                yaxis_title="Giá trị (%)",
                xaxis_title="",
                legend_title="Chỉ số đánh giá"
            )
            st.plotly_chart(fig_comparison, width="stretch")
            st.dataframe(
                comparison_df,
                width="stretch",
                hide_index=True
            )

        if comparison:
            st.info(
                f"{metrics['best_model']}: Accuracy huấn luyện "
                f"{comparison.get('optimized_train_accuracy', 0):.1%}; "
                f"Accuracy kiểm tra {comparison.get('optimized_test_accuracy', 0):.1%}; "
                f"chênh lệch {comparison.get('optimized_gap', 0):.1%}. "
                f"F1 Macro kiểm định chéo: {comparison.get('cv_f1_macro', 0):.1%}."
            )

        st.divider()

        

        st.subheader("📊 Các chỉ số đánh giá")

        accuracy = metrics["accuracy"]

        report = metrics["classification_report"]

        precision = report["macro avg"]["precision"]
        recall = report["macro avg"]["recall"]
        f1 = report["macro avg"]["f1-score"]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Accuracy", f"{accuracy:.1%}")
        c2.metric("Precision", f"{precision:.1%}")
        c3.metric("Recall", f"{recall:.1%}")
        c4.metric("F1-score", f"{f1:.1%}")

        st.caption(
            "Precision, Recall và F1-score được tính "
            "theo trung bình Macro."
        )

        st.info(
            f"Số mẫu huấn luyện: {metrics['train_size']} | "
            f"Số mẫu kiểm tra: {metrics['test_size']}"
        )

        st.divider()

        # =====================================
        # 2. MA TRẬN NHẦM LẪN
        # =====================================

        st.subheader("🔍 Ma trận nhầm lẫn")

        labels = metrics["labels"]

        cm = np.array(metrics["confusion_matrix"])

        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=labels,
                y=labels,
                colorscale="Blues",
                text=cm,
                texttemplate="%{text}",
                hovertemplate=(
                    "Thực tế: %{y}<br>"
                    "Dự đoán: %{x}<br>"
                    "Số lượng: %{z}<extra></extra>"
                )
            )
        )

        fig_cm.update_layout(
            xaxis_title="Mức độ dự đoán",
            yaxis_title="Mức độ thực tế",
            height=420
        )

        st.plotly_chart(
            fig_cm,
            width="stretch"
        )

        st.caption(
            "Các ô trên đường chéo chính là số mẫu "
            "được dự đoán đúng. Các ô còn lại là "
            "những trường hợp dự đoán sai."
        )

        st.divider()

        # =====================================
        # 3. PRECISION, RECALL, F1 THEO NHÓM
        # =====================================

        st.subheader(
            "📈 Đánh giá chi tiết từng mức độ tham gia"
        )

        rows = []

        for label in labels:
            r = report[label]

            rows.append({
                "Mức độ": label,
                "Precision": r["precision"],
                "Recall": r["recall"],
                "F1-score": r["f1-score"],
                "Số mẫu": int(r["support"])
            })

        detail_df = pd.DataFrame(rows)

        st.dataframe(
            detail_df,
            width="stretch",
            hide_index=True
        )

        # Chuyển dữ liệu để vẽ biểu đồ
        detail_chart = detail_df.melt(
            id_vars=["Mức độ"],
            value_vars=[
                "Precision", "Recall", "F1-score"
            ],
            var_name="Chỉ số",
            value_name="Giá trị"
        )

        fig_detail = px.bar(
            detail_chart,
            x="Mức độ",
            y="Giá trị",
            color="Chỉ số",
            barmode="group",
            range_y=[0, 1]
        )

        st.plotly_chart(
            fig_detail,
            width="stretch"
        )

        st.divider()

        # =====================================
        # 4. FEATURE IMPORTANCE
        # =====================================

        st.subheader(
            "⭐ Mức độ quan trọng của các thuộc tính"
        )

        X = numeric_df[FEATURES]
        y = numeric_df[TARGET]
        groups = pd.util.hash_pandas_object(X, index=False)
        _, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(X, y, groups))
        if metrics.get("split_method") == "StratifiedGroupKFold" and len(te) == metrics["test_size"]:
            result = permutation_importance(model, X.iloc[te], y.iloc[te], scoring="f1_macro", n_repeats=5, random_state=42)
            importance_df = pd.DataFrame({"Thuộc tính": FEATURES, "Độ quan trọng": result.importances_mean}).sort_values("Độ quan trọng")
            st.plotly_chart(px.bar(importance_df, x="Độ quan trọng", y="Thuộc tính", orientation="h"), width="stretch")
            st.caption("Permutation Importance trên tập Test: mức giảm F1-Macro khi xáo trộn từng cột. Giá trị âm có thể xuất hiện; không suy ra nhân quả.")
        if hasattr(model, "tree_"):
            st.subheader("Sơ đồ cây quyết định")
            depth = st.slider("Số tầng cây muốn hiển thị", 1, 5, 3)
            fig_tree, ax = plt.subplots(figsize=(20, 9))
            plot_tree(model, feature_names=FEATURES, class_names=[LEVELS[code] for code in model.classes_], filled=True, rounded=True, fontsize=8, max_depth=depth, ax=ax)
            st.pyplot(fig_tree)
            plt.close(fig_tree)
        else:
            st.info("Chọn Decision Tree ở thanh bên để xem sơ đồ cây.")

        st.divider()

        # =====================================
        # 6. NHẬN XÉT KẾT QUẢ
        # =====================================

        st.subheader("📝 Nhận xét mô hình")

        if accuracy >= 0.8:
            st.success(
                "Mô hình đạt Accuracy từ 80% trở lên "
                "trên tập kiểm tra."
            )

        elif accuracy >= 0.6:
            st.warning(
                "Mô hình có Accuracy từ 60% đến dưới 80%. "
                "Có thể tiếp tục cải thiện."
            )

        else:
            st.error(
                "Accuracy dưới 60%. Cần kiểm tra dữ liệu, "
                "đặc trưng và cách huấn luyện."
            )

        st.write(
            "Cần xem xét thêm Precision, Recall, F1-score "
            "của từng nhóm và ma trận nhầm lẫn, "
            "không nên chỉ dựa vào Accuracy."
        )

        st.caption(
            "Kết quả đánh giá được tính từ tập kiểm tra tách riêng "
            "trong bộ dữ liệu đã làm sạch và mã hóa. "
            "Kết quả chỉ phản ánh bộ dữ liệu hiện có, không bảo đảm "
            "khả năng khái quát cho mọi sinh viên."
        )

