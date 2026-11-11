from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
import numpy as np
import plotly.graph_objects as go

BASE = Path(__file__).resolve().parent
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
    "Decision Tree Classification"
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
            "🌳 Đánh giá mô hình"
        ]
    )

    st.divider()

    st.markdown("**Thông tin hệ thống**")
    st.caption("Thuật toán: Decision Tree")
    st.caption("Thuộc tính đầu vào: 9")
    st.caption("Nhãn dự đoán: 3")

    st.divider()

    st.caption(
        "Đề tài môn Khoa học dữ liệu và ứng dụng"
    )

model_file = BASE/'decision_tree.joblib'
data_file = BASE / 'data' / 'du_lieu_da_xu_ly.csv'
metrics_file = BASE/'metrics.json'
model = joblib.load(model_file) if model_file.exists() else None
df = pd.read_csv(data_file) if data_file.exists() else None
metrics = json.loads(metrics_file.read_text(encoding='utf-8')) if metrics_file.exists() else None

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

        c1.metric("👥 Tổng sinh viên", total)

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
                use_container_width=True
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
                use_container_width=True
            )

        st.divider()

        # 4. Hiển thị dữ liệu
        st.subheader("📋 Dữ liệu khảo sát")

        st.dataframe(
            df,
            use_container_width=True,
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
                ["Tất cả"] + list(year_options)
            )

        with c2:
            club_options = sorted(
                df["Tham gia CLB"].dropna().unique()
            )
            selected_club = st.selectbox(
                "Tham gia CLB",
                ["Tất cả"] + list(club_options)
            )

        with c3:
            selected_level = st.selectbox(
                "Mức độ tham gia",
                ["Tất cả", "Thấp", "Trung bình", "Cao"]
            )
            
        
        with c4:
            gender_options = sorted(
                df["Giới tính"].dropna().unique()
            )

            selected_gender = st.selectbox(
                "Giới tính",
                ["Tất cả"] + list(gender_options)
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
            f"trên tổng số {len(df)} sinh viên."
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

        c1.metric("Tổng sinh viên", len(filtered_df))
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

        st.plotly_chart(fig1, use_container_width=True)

        # ==============================
        # 4. BIỂU ĐỒ THAM GIA CLB
        # ==============================

        st.subheader("2. Tham gia CLB và mức độ hoạt động")

        club_chart = pd.crosstab(
            filtered_df["Tham gia CLB"],
            filtered_df["Mức độ tham gia"],
            normalize="index"
        ) * 100

        fig2 = px.bar(
            club_chart.reset_index().melt(
                id_vars="Tham gia CLB",
                var_name="Mức độ",
                value_name="Tỷ lệ (%)"
            ),
            x="Tham gia CLB",
            y="Tỷ lệ (%)",
            color="Mức độ",
            barmode="stack"
        )

        st.plotly_chart(fig2, use_container_width=True)

        # ==============================
        # 5. BIỂU ĐỒ THỜI GIAN RẢNH
        # ==============================

        st.subheader(
            "3. Thời gian rảnh và mức độ tham gia"
        )

        fig3 = px.box(
            filtered_df,
            x="Mức độ tham gia",
            y="Thời gian rảnh trung bình mỗi tuần",
            color="Mức độ tham gia",
            category_orders={
                "Mức độ tham gia": [
                    "Thấp", "Trung bình", "Cao"
                ]
            }
        )

        st.plotly_chart(fig3, use_container_width=True)

        # ==============================
        # 6. BIỂU ĐỒ MỨC ĐỘ QUAN TÂM
        # ==============================

        st.subheader(
            "4. Mức độ quan tâm và số hoạt động"
        )

        interest_chart = (
            filtered_df.groupby("Mức độ quan tâm")[
                "Số hoạt động trong 3 tháng"
            ]
            .mean()
            .reset_index()
        )

        fig4 = px.line(
            interest_chart,
            x="Mức độ quan tâm",
            y="Số hoạt động trong 3 tháng",
            markers=True,
            labels={
                "Số hoạt động trong 3 tháng":
                    "Số hoạt động trung bình"
            }
        )

        st.plotly_chart(fig4, use_container_width=True)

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

        st.plotly_chart(fig5, use_container_width=True)

        # ==============================
        # 8. BẢNG DỮ LIỆU
        # ==============================

        st.subheader("📋 Dữ liệu sau khi lọc")

        st.dataframe(
            filtered_df,
            use_container_width=True,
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
                    min_value=15,
                    max_value=80,
                    value=20
                )

                gender = st.selectbox(
                    "2. Giới tính",
                    ["Nam", "Nữ", "Khác",
                     "Không muốn trả lời"]
                )

                year = st.selectbox(
                    "3. Năm học hiện tại",
                    ["Năm 1", "Năm 2", "Năm 3",
                     "Năm 4", "Năm 5", "Khác"]
                )

                study = st.number_input(
                    "4. Thời gian học mỗi ngày (giờ)",
                    min_value=0.0,
                    max_value=24.0,
                    value=5.0,
                    step=0.5
                )

                free = st.number_input(
                    "5. Thời gian rảnh mỗi tuần (giờ)",
                    min_value=0.0,
                    max_value=168.0,
                    value=12.0,
                    step=1.0
                )

            with c2:
                st.subheader("🤝 Hoạt động xã hội")

                club = st.selectbox(
                    "6. Có tham gia CLB, Đoàn, Hội?",
                    ["Có", "Không"]
                )

                friends = st.slider(
                    "7. Mức khuyến khích của bạn bè",
                    1, 5, 3
                )

                school = st.slider(
                    "8. Mức hỗ trợ của nhà trường",
                    1, 5, 3
                )

                interest = st.slider(
                    "9. Mức quan tâm hoạt động xã hội",
                    1, 5, 3
                )

            submit = st.form_submit_button(
                "🔮 DỰ ĐOÁN NGAY",
                type="primary",
                use_container_width=True
            )

        if submit:

            # Tạo dữ liệu đầu vào
            input_data = pd.DataFrame([{
                "Tuổi": age,
                "Giới tính": gender,
                "Năm học hiện tại": year,
                "Thời gian học trung bình mỗi ngày": study,
                "Thời gian rảnh trung bình mỗi tuần": free,
                "Tham gia CLB": club,
                "Khuyến khích bạn bè": friends,
                "Hỗ trợ nhà trường": school,
                "Mức độ quan tâm": interest
            }])

            # Dự đoán bằng Decision Tree
            prediction = model.predict(input_data)[0]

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
                "Mức độ": model.classes_,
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
                use_container_width=True
            )

            st.caption(
                "Đây là xác suất ước lượng từ mô hình "
                "Decision Tree, không phải độ chắc chắn "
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
    st.header("🌳 ĐÁNH GIÁ MÔ HÌNH DECISION TREE")

    st.write(
        "Đánh giá hiệu quả của thuật toán Decision Tree "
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
        # SO SÁNH TRƯỚC VÀ SAU TỐI ƯU
        # =====================================

        st.subheader("📈 So sánh mô hình trước và sau tối ưu")

        # Lấy số liệu thực tế từ metrics.json, không nhập cứng.
        model_comparison = metrics.get("model_comparison", {})
        dummy_result = model_comparison.get("dummy")
        baseline_result = model_comparison.get("baseline")
        optimized_result = model_comparison.get("optimized")

        if baseline_result and optimized_result and dummy_result:
            model_labels = {
                "dummy": "DummyClassifier",
                "baseline": "Decision Tree ban đầu",
                "optimized": "Decision Tree tối ưu",
            }
            comparison_rows = []
            for key, label in model_labels.items():
                result = model_comparison[key]
                comparison_rows.extend([
                    {"Mô hình": label, "Chỉ số": "Accuracy huấn luyện", "Giá trị (%)": result["train_accuracy"] * 100},
                    {"Mô hình": label, "Chỉ số": "Accuracy kiểm tra", "Giá trị (%)": result["test_accuracy"] * 100},
                    {"Mô hình": label, "Chỉ số": "F1 Macro kiểm tra", "Giá trị (%)": result["test_f1_macro"] * 100},
                    {"Mô hình": label, "Chỉ số": "Chênh lệch Accuracy", "Giá trị (%)": result["accuracy_gap"] * 100},
                ])

            comparison_df = pd.DataFrame(comparison_rows)
            fig_comparison = px.bar(
                comparison_df,
                x="Chỉ số",
                y="Giá trị (%)",
                color="Mô hình",
                barmode="group",
                text_auto=".2f",
                color_discrete_map={
                    "DummyClassifier": "#64748B",
                    "Decision Tree ban đầu": "#F59E0B",
                    "Decision Tree tối ưu": "#2563EB",
                },
            )
            fig_comparison.update_layout(
                yaxis_title="Giá trị (%)",
                xaxis_title="",
                yaxis_range=[0, 100],
            )
            st.plotly_chart(fig_comparison, use_container_width=True)

            table_df = comparison_df.pivot(
                index="Chỉ số", columns="Mô hình", values="Giá trị (%)"
            ).round(2)
            st.dataframe(table_df, use_container_width=True)

            accuracy_change = (
                optimized_result["test_accuracy"] - baseline_result["test_accuracy"]
            ) * 100
            gap_change = (
                optimized_result["accuracy_gap"] - baseline_result["accuracy_gap"]
            ) * 100
            st.info(
                f"Accuracy kiểm tra thay đổi {accuracy_change:+.2f} điểm phần trăm; "
                f"chênh lệch huấn luyện–kiểm tra thay đổi {gap_change:+.2f} điểm phần trăm "
                "so với Decision Tree ban đầu. "
                "Cần xem thêm F1 Macro và kết quả DummyClassifier để đánh giá."
            )
            optimization = metrics.get("optimization", {})
            if optimization:
                st.caption(
                    f"F1 Macro kiểm định chéo: {optimization['cv_f1_macro']:.2%} "
                    f"({optimization['cv_folds']} folds). "
                    f"Tham số tốt nhất: {optimization['best_params']}"
                )
        else:
            st.warning(
                "Chưa có số liệu so sánh tự động. Hãy chạy lại "
                "`python train_model.py` bằng file huấn luyện mới để cập nhật metrics.json."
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
            use_container_width=True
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
            use_container_width=True,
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
            use_container_width=True
        )

        st.divider()

        # =====================================
        # 4. FEATURE IMPORTANCE
        # =====================================

        st.subheader(
            "⭐ Mức độ quan trọng của các thuộc tính"
        )

        # Lấy tên thuộc tính sau tiền xử lý
        feature_names = (
            model.named_steps["prep"]
            .get_feature_names_out()
        )

        # Lấy mức độ quan trọng từ cây quyết định
        importance_values = (
            model.named_steps["tree"]
            .feature_importances_
        )

        importance_df = pd.DataFrame({
            "Thuộc tính": feature_names,
            "Độ quan trọng": importance_values
        })

        importance_df = importance_df.sort_values(
            "Độ quan trọng",
            ascending=False
        )

        fig_imp = px.bar(
            importance_df.head(15),
            x="Độ quan trọng",
            y="Thuộc tính",
            orientation="h",
            color="Độ quan trọng",
            color_continuous_scale="Blues"
        )

        fig_imp.update_layout(
            yaxis={
                "categoryorder": "total ascending"
            },
            height=500
        )

        st.plotly_chart(
            fig_imp,
            use_container_width=True
        )

        st.caption(
            "Feature Importance cho biết thuộc tính "
            "được cây quyết định sử dụng nhiều đến mức nào "
            "để phân chia dữ liệu. Đây không phải bằng chứng "
            "về quan hệ nguyên nhân - kết quả."
        )

        st.divider()

        # =====================================
        # 5. SƠ ĐỒ CÂY QUYẾT ĐỊNH
        # =====================================

        st.subheader("🌳 Sơ đồ cây quyết định")

        depth = st.slider(
            "Số tầng cây muốn hiển thị",
            min_value=1,
            max_value=5,
            value=3
        )

        fig_tree, ax = plt.subplots(
            figsize=(20, 9)
        )

        plot_tree(
            model.named_steps["tree"],
            feature_names=feature_names,
            class_names=list(model.classes_),
            filled=True,
            rounded=True,
            fontsize=8,
            max_depth=depth,
            ax=ax
        )

        st.pyplot(fig_tree)

        plt.close(fig_tree)

        st.caption(
            "Sơ đồ hiển thị các điều kiện phân nhánh "
            "mà Decision Tree sử dụng để dự đoán."
        )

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
            "Nếu dữ liệu huấn luyện là dữ liệu giả lập, "
            "các kết quả đánh giá chỉ có ý nghĩa "
            "thử nghiệm, chưa phản ánh hiệu quả "
            "trên dữ liệu khảo sát thực tế."
        )

