from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "data" / "du_lieu_da_xu_ly.csv"
MODEL_FILE = BASE / "decision_tree_encoded.joblib"
TARGET = "muc_do_tham_gia"
LEVELS = {1: "Thấp", 2: "Trung bình", 3: "Cao"}
GENDERS = ("Khác", "Nam", "Nữ")
GENDER_COLUMNS = [f"gioi_tinh_{gender}" for gender in GENDERS]
GROUPS = {
    "nam_hoc": ["Năm 1", "Năm 2", "Năm 3", "Năm 4", "Năm 4 trở lên"],
    "gio_hoc_ngay": [
        "Dưới 2 giờ/ngày", "2–4 giờ/ngày", "Trên 4–6 giờ/ngày", "Trên 6 giờ/ngày",
    ],
    "gio_ranh_tuan": [
        "Dưới 5 giờ/tuần", "5–10 giờ/tuần", "Trên 10–15 giờ/tuần", "Trên 15 giờ/tuần",
    ],
    "muc_quan_tam": [
        "Không quan tâm", "Ít quan tâm", "Quan tâm trung bình",
        "Quan tâm nhiều", "Quan tâm rất nhiều",
    ],
}
CLUB = {0: "Không", 1: "Có"}
FEATURES = [
    "tuoi", "nam_hoc", "gio_hoc_ngay", "gio_ranh_tuan", "tham_gia_clb",
    "anh_huong_ban_be", "ho_tro_nha_truong", "muc_quan_tam", *GENDER_COLUMNS,
]


def read_data(path=DATA_FILE):
    content = path.read_bytes()
    df = pd.read_csv(BytesIO(content), encoding="utf-8-sig")
    fields = FEATURES + [TARGET]
    if set(df.columns) != set(fields) or len(df.columns) != len(fields) or df.empty:
        raise ValueError("CSV cần có đủ 11 cột đầu vào và cột muc_do_tham_gia.")
    df = df[fields].apply(pd.to_numeric, errors="raise")
    valid_codes = {
        "tuoi": range(15, 81),
        "tham_gia_clb": CLUB,
        "anh_huong_ban_be": range(1, 6),
        "ho_tro_nha_truong": range(1, 6),
        TARGET: LEVELS,
        **{key: range(1, len(values) + 1) for key, values in GROUPS.items()},
        **{column: (0, 1) for column in GENDER_COLUMNS},
    }
    for column, allowed in valid_codes.items():
        if not df[column].isin(allowed).all():
            raise ValueError(f"Cột {column} có dữ liệu thiếu hoặc mã không hợp lệ.")
    if not df[GENDER_COLUMNS].sum(axis=1).eq(1).all():
        raise ValueError("Mỗi dòng phải có đúng một mã giới tính bằng 1.")
    return df.astype(int), sha256(content).hexdigest()


def main():
    df, data_hash = read_data()
    x_train, x_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42, stratify=df[TARGET]
    )
    search = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        {"max_depth": [3, 4, 5, 6, 8], "min_samples_leaf": [5, 10, 18, 25]},
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="f1_macro",
    )
    search.fit(x_train, y_train)
    model = search.best_estimator_
    comparison = {}
    for name, candidate in [
        ("DummyClassifier", DummyClassifier(strategy="most_frequent")),
        ("Decision Tree ban dau", DecisionTreeClassifier(random_state=42)),
        ("Decision Tree toi uu", model),
    ]:
        if candidate is not model:
            candidate.fit(x_train, y_train)
        predictions = candidate.predict(x_test)
        comparison[name] = {
            "accuracy": accuracy_score(y_test, predictions),
            "f1_macro": f1_score(y_test, predictions, average="macro"),
        }

    predictions = model.predict(x_test)
    train_accuracy = model.score(x_train, y_train)
    accuracy = accuracy_score(y_test, predictions)
    comparison.update(
        optimized_train_accuracy=train_accuracy,
        optimized_test_accuracy=accuracy,
        optimized_gap=train_accuracy - accuracy,
        cv_f1_macro=search.best_score_,
    )
    metrics = {
        "accuracy": accuracy,
        "classification_report": classification_report(
            y_test, predictions, labels=list(LEVELS), target_names=list(LEVELS.values()),
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=list(LEVELS)).tolist(),
        "labels": list(LEVELS.values()),
        "train_size": len(x_train),
        "test_size": len(x_test),
        "comparison": comparison,
    }
    # Lưu mô hình và chỉ số cùng nhau để ứng dụng luôn đọc đúng một lần huấn luyện.
    joblib.dump({"model": model, "metrics": metrics, "data_hash": data_hash}, MODEL_FILE)
    print(f"Số mẫu huấn luyện / kiểm tra: {len(x_train)} / {len(x_test)}")
    print(f"Accuracy huấn luyện: {train_accuracy:.1%}")
    print(f"Accuracy kiểm tra: {accuracy:.1%}")
    print(f"F1-macro kiểm tra: {metrics['classification_report']['macro avg']['f1-score']:.1%}")


if __name__ == "__main__":
    main()
