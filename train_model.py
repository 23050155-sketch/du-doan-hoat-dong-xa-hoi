from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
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
    X, y = df[FEATURES], df[TARGET]
    groups = pd.util.hash_pandas_object(X, index=False)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr, te = next(outer.split(X, y, groups))
    x_train, x_test = X.iloc[tr], X.iloc[te]
    y_train, y_test = y.iloc[tr], y.iloc[te]
    g_train = groups.iloc[tr]
    assert not set(g_train) & set(groups.iloc[te])
    cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(x_train, y_train, g_train))
    
    def scaled(estimator):
        return Pipeline([
            ("scale", StandardScaler()), 
            ("model", estimator)])
    
    
    configs = {
        "Decision Tree": (
            DecisionTreeClassifier(random_state=42),
            {
                "max_depth": [3, 4, 5, 6, 8],
                "min_samples_leaf": [5, 10, 18, 25]
            }
        ),

        "Random Forest": (
            RandomForestClassifier(
                random_state=42,
                n_estimators=150
            ),
            {
                "max_depth": [5, 10, None],
                "min_samples_leaf": [2, 5, 10]
            }
        ),

        "Logistic Regression": (
            scaled(LogisticRegression(max_iter=2000)),
            {
                "model__C": [0.1, 1, 10]
            }
        )
    }
    searches = {}
    for name,(estimator,params) in configs.items():
        search = GridSearchCV(estimator,params,cv=cv,scoring="f1_macro",n_jobs=2,error_score="raise")
        search.fit(x_train,y_train)
        searches[name] = search
        print(f"{name}: CV F1-Macro = {search.best_score_:.4f}",flush=True)
    best_name = max(searches,key=lambda name: searches[name].best_score_)
    comparison = {}
    for name,search in searches.items():
        model = search.best_estimator_
        pred = model.predict(x_test)
        comparison[name] = {"accuracy":accuracy_score(y_test,pred),"f1_macro":f1_score(y_test,pred,average="macro"),"cv_f1_macro":float(search.best_score_),"best_params":search.best_params_}
    def bundle(name):
        search = searches[name]
        model = search.best_estimator_
        pred = model.predict(x_test)
        acc = accuracy_score(y_test,pred)
        train_acc = model.score(x_train,y_train)
        comp = dict(comparison, optimized_train_accuracy=train_acc, optimized_test_accuracy=acc, optimized_gap=train_acc-acc, cv_f1_macro=float(search.best_score_))
        metrics = {"best_model":name,"selected_by_cv":best_name,"accuracy":acc,"classification_report":classification_report(y_test,pred,labels=list(LEVELS),target_names=list(LEVELS.values()),output_dict=True,zero_division=0),"confusion_matrix":confusion_matrix(y_test,pred,labels=list(LEVELS)).tolist(),"labels":list(LEVELS.values()),"train_size":len(tr),"test_size":len(te),"comparison":comp,"best_params":search.best_params_,"split_method":"StratifiedGroupKFold","group_overlap":0}
        return {"model":model,"metrics":metrics,"data_hash":data_hash}
    # Lưu mô hình Decision Tree để trực quan hóa cây.
    joblib.dump(bundle("Decision Tree"), MODEL_FILE)
    final = bundle(best_name)
    joblib.dump(final, BASE / "best_model.joblib")
    pd.DataFrame.from_dict(comparison,orient="index").rename_axis("model").to_csv(BASE / "model_comparison.csv",encoding="utf-8-sig")
    print(f"Train/Test: {len(tr)}/{len(te)}; nhóm trùng giữa hai tập: 0")
    print(f"Mô hình tốt nhất theo CV: {best_name}")
    print(f"Accuracy: {final['metrics']['accuracy']:.2%}")
    print(f"F1-Macro: {final['metrics']['classification_report']['macro avg']['f1-score']:.2%}")
    print("Đã lưu decision_tree_encoded.joblib, best_model.joblib, model_comparison.csv")

if __name__ == "__main__":
    main()