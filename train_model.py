from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data' / 'du_lieu_khao_sat.csv'
FEATURES = ['Tuổi','Giới tính','Năm học hiện tại','Thời gian học trung bình mỗi ngày','Thời gian rảnh trung bình mỗi tuần','Tham gia CLB','Khuyến khích bạn bè','Hỗ trợ nhà trường','Mức độ quan tâm']
TARGET = 'Số hoạt động trong 3 tháng'
NUM = ['Tuổi','Thời gian học trung bình mỗi ngày','Thời gian rảnh trung bình mỗi tuần','Khuyến khích bạn bè','Hỗ trợ nhà trường','Mức độ quan tâm']
CAT = ['Giới tính','Năm học hiện tại','Tham gia CLB']

def nhan(n):
    if n <= 2: return 'Thấp'
    if n <= 5: return 'Trung bình'
    return 'Cao'

def main():
    if not DATA.exists():
        raise SystemExit('Chưa có du_lieu_khao_sat.csv. Xuất Google Form ra CSV và đổi tên cột theo README.md.')
    df = pd.read_csv(DATA, encoding='utf-8-sig')
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing: raise SystemExit(f'Thiếu cột: {missing}')
    df = df[FEATURES + [TARGET]].copy()
    for c in NUM + [TARGET]: df[c] = pd.to_numeric(df[c], errors='coerce')
    for c in CAT: df[c] = df[c].astype('string').str.strip().replace('', pd.NA)
    df = df.dropna(subset=[TARGET])
    df = df[(df[TARGET] >= 0) & (df[TARGET] % 1 == 0)]
    df = df[df['Tuổi'].between(15, 80) | df['Tuổi'].isna()]
    df = df[(df['Thời gian học trung bình mỗi ngày'].between(0, 24)) | df['Thời gian học trung bình mỗi ngày'].isna()]
    df = df[(df['Thời gian rảnh trung bình mỗi tuần'].between(0, 168)) | df['Thời gian rảnh trung bình mỗi tuần'].isna()]
    for c in ['Khuyến khích bạn bè','Hỗ trợ nhà trường','Mức độ quan tâm']:
        df = df[df[c].between(1, 5) | df[c].isna()]
    df['Mức độ tham gia'] = df[TARGET].apply(nhan)
    if len(df) < 15 or df['Mức độ tham gia'].nunique() < 2:
        raise SystemExit('Cần tối thiểu 15 phiếu hợp lệ và ít nhất 2 nhóm nhãn để chạy bản mẫu; nên thu thập nhiều hơn, đủ cả 3 nhóm.')
    counts = df['Mức độ tham gia'].value_counts()
    print("\n===== PHÂN BỐ NHÃN DỮ LIỆU =====")

    print(counts)

    print("\nTỷ lệ phần trăm:")
    print(
        (counts / len(df) * 100).round(2)
    )
    stratify = df['Mức độ tham gia'] if counts.min() >= 2 and int(len(df)*0.2) >= len(counts) else None
    X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df['Mức độ tham gia'], test_size=.2, random_state=42, stratify=stratify)
    # Mô hình đối chứng: luôn dự đoán nhóm phổ biến nhất trong tập huấn luyện.
    dummy = DummyClassifier(strategy='most_frequent')
    dummy.fit(X_train, y_train)
    dummy_train_pred = dummy.predict(X_train)
    dummy_test_pred = dummy.predict(X_test)

    def evaluate_predictions(train_predictions, test_predictions):
        train_acc = float(accuracy_score(y_train, train_predictions))
        test_acc = float(accuracy_score(y_test, test_predictions))
        return {
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'accuracy_gap': train_acc - test_acc,
            'test_f1_macro': float(f1_score(y_test, test_predictions, average='macro', zero_division=0)),
        }

    dummy_metrics = evaluate_predictions(dummy_train_pred, dummy_test_pred)
    print("\n===== MÔ HÌNH ĐỐI CHỨNG =====")
    print(f"Accuracy Dummy: {dummy_metrics['test_accuracy']:.2%}")
    print(f"F1 Macro Dummy: {dummy_metrics['test_f1_macro']:.2%}")

    prep = ColumnTransformer([
        ('num', Pipeline([('impute',SimpleImputer(strategy='median'))]), NUM),
        ('cat', Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]), CAT)
    ])
    
    # Decision Tree gốc, cùng cách chia dữ liệu để so sánh công bằng.
    baseline_model = Pipeline([
        ('prep', prep),
        ('tree', DecisionTreeClassifier(max_depth=5, min_samples_leaf=3, random_state=42))
    ])
    baseline_model.fit(X_train, y_train)
    baseline_metrics = evaluate_predictions(
        baseline_model.predict(X_train), baseline_model.predict(X_test)
    )

    # ==========================================
    # TỐI ƯU DECISION TREE BẰNG GRID SEARCH
    # ==========================================

    model = Pipeline([
        ('prep', prep),
        ('tree', DecisionTreeClassifier(random_state=42))
    ])

    # Các tham số cần thử nghiệm
    param_grid = {
        'tree__max_depth': [2, 3, 4, 5, 7, 10],
        'tree__min_samples_split': [2, 5, 10, 20],
        'tree__min_samples_leaf': [2, 3, 5, 10, 20],
        'tree__criterion': ['gini', 'entropy']
    }

    # Kiểm định chéo phân tầng
    min_class_count = y_train.value_counts().min()

    if min_class_count < 2:
        raise SystemExit(
            "Mỗi nhóm cần ít nhất 2 mẫu trong tập huấn luyện "
            "để chạy kiểm định chéo phân tầng."
        )

    n_splits = min(5, int(min_class_count))

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )

    # Tìm tham số tốt nhất
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,
        scoring='f1_macro',
        n_jobs=-1,
        refit=True
    )

    print("\nĐang tối ưu Decision Tree...")
    grid_search.fit(X_train, y_train)

    # Lấy mô hình tốt nhất
    model = grid_search.best_estimator_

    print("\n===== KẾT QUẢ TỐI ƯU =====")
    print("Tham số tốt nhất:", grid_search.best_params_)
    print(
        "F1 Macro kiểm định chéo:",
        f"{grid_search.best_score_:.2%}"
    )

    # Kiểm tra lại trên hai tập
    train_pred = model.predict(X_train)
    pred = model.predict(X_test)

    train_accuracy = accuracy_score(y_train, train_pred)
    test_accuracy = accuracy_score(y_test, pred)
    gap = train_accuracy - test_accuracy

    print("\n===== KIỂM TRA OVERFITTING =====")
    print(f"Accuracy huấn luyện: {train_accuracy:.2%}")
    print(f"Accuracy kiểm tra:   {test_accuracy:.2%}")
    print(f"Chênh lệch:         {gap:.2%}")

    if gap > 0.15:
        print("Cảnh báo: Mô hình có dấu hiệu quá khớp.")
    else:
        print("Chưa phát hiện chênh lệch lớn giữa hai tập.")

    optimized_metrics = evaluate_predictions(train_pred, pred)
    print("\n===== SO SÁNH CÁC MÔ HÌNH (TẬP KIỂM TRA) =====")
    for name, result in [
        ('DummyClassifier', dummy_metrics),
        ('Decision Tree ban đầu', baseline_metrics),
        ('Decision Tree tối ưu', optimized_metrics),
    ]:
        print(f"{name}: Accuracy {result['test_accuracy']:.2%} | F1 Macro {result['test_f1_macro']:.2%}")

    labels = ['Thấp','Trung bình','Cao']
    report = {'accuracy':float(accuracy_score(y_test,pred)), 'classification_report':classification_report(y_test,pred,labels=labels,zero_division=0,output_dict=True), 'confusion_matrix':confusion_matrix(y_test,pred,labels=labels).tolist(), 'labels':labels, 'train_size':len(X_train), 'test_size':len(X_test), 'label_counts':{str(k):int(v) for k,v in counts.items()}}
    report['model_comparison'] = {
        'dummy': dummy_metrics,
        'baseline': baseline_metrics,
        'optimized': optimized_metrics,
    }
    report['optimization'] = {
        'best_params': grid_search.best_params_,
        'cv_f1_macro': float(grid_search.best_score_),
        'cv_folds': n_splits,
        'scoring': 'f1_macro',
    }
    report['data_source_note'] = 'Kiểm tra nguồn dữ liệu: dữ liệu giả lập chỉ phù hợp minh họa, không chứng minh hiệu quả thực tế.'
    joblib.dump(model,BASE/'decision_tree.joblib')
    (BASE/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    df.to_csv(
        BASE / 'data' / 'du_lieu_da_xu_ly.csv',
        index=False,
        encoding='utf-8-sig'
    )
    print('Đã huấn luyện và lưu mô hình. Accuracy kiểm tra:',round(report['accuracy'],3))

if __name__ == '__main__': main()
