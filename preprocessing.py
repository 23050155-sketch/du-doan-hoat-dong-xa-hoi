from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent / 'data'
RAW = DATA / 'du_lieu_sinh_vien.csv'
OUTPUT = DATA / 'du_lieu_da_xu_ly.csv'

MAPS = {
    'nam_hoc': ['Năm 1', 'Năm 2', 'Năm 3', 'Năm 4', 'Năm 4 trở lên'],
    'gio_hoc_ngay': ['Dưới 2 giờ/ngày', '2–4 giờ/ngày', 'Trên 4–6 giờ/ngày', 'Trên 6 giờ/ngày'],
    'gio_ranh_tuan': ['Dưới 5 giờ/tuần', '5–10 giờ/tuần', 'Trên 10–15 giờ/tuần', 'Trên 15 giờ/tuần'],
    'anh_huong_ban_be': ['Không ảnh hưởng', 'Ít ảnh hưởng', 'Ảnh hưởng trung bình', 'Ảnh hưởng nhiều', 'Ảnh hưởng rất nhiều'],
    'ho_tro_nha_truong': ['Không hỗ trợ', 'Ít hỗ trợ', 'Hỗ trợ trung bình', 'Hỗ trợ nhiều', 'Hỗ trợ rất nhiều'],
    'muc_quan_tam': ['Không quan tâm', 'Ít quan tâm', 'Quan tâm trung bình', 'Quan tâm nhiều', 'Quan tâm rất nhiều'],
}
NAMES = ['tuoi', 'gioi_tinh', 'nam_hoc', 'gio_hoc_ngay', 'gio_ranh_tuan', 'tham_gia_clb', 'anh_huong_ban_be', 'ho_tro_nha_truong', 'muc_quan_tam', 'so_hoat_dong']

def preprocess(raw):
    df = raw.copy()
    # Nhận diện cột theo số thứ tự câu hỏi, không phụ thuộc vị trí.
    cols = {str(c).strip().split('.')[0]: c for c in df.columns}
    if len(df.columns) != 10 or set(cols) != {str(i) for i in range(1, 11)}:
        raise ValueError('File phải chứa đúng 10 cột câu hỏi đánh số 1–10.')
    df = df[[cols[str(i)] for i in range(1, 11)]]
    df.columns = NAMES
    for c in NAMES:
        if c not in ['tuoi', 'so_hoat_dong']:
            df[c] = df[c].astype('string').str.replace(r'\s+', ' ', regex=True).str.strip()
    for c in ['tuoi', 'so_hoat_dong']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    valid = df['tuoi'].between(15, 80) & df['tuoi'].mod(1).eq(0)
    valid &= df['so_hoat_dong'].ge(0) & df['so_hoat_dong'].mod(1).eq(0)
    valid &= df['gioi_tinh'].isin(['Khác', 'Nam', 'Nữ']) & df['tham_gia_clb'].isin(['Không', 'Có'])
    for c, values in MAPS.items():
        valid &= df[c].isin(values)
    valid = valid.fillna(False)
    invalid = raw.loc[~valid].copy()
    df = df.loc[valid].copy()
    duplicates = int(df.duplicated().sum())
    # Giữ phản hồi giống nhau: chưa có ID để xác định cùng người trả lời.
    for c, values in MAPS.items():
        df[c] = df[c].map({v: i for i, v in enumerate(values, 1)})
    df['tham_gia_clb'] = df['tham_gia_clb'].map({'Không': 0, 'Có': 1})
    for gender in ['Khác', 'Nam', 'Nữ']:
        df[f'gioi_tinh_{gender}'] = df['gioi_tinh'].eq(gender).astype(int)
    df['muc_do_tham_gia'] = df['so_hoat_dong'].map(lambda n: 1 if n <= 2 else 2 if n <= 4 else 3)
    df = df.drop(columns=['gioi_tinh', 'so_hoat_dong']).astype(int)
    return df, invalid, duplicates

def main():
    raw = pd.read_csv(RAW, encoding='utf-8-sig')
    df, invalid, duplicates = preprocess(raw)
    if df.empty:
        raise ValueError('Không có bản ghi hợp lệ.')
    df.to_csv(OUTPUT, index=False, encoding='utf-8-sig')
    invalid.to_csv(DATA / 'data_invalid.csv', index=False, encoding='utf-8-sig')
    print('Dữ liệu ban đầu:', raw.shape)
    print('Dữ liệu sau xử lý:', df.shape)
    print('Bản ghi không hợp lệ:', len(invalid))
    print('Bản ghi giống nhau sau chuẩn hóa (giữ lại):', duplicates)
    print(df['muc_do_tham_gia'].value_counts().sort_index().rename(index={1:'Thấp',2:'Trung bình',3:'Cao'}))
    print('Đã lưu:', OUTPUT)

if __name__ == '__main__':
    main()
