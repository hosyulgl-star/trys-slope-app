import json
import os
import openpyxl

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXCEL_NAME = "高耐荷重スロープ ジョイント数・総重量算出用シートpc.xlsx"
JSON_NAME = "master_data.json"


def find_excel_file(base_dir: str) -> str:
    preferred = os.path.join(base_dir, EXCEL_NAME)
    if os.path.exists(preferred):
        return preferred
    for fname in sorted(os.listdir(base_dir)):
        if not fname.lower().endswith(".xlsx") or fname.startswith("~$"):
            continue
        normalized = fname.replace(" ", " ").replace(" ", "")
        if "高耐荷重スロープ" in normalized and "算出用シート" in normalized:
            return os.path.join(base_dir, fname)
    raise FileNotFoundError(f"マスターExcelが見つかりません: {base_dir}")


def export_to_json():
    excel_path = find_excel_file(BASE_DIR)
    wb = openpyxl.load_workbook(excel_path, data_only=True)
    ws = wb["リスト_高耐荷重"]

    records = []
    for r in range(2, ws.max_row + 1):
        w = ws.cell(r, 2).value
        h = ws.cell(r, 3).value
        if w is None or h is None:
            continue

        items = []
        for idx in range(9):
            m = ws.cell(r, 8 + idx * 2).value
            q = ws.cell(r, 9 + idx * 2).value
            if m and q:
                items.append([str(m), int(q)])

        records.append({
            "cols": int(ws.cell(r, 1).value),
            "width": int(w),
            "height": int(h),
            "end_model": str(ws.cell(r, 5).value),
            "joints": int(ws.cell(r, 6).value),
            "weight": float(ws.cell(r, 7).value),
            "items": items,
        })

    out_path = os.path.join(BASE_DIR, JSON_NAME)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"出力完了: {out_path}（{len(records)} 件）")


if __name__ == "__main__":
    export_to_json()