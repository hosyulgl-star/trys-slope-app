import hmac
import io
import json
import math
import os
import re
import warnings
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.font_manager as fm

warnings.filterwarnings("ignore", category=UserWarning)

APP_VERSION = "v6"


# ==========================================
# 0. パスワード認証（st.secrets 利用）
# ==========================================
def require_password() -> None:
    expected = st.secrets.get("APP_PASSWORD", "")
    if not expected:
        return

    if st.session_state.get("slope_auth_ok"):
        return

    st.subheader("高耐荷重スロープ 算出・簡易図面自動生成 ログイン")
    with st.form("slope_login_form", clear_on_submit=False):
        entered = st.text_input("パスワード", type="password")
        submitted = st.form_submit_button("ログイン")

    if submitted:
        if hmac.compare_digest(entered, str(expected)):
            st.session_state["slope_auth_ok"] = True
            st.rerun()
        else:
            st.error("パスワードが違います。")

    st.stop()


# ==========================================
# 1. 日本語フォント自動設定・商品マスタ定義
# ==========================================
def setup_japanese_font():
    candidates = [
        "Meiryo", "Yu Gothic", "MS Gothic",            # Windows
        "Hiragino Sans", "Hiragino Kaku Gothic ProN",   # Mac
        "Noto Sans CJK JP", "IPAexGothic", "IPAGothic"  # Linux / Streamlit Cloud
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for font in candidates:
        if font in available:
            plt.rcParams["font.family"] = font
            return font
    return None


setup_japanese_font()

# 単体重量マスター (kg)
UNIT_WEIGHTS = {
    "OH-100型": 30.0,
    "OH-150型": 23.0,
    "OH-200型": 26.5,
    "OH-250型": 29.0,
    "OH-300型": 34.5,
    "OH-350型": 78.0,
    "OH-400型": 88.0,
    "OH-450型": 98.0,
    "OH-500型": 108.0,
}

# ジョイント金具 単体重量 (kg/本)
JOINT_UNIT_WEIGHT = 0.4

# Access T_商品マスタ 対応表
ACCESS_PRODUCT_MASTER = {
    "OH-100型": {"品名ID": 6, "品名": "床段ｶﾞｰﾄﾞ", "商品ID": 18806, "規格寸法": "OH-100"},
    "OH-150型": {"品名ID": 7, "品名": "床段ｶﾞｰﾄﾞ補足用", "商品ID": 18807, "規格寸法": "OH-150"},
    "OH-200型": {"品名ID": 7, "品名": "床段ｶﾞｰﾄﾞ補足用", "商品ID": 18808, "規格寸法": "OH-200"},
    "OH-250型": {"品名ID": 7, "品名": "床段ｶﾞｰﾄﾞ補足用", "商品ID": 18809, "規格寸法": "OH-250"},
    "OH-300型": {"品名ID": 7, "品名": "床段ｶﾞｰﾄﾞ補足用", "商品ID": 18810, "規格寸法": "OH-300"},
    "OH-350型": {"品名ID": 7, "品名": "床段ｶﾞｰﾄﾞ補足用", "商品ID": 18811, "規格寸法": "OH-350"},
    "OH-400型": {"品名ID": 7, "品名": "床段ｶﾞｰﾄﾞ補足用", "商品ID": 18812, "規格寸法": "OH-400"},
    "OH-450型": {"品名ID": 7, "品名": "床段ｶﾞｰﾄﾞ補足用", "商品ID": 18813, "規格寸法": "OH-450"},
    "OH-500型": {"品名ID": 7, "品名": "床段ｶﾞｰﾄﾞ補足用", "商品ID": 18814, "規格寸法": "OH-500"},
    "ジョイント金具": {"品名ID": 3, "品名": "ｼﾞｮｲﾝﾄ金具", "商品ID": 18831, "規格寸法": "OH連結用"},
}


# 各型番の進行方向長さ (mm)
# OH-100型: 700mm、OH-150型〜OH-500型: 380mm
def get_stage_length_mm(model_name: str) -> float:
    m = re.search(r"(\d+)", str(model_name))
    if m and int(m.group(1)) == 100:
        return 700.0
    return 380.0


def get_stage_height_mm(model_name: str) -> float:
    m = re.search(r"(\d+)", str(model_name))
    return float(int(m.group(1))) if m else 100.0


def get_model_col_span(model_name: str) -> int:
    """各型番の巾方向占有列数（1列=450mm）。OH-100〜300型は1列、OH-350〜500型は2列。"""
    return 2 if get_stage_height_mm(model_name) >= 350.0 else 1


# ==========================================
# 2. マスターデータ読み込み・算出ロジック
# ==========================================
def find_master_json(base_dir: str) -> str | None:
    """スクリプトと同じフォルダ、親フォルダ、slope_app配下から master_data.json を検索する。"""
    parent_dir = os.path.dirname(base_dir)
    candidates = [
        os.path.join(base_dir, "master_data.json"),
        os.path.join(parent_dir, "master_data.json"),
        os.path.join(parent_dir, "slope_app", "master_data.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


@st.cache_data
def load_master_data(json_path: str) -> pd.DataFrame:
    with open(json_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    normalized = []
    for rec in records:
        normalized.append({
            "cols": int(rec["cols"]),
            "width": int(rec["width"]),
            "height": int(rec["height"]),
            "end_model": str(rec["end_model"]),
            "joints": int(rec["joints"]),
            "weight": float(rec["weight"]),
            "items": [(str(m), int(q)) for m, q in rec["items"]],
        })
    return pd.DataFrame(normalized)


def _get_base_row_for_height(df: pd.DataFrame, width_mm: int, height_mm: int):
    same_h = df[df["height"] == height_mm]
    if same_h.empty:
        available_h = sorted(df["height"].unique())
        closest_h = min(available_h, key=lambda x: abs(x - height_mm))
        same_h = df[df["height"] == closest_h]

    target_cols = max(1, round(width_mm / 450))
    best_idx = (same_h["cols"] - target_cols).abs().argsort().iloc[0]
    return same_h.iloc[best_idx]


def calculate_slope(df: pd.DataFrame, width_mm: int, height_mm: int, locations: int) -> dict:
    exact = df[(df["width"] == width_mm) & (df["height"] == height_mm)]
    if not exact.empty:
        row = exact.iloc[0]
        cols = int(row["cols"])
        scaled_items = list(row["items"])
        joints_per_loc = int(row["joints"])
        end_model = str(row["end_model"])
    else:
        ref_row = _get_base_row_for_height(df, width_mm, height_mm)
        cols = max(1, round(width_mm / 450))
        scaled_items = []
        for model, _ in ref_row["items"]:
            col_span = get_model_col_span(model)
            qty = max(1, cols // col_span)
            scaled_items.append((model, qty))

        stages = len(scaled_items)
        inter_stage_joints = 2 * cols * max(0, stages - 1)
        intra_stage_joints = sum(max(0, qty - 1) for _, qty in scaled_items)
        joints_per_loc = inter_stage_joints + intra_stage_joints
        end_model = str(ref_row["end_model"])

    items_detail = []
    body_weight_per_loc = 0.0
    for model, qty in scaled_items:
        total_qty = qty * locations
        unit_w = UNIT_WEIGHTS.get(model, 0.0)
        body_weight_per_loc += qty * unit_w
        items_detail.append({
            "型番": model,
            "1箇所台数": qty,
            "箇所数": locations,
            "合計台数": total_qty,
            "単体重量(kg)": unit_w,
            "小計重量(kg)": round(total_qty * unit_w, 1),
        })

    body_weight_per_loc = round(body_weight_per_loc, 1)
    total_joints = joints_per_loc * locations
    joint_weight_per_loc = round(joints_per_loc * JOINT_UNIT_WEIGHT, 1)
    joint_total_weight = round(total_joints * JOINT_UNIT_WEIGHT, 1)

    detail_rows = list(items_detail) + [{
        "型番": "ジョイント金具",
        "1箇所台数": joints_per_loc,
        "箇所数": locations,
        "合計台数": total_joints,
        "単体重量(kg)": JOINT_UNIT_WEIGHT,
        "小計重量(kg)": joint_total_weight,
    }]

    weight_per_loc = round(body_weight_per_loc + joint_weight_per_loc, 1)
    total_weight = round(body_weight_per_loc * locations + joint_total_weight, 1)

    return {
        "cols": cols,
        "width": width_mm,
        "height": height_mm,
        "locations": locations,
        "start_model": "OH-100型",
        "end_model": end_model,
        "joints_per_loc": joints_per_loc,
        "total_joints": total_joints,
        "joint_weight_per_loc": joint_weight_per_loc,
        "joint_total_weight": joint_total_weight,
        "weight_per_loc": weight_per_loc,
        "total_weight": total_weight,
        "raw_items": scaled_items,
        "items_df": pd.DataFrame(items_detail),
        "detail_df": pd.DataFrame(detail_rows),
    }


# ==========================================
# 2.5. Access 見積書取込用 CSV 生成（10列・UTF-8 BOM付）
# ==========================================
def build_access_estimate_df(
    calc: dict,
    customer_name: str,
    branch_name: str,
    site_name: str,
    joint_item_category: str = "買戻し",
) -> pd.DataFrame:
    rows = []
    cust = customer_name.strip()
    branch = branch_name.strip()
    site = site_name.strip()

    # スロープ本体：型番ごとに「賃貸料」「基本料」の2行を出力
    for _, r in calc["items_df"].iterrows():
        model = str(r["型番"])
        qty = int(r["合計台数"])
        if qty <= 0:
            continue
        master = ACCESS_PRODUCT_MASTER.get(
            model,
            {"品名ID": "", "品名": model, "商品ID": "", "規格寸法": model.replace("型", "")},
        )
        for item_cat in ("賃貸料", "基本料"):
            rows.append({
                "顧客名": cust,
                "支店名": branch,
                "作業所名": site,
                "項目名": item_cat,
                "品名ID": master["品名ID"],
                "品名": master["品名"],
                "商品ID": master["商品ID"],
                "規格寸法": master["規格寸法"],
                "単位": "",
                "数量": qty,
            })

    # ジョイント金具
    total_joints = int(calc["total_joints"])
    if total_joints > 0:
        j_master = ACCESS_PRODUCT_MASTER["ジョイント金具"]
        rows.append({
            "顧客名": cust,
            "支店名": branch,
            "作業所名": site,
            "項目名": joint_item_category,
            "品名ID": j_master["品名ID"],
            "品名": j_master["品名"],
            "商品ID": j_master["商品ID"],
            "規格寸法": j_master["規格寸法"],
            "単位": "",
            "数量": total_joints,
        })

    cols = ["顧客名", "支店名", "作業所名", "項目名", "品名ID", "品名", "商品ID", "規格寸法", "単位", "数量"]
    return pd.DataFrame(rows, columns=cols)


def _sanitize_filename_part(text: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", text.strip())
    return cleaned.strip("_")


def build_estimate_csv_filename(
    customer_name: str,
    branch_name: str,
    site_name: str,
    width_mm: int,
    height_mm: int,
    locations: int,
) -> str:
    parts = [
        _sanitize_filename_part(customer_name),
        _sanitize_filename_part(branch_name),
        _sanitize_filename_part(site_name),
    ]
    prefix = "_".join(p for p in parts if p)
    base = f"高耐荷重スロープ_{width_mm}x{height_mm}_{locations}箇所_見積.csv"
    return f"{prefix}_{base}" if prefix else base


# ==========================================
# 3. 簡易図面（平面配置図・側面模式図・明細表）自動描画
# ==========================================
def generate_drawing_figure(calc: dict):
    width_mm = calc["width"]
    height_mm = calc["height"]
    locations = calc["locations"]
    cols = calc["cols"]
    items = calc["raw_items"]
    stages = max(1, len(items))

    stage_specs = []
    curr_x = 0.0
    prev_h = 0.0
    for model_name, qty in items:
        seg_len = get_stage_length_mm(model_name)
        seg_h = get_stage_height_mm(model_name)
        stage_specs.append({
            "model_name": model_name,
            "qty": qty,
            "col_span": get_model_col_span(model_name),
            "x_left": curr_x,
            "x_right": curr_x + seg_len,
            "length_mm": seg_len,
            "h_left": prev_h,
            "h_right": seg_h,
        })
        curr_x += seg_len
        prev_h = seg_h

    total_len_mm = max(curr_x, 700.0)
    max_h_mm = max(prev_h, float(height_mm), 100.0)

    left_pad_x = max(total_len_mm * 0.24, 520.0)
    right_pad_x = max(total_len_mm * 0.16, 360.0)
    common_xlim = (-left_pad_x, total_len_mm + right_pad_x)

    fig_width = 11.69
    plan_w_in = 0.56 * fig_width
    x_span_mm = (total_len_mm + left_pad_x + right_pad_x)
    inches_per_mm = plan_w_in / x_span_mm
    row_h_in = max(0.32, min(450.0 * inches_per_mm, 0.72))
    plan_body_h_in = cols * row_h_in
    plan_dim_pad_in = 0.75
    plan_top_pad_in = 0.12
    plan_h_in = plan_body_h_in + plan_dim_pad_in + plan_top_pad_in

    header_h_in = 1.00
    top_gap_in = 0.62
    gap_h_in = 0.42
    side_h_in = 0.82
    bottom_margin_in = 0.55

    needed_h_in = header_h_in + 0.16 + top_gap_in + plan_h_in + gap_h_in + side_h_in + bottom_margin_in
    fig_height = max(8.27, needed_h_in)
    fig = plt.figure(figsize=(fig_width, fig_height), dpi=150)
    fig.patch.set_facecolor("white")

    header_h = header_h_in / fig_height
    header_bottom = 1.0 - header_h - (0.16 / fig_height)

    ax_header = fig.add_axes([0.05, header_bottom, 0.90, header_h])
    ax_header.axis("off")
    ax_header.text(
        0.0, 0.72,
        f"高耐荷重スロープ 構成図・部材集計表 【 {width_mm} × {height_mm} mm / {locations}箇所 】",
        fontsize=15, fontweight="bold", color="#1a252f"
    )
    summary_txt = (
        f"開始型番: {calc['start_model']}  ｜  終了型番: {calc['end_model']}  ｜  "
        f"ジョイント金具: {calc['total_joints']} 本 ({calc['joints_per_loc']}本×{locations}箇所)  ｜  "
        f"総重量: {calc['total_weight']:,.1f} kg ({calc['weight_per_loc']:,.1f}kg×{locations}箇所)"
    )
    ax_header.text(
        0.0, 0.22, summary_txt, fontsize=10.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#eef4f8", edgecolor="#5c85a6")
    )

    top_limit = header_bottom - (top_gap_in / fig_height)
    plan_h = plan_h_in / fig_height
    plan_bottom = top_limit - plan_h
    gap_h = gap_h_in / fig_height
    side_h = side_h_in / fig_height
    side_bottom = plan_bottom - gap_h - side_h
    bottom_margin = bottom_margin_in / fig_height

    # --- ① 平面配置図 ---
    ax_plan = fig.add_axes([0.07, plan_bottom, 0.56, plan_h])
    ax_plan.set_title("① 平面配置図（パネル配列・ジョイント位置イメージ）", fontsize=11, fontweight="bold", loc="left", pad=24)

    joint_x_half = min(total_len_mm * 0.018, 55.0)
    for s_idx, spec in enumerate(stage_specs):
        model_name = spec["model_name"]
        panels_in_row = max(1, spec["qty"])
        panel_w = spec["col_span"]
        x_left = spec["x_left"]
        seg_len = spec["length_mm"]
        x_right = spec["x_right"]
        x_mid = (x_left + x_right) / 2.0

        color = "#d9e8f5" if panel_w == 1 else "#c2ddf2"
        for p_idx in range(panels_in_row):
            y0 = p_idx * panel_w
            rect = patches.Rectangle(
                (x_left, y0), seg_len, panel_w,
                linewidth=1.2, edgecolor="#2c3e50", facecolor=color
            )
            ax_plan.add_patch(rect)

            lbl = model_name.replace("型", "")
            if cols <= 8 or p_idx == 0 or p_idx == panels_in_row - 1:
                if stages >= 8 and seg_len <= 380.0:
                    fsize = 5.5
                elif cols <= 6:
                    fsize = 7.2
                else:
                    fsize = 6.0
                ax_plan.text(x_mid, y0 + panel_w / 2, lbl, ha="center", va="center", fontsize=fsize, color="#1a252f")

        for p_idx in range(1, panels_in_row):
            y_seam = p_idx * panel_w
            joint_half = min(0.14 * panel_w, 0.15)
            ax_plan.plot(
                [x_mid, x_mid],
                [y_seam - joint_half, y_seam + joint_half],
                color="#e74c3c", linewidth=2.4, solid_capstyle="butt"
            )

        if s_idx < stages - 1:
            for c_idx in range(cols):
                ax_plan.plot([x_right - joint_x_half, x_right + joint_x_half], [c_idx + 0.25, c_idx + 0.25], color="#e74c3c", linewidth=2.2, solid_capstyle="butt")
                ax_plan.plot([x_right - joint_x_half, x_right + joint_x_half], [c_idx + 0.75, c_idx + 0.75], color="#e74c3c", linewidth=2.2, solid_capstyle="butt")

    dim_y_units = plan_dim_pad_in / row_h_in
    top_y_units = plan_top_pad_in / row_h_in
    ax_plan.annotate("", xy=(0.0, -dim_y_units * 0.32), xytext=(total_len_mm, -dim_y_units * 0.32), arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.2))
    ax_plan.text(
        total_len_mm / 2.0, -dim_y_units * 0.72,
        f"スロープ進行方向（全 {stages} 段：{calc['start_model']} ～ {calc['end_model']} ／ 全長 {int(total_len_mm):,} mm）",
        ha="center", va="center", fontsize=9
    )

    w_dim_x = -left_pad_x * 0.22
    ax_plan.annotate("", xy=(w_dim_x, 0), xytext=(w_dim_x, cols), arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.2))
    ax_plan.text(w_dim_x - left_pad_x * 0.12, cols / 2, f"巾 {width_mm} mm\n({cols}列相当)", ha="right", va="center", fontsize=9)

    ax_plan.plot([], [], color="#e74c3c", linewidth=2.5, label=f"ジョイント金具箇所（計 {calc['joints_per_loc']} 本/箇所）")
    ax_plan.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        fontsize=8,
        frameon=True,
        borderaxespad=0.0,
    )

    ax_plan.set_xlim(*common_xlim)
    ax_plan.set_ylim(-dim_y_units, cols + top_y_units)
    ax_plan.axis("off")

    # --- ② 側面模式図 ---
    ax_side = fig.add_axes([0.07, side_bottom, 0.56, side_h])
    ax_side.set_title("② 側面模式図（段差・高さ構成イメージ）", fontsize=10.5, fontweight="bold", loc="left", pad=4)

    for s_idx, spec in enumerate(stage_specs):
        x_left = spec["x_left"]
        x_right = spec["x_right"]
        seg_len = spec["length_mm"]
        y_left = spec["h_left"]
        y_right = spec["h_right"]
        h_val = int(round(y_right))

        poly = patches.Polygon(
            [[x_left, 0.0], [x_right, 0.0], [x_right, y_right], [x_left, y_left]],
            closed=True, facecolor="#dce6f1", edgecolor="#2c3e50", linewidth=1.2
        )
        ax_side.add_patch(poly)

        if s_idx == 0:
            x_lbl = x_left + seg_len * 0.66
            y_lbl = y_right * 0.28
        else:
            x_lbl = (x_left + x_right) / 2.0
            y_lbl = (y_left + y_right) * 0.26

        fsize_side = 6.0 if stages >= 8 else 6.8
        ax_side.text(x_lbl, y_lbl, f"H{h_val}", ha="center", va="center", fontsize=fsize_side, color="#1a252f")

        ax_side.text(
            (x_left + x_right) / 2.0, -max_h_mm * 0.14,
            f"{int(seg_len)}",
            ha="center", va="top", fontsize=6.0, color="#555555"
        )

    dim_x = total_len_mm + right_pad_x * 0.22
    ax_side.annotate("", xy=(dim_x, 0.0), xytext=(dim_x, max_h_mm), arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.2))
    ax_side.text(dim_x + right_pad_x * 0.12, max_h_mm / 2.0, f"高さ\n{height_mm} mm", ha="left", va="center", fontsize=8.5)

    ax_side.plot([-left_pad_x * 0.12, total_len_mm + right_pad_x * 0.38], [0.0, 0.0], color="#555555", linewidth=1.5)

    ax_side.set_xlim(*common_xlim)
    ax_side.set_ylim(-max_h_mm * 0.36, max_h_mm * 1.18)
    ax_side.axis("off")

    # --- ③ 使用製品・数量明細表 ---
    tbl_h = top_limit - bottom_margin
    ax_tbl = fig.add_axes([0.67, bottom_margin, 0.28, tbl_h])
    ax_tbl.axis("off")
    ax_tbl.set_title("③ 使用製品・数量明細", fontsize=11, fontweight="bold", loc="left", pad=10)

    table_data = [["型番", "1箇所台数", f"合計({locations}箇所)", "小計重量(kg)"]]
    for _, r in calc["items_df"].iterrows():
        table_data.append([
            r["型番"],
            f"{r['1箇所台数']} 台",
            f"{r['合計台数']} 台",
            f"{r['小計重量(kg)']:,.1f}",
        ])
    joint_weight_kg = calc.get("joint_total_weight", round(calc["total_joints"] * JOINT_UNIT_WEIGHT, 1))
    table_data.append(["ジョイント金具", f"{calc['joints_per_loc']} 本", f"{calc['total_joints']} 本", f"{joint_weight_kg:,.1f}"])
    table_data.append(["合計", "-", "-", f"{calc['total_weight']:,.1f} kg"])

    tbl = ax_tbl.table(
        cellText=table_data[1:], colLabels=table_data[0],
        loc="upper center", cellLoc="center", colWidths=[0.28, 0.22, 0.25, 0.25]
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.0, 1.55)

    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2c3e50")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        elif row == len(table_data) - 1:
            cell.set_facecolor("#eef4f8")
            cell.get_text().set_weight("bold")
        elif row == len(table_data) - 2:
            cell.set_facecolor("#fdf2e9")
        cell.set_edgecolor("#bdc3c7")

    return fig


def _format_width_option(opt) -> str:
    s = str(opt).strip()
    if "列" in s:
        return s
    m = re.search(r"\d+", s)
    if m:
        w = int(m.group(0))
        cols = max(1, round(w / 450))
        return f"{w}（{cols}列）"
    return s


def _normalize_to_450_multiple(raw_val, fallback: int = 1800):
    if raw_val is None:
        return fallback, None
    s = str(raw_val).strip()
    m = re.match(r"^\s*([0-9０-９]+)", s)
    if not m:
        return fallback, "数値として認識できなかったため、直前の有効な値または既定値を維持しました。"
    try:
        num = int(m.group(1))
    except (ValueError, TypeError):
        return fallback, "数値として認識できなかったため、直前の有効な値または既定値を維持しました。"

    if num < 450:
        snapped = 450
        return snapped, f"巾は450 mm以上の450の倍数が必要なため、{snapped} mm に自動補正しました。"

    remainder = num % 450
    if remainder != 0:
        snapped = int(round(num / 450.0) * 450)
        snapped = max(450, snapped)
        return snapped, f"自由入力は450の倍数が必要なため、{num} mm を {snapped} mm に自動補正しました。"

    return num, None


# ==========================================
# 4. Streamlit 画面レイアウト
# ==========================================
st.set_page_config(page_title=f"高耐荷重スロープ 算出・簡易図面自動生成【{APP_VERSION}】", layout="wide")
require_password()

st.markdown("""
<style>
@media print {
    section[data-testid="stSidebar"], .stButton, .stDownloadButton, header, footer {
        display: none !important;
    }
    .main .block-container {
        padding-top: 0 !important;
        max-width: 100% !important;
    }
}
</style>
""", unsafe_allow_html=True)

st.title(f"高耐荷重スロープ 算出・簡易図面自動生成【{APP_VERSION}】")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MASTER_JSON = find_master_json(BASE_DIR)

if not MASTER_JSON:
    st.error(
        "マスターJSONファイル（master_data.json）が見つかりません。\n"
        "export_master_json.py を実行して master_data.json を生成し、"
        f"以下のフォルダに配置してください:\n{os.path.join(BASE_DIR, 'master_data.json')}"
    )
    st.stop()

df_master = load_master_data(MASTER_JSON)

# --- サイドバー：入力条件 ---
with st.sidebar:
    st.header("条件入力")
    base_widths = sorted(int(w) for w in df_master["width"].unique() if int(w) <= 9900)
    step_widths = list(range(450, 9901, 450))
    combo_widths = sorted(set(base_widths + step_widths))
    if not combo_widths:
        combo_widths = [900, 1800, 9900]

    default_w = 1800 if 1800 in combo_widths else combo_widths[0]
    if "last_valid_width" not in st.session_state:
        st.session_state["last_valid_width"] = default_w

    raw_width_choice = st.selectbox(
        "巾 (mm)",
        combo_widths,
        index=combo_widths.index(default_w) if default_w in combo_widths else 0,
        format_func=_format_width_option,
        accept_new_options=True,
        help="9900 mm までの候補を選択するか、直接 11250 などの数値を入力して Enter を押してください（450の倍数）。"
    )
    st.caption("450の倍数で自由入力可（高さ350mm以上は900mm単位へ自動切り上げ）")

    selected_width, width_notice = _normalize_to_450_multiple(
        raw_width_choice, fallback=int(st.session_state["last_valid_width"])
    )
    st.session_state["last_valid_width"] = selected_width
    if width_notice:
        st.info(width_notice)

    valid_heights = sorted(int(h) for h in df_master["height"].unique())
    selected_height = st.selectbox("高さ (mm)", valid_heights, index=len(valid_heights) - 1)

    effective_width = selected_width
    if selected_height >= 350 and effective_width % 900 != 0:
        effective_width = math.ceil(effective_width / 900) * 900
        st.info(
            f"高さ {selected_height} mm は900 mm（2列）単位の部材を使用するため、"
            f"巾 {selected_width:,} mm（{selected_width // 450}列）を "
            f"{effective_width:,} mm（{effective_width // 450}列）へ切り上げて算出しました。"
        )

    locations = st.number_input("箇所数", min_value=1, max_value=100, value=1, step=1)

    st.divider()
    st.subheader("Access見積CSV連携")
    customer_name = st.text_input("顧客名", value="", placeholder="例：〇〇建設株式会社")
    branch_name = st.text_input("支店名", value="", placeholder="例：東京支店")
    site_name = st.text_input("作業所名", value="", placeholder="例：〇〇ビル新築工事")
    joint_item_category = st.selectbox(
        "ジョイント金具の項目名",
        ["買戻し", "売渡し", "賃貸料"],
        index=0,
    )

    if st.secrets.get("APP_PASSWORD"):
        st.divider()
        if st.button("ログアウト"):
            st.session_state["slope_auth_ok"] = False
            st.rerun()

# --- 算出実行 ---
calc_result = calculate_slope(df_master, effective_width, selected_height, locations)

# --- Access 見積書取込用 CSV 作成 ---
estimate_csv_df = build_access_estimate_df(
    calc_result,
    customer_name=customer_name,
    branch_name=branch_name,
    site_name=site_name,
    joint_item_category=joint_item_category,
)
csv_bytes = estimate_csv_df.to_csv(index=False).encode("utf-8-sig")
csv_filename = build_estimate_csv_filename(
    customer_name=customer_name,
    branch_name=branch_name,
    site_name=site_name,
    width_mm=effective_width,
    height_mm=selected_height,
    locations=locations,
)

# --- サマリー表示 ---
c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
with c1:
    st.caption("開始 ～ 終了型番")
    st.markdown(
        f"<div style='font-size:1.35rem;font-weight:700;line-height:1.3;padding:0.2rem 0;'>"
        f"{calc_result['start_model']} ～ {calc_result['end_model']}</div>",
        unsafe_allow_html=True,
    )
c2.metric("ジョイント金具数", f"{calc_result['total_joints']} 本", f"1箇所あたり {calc_result['joints_per_loc']} 本")
c3.metric("スロープ総重量", f"{calc_result['total_weight']:,.1f} kg", f"1箇所あたり {calc_result['weight_per_loc']:,.1f} kg")
c4.metric("構成列数・段数", f"{calc_result['cols']} 列 × {len(calc_result['raw_items'])} 段")

# --- 図面描画＆PDF・画像・CSV出力 ---
fig = generate_drawing_figure(calc_result)

pdf_buf = io.BytesIO()
fig.savefig(pdf_buf, format="pdf", bbox_inches="tight")
pdf_buf.seek(0)

png_buf = io.BytesIO()
fig.savefig(png_buf, format="png", dpi=200, bbox_inches="tight")
png_buf.seek(0)

col_dl1, col_dl2, col_dl3, _ = st.columns([1, 1, 1.2, 1.8])
with col_dl1:
    st.download_button(
        label="📄 PDFでダウンロード",
        data=pdf_buf,
        file_name=f"高耐荷重スロープ_{effective_width}x{selected_height}_{locations}箇所.pdf",
        mime="application/pdf",
        width="stretch",
    )
with col_dl2:
    st.download_button(
        label="🖼️ PNG画像でダウンロード",
        data=png_buf,
        file_name=f"高耐荷重スロープ_{effective_width}x{selected_height}_{locations}箇所.png",
        mime="image/png",
        width="stretch",
    )
with col_dl3:
    st.download_button(
        label="📥 Access見積CSVをダウンロード",
        data=csv_bytes,
        file_name=csv_filename,
        mime="text/csv",
        width="stretch",
    )

st.pyplot(fig, width="stretch")

with st.expander("使用製品・重量の詳細データテーブルを表示"):
    st.dataframe(calc_result["detail_df"], width="stretch", hide_index=True)

with st.expander("Access見積取込用CSVのプレビューを表示"):
    st.caption(f"ファイル名: `{csv_filename}`（UTF-8 BOM付き・10列）")
    st.dataframe(estimate_csv_df, width="stretch", hide_index=True)