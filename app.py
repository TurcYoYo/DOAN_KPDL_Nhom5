import time
import pandas as pd
import streamlit as st
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

# ─── CẤU HÌNH TRANG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Gợi Ý Món Ăn Việt Nam",
    page_icon="🍜",
    layout="wide",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .stMultiSelect [data-baseweb="tag"] { background-color: #1D9E75 !important; }
    div[data-testid="metric-container"] { background: #f7f5f0; border-radius: 10px; padding: 0.5rem 1rem; }
    .suggest-chip { display:inline-block; background:#E1F5EE; color:#085041; border:1px solid #9FE1CB;
        padding:5px 13px; border-radius:99px; font-size:14px; font-weight:500; margin:3px; }
    .recipe-card { background:#f7f5f0; border-radius:8px; padding:8px 14px; margin:4px 0; font-size:14px; }
</style>
""", unsafe_allow_html=True)

st.title("🍜 Gợi Ý Nguyên Liệu Món Ăn Việt Nam")
st.caption("Khai phá luật kết hợp từ 263 công thức · So sánh Apriori & FP-Growth")

# ─── 1. TẢI DỮ LIỆU ────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("dataset_vietnamesefood.csv")
    transactions = df["ingredients"].apply(lambda x: [i.strip() for i in x.split("|")]).tolist()
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df_enc = pd.DataFrame(te_ary, columns=te.columns_)
    all_ingredients = sorted(te.columns_, key=lambda x: x.lower())
    return df, df_enc, all_ingredients

df_recipes, df_enc, all_ingredients = load_data()

# ─── 2. SIDEBAR: THUẬT TOÁN & THAM SỐ ─────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Cấu hình thuật toán")

    algorithm = st.selectbox(
        "Chọn thuật toán:",
        ["FP-Growth (Khuyến nghị)", "Apriori"],
        help="FP-Growth nhanh hơn do dùng cấu trúc FP-Tree, không sinh tập ứng viên.",
    )

    min_support = st.slider(
        "Min Support (Độ hỗ trợ tối thiểu)",
        min_value=0.01, max_value=0.20, value=0.05, step=0.01,
        help="Tỷ lệ công thức chứa tập nguyên liệu này"
    )
    min_confidence = st.slider(
        "Min Confidence (Độ tin cậy tối thiểu)",
        min_value=0.10, max_value=1.00, value=0.40, step=0.05,
        help="Xác suất xuất hiện consequent khi đã có antecedent"
    )
    min_lift = st.slider(
        "Min Lift",
        min_value=1.0, max_value=5.0, value=1.0, step=0.5,
        help="Lift > 1: quan hệ có ý nghĩa thực tế"
    )

    st.markdown("---")
    st.markdown("**📂 Dữ liệu**")
    st.info(f"{len(df_recipes)} công thức · {len(all_ingredients)} nguyên liệu")

# ─── 3. KHAI PHÁ LUẬT ──────────────────────────────────────────────────────────
@st.cache_data
def get_rules(algo: str, supp: float, conf: float, lift: float):
    t0 = time.time()
    if "FP-Growth" in algo:
        freq = fpgrowth(df_enc, min_support=supp, use_colnames=True)
    else:
        freq = apriori(df_enc, min_support=supp, use_colnames=True)
    ms = round((time.time() - t0) * 1000)

    if freq.empty:
        return pd.DataFrame(), ms, 0

    rules = association_rules(freq, metric="confidence", min_threshold=conf)
    rules = rules[rules["lift"] >= lift]
    rules = rules.sort_values(["confidence", "lift"], ascending=False).reset_index(drop=True)
    return rules, ms, len(freq)

rules, run_ms, n_itemsets = get_rules(algorithm, min_support, min_confidence, min_lift)

# Hiển thị metric ở sidebar
with st.sidebar:
    st.markdown("**📊 Kết quả khai phá**")
    col1, col2 = st.columns(2)
    col1.metric("Số luật", len(rules))
    col2.metric("Thời gian", f"{run_ms}ms")
    if n_itemsets:
        st.caption(f"{n_itemsets} tập phổ biến tìm được")

# ─── 4. TABS CHÍNH ─────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "🛒 Gợi ý nguyên liệu",
    "⚡ So sánh thuật toán",
    "📋 Tất cả luật kết hợp",
])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — GỢI Ý NGUYÊN LIỆU
# ════════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Bạn đang có nguyên liệu gì?")

    user_input = st.multiselect(
        "Chọn nguyên liệu bạn đang có:",
        options=all_ingredients,
        placeholder="Gõ để tìm kiếm... (vd: tôm, tỏi, nước mắm)",
    )

    if st.button("🔍 Tìm gợi ý", type="primary", use_container_width=True):
        if not user_input:
            st.warning("Vui lòng chọn ít nhất 1 nguyên liệu!")
        elif rules.empty:
            st.info("Không có luật nào với tham số hiện tại. Thử giảm Min Support hoặc Min Confidence.")
        else:
            user_set = frozenset(user_input)

            # Lọc luật: antecedent nằm trong set nguyên liệu người dùng
            matched = rules[rules["antecedents"].apply(lambda x: x.issubset(user_set))]

            # Tổng hợp gợi ý
            suggest_map = {}
            for _, row in matched.iterrows():
                for item in row["consequents"]:
                    if item not in user_set:
                        if item not in suggest_map or row["confidence"] > suggest_map[item]["conf"]:
                            suggest_map[item] = {"conf": row["confidence"], "lift": row["lift"]}

            suggestions = sorted(suggest_map.items(), key=lambda x: -x[1]["conf"])

            if not suggestions:
                st.info("Chưa tìm thấy gợi ý phù hợp. Thử giảm Min Support / Confidence.")
            else:
                # ── Hiển thị gợi ý ─────────────────────────────────────────
                st.markdown("### 💡 Nguyên liệu gợi ý thêm:")
                chips_html = ""
                for ing, info in suggestions:
                    chips_html += f'<span class="suggest-chip">+ {ing} &nbsp;<small style="opacity:.65">{info["conf"]*100:.0f}%</small></span>'
                st.markdown(chips_html, unsafe_allow_html=True)
                st.markdown("")

                # ── Món ăn phù hợp ─────────────────────────────────────────
                matched_recipes = []
                for _, row in df_recipes.iterrows():
                    recipe_ing = set(i.strip() for i in row["ingredients"].split("|"))
                    common = user_set & recipe_ing
                    if common:
                        pct = round(len(common) / len(recipe_ing) * 100)
                        matched_recipes.append((row["recipe"], len(common), len(recipe_ing), pct))
                matched_recipes.sort(key=lambda x: -x[1])

                if matched_recipes:
                    st.markdown("### 🍽️ Món ăn phù hợp:")
                    cols = st.columns(3)
                    for i, (name, common, total, pct) in enumerate(matched_recipes[:9]):
                        with cols[i % 3]:
                            st.markdown(
                                f'<div class="recipe-card"><b>{name}</b><br>'
                                f'<span style="color:#888;font-size:12px">{pct}% khớp ({common}/{total} nguyên liệu)</span></div>',
                                unsafe_allow_html=True,
                            )
                    st.markdown("")

                # ── Bảng luật chi tiết ─────────────────────────────────────
                st.markdown("### 📋 Chi tiết luật kết hợp áp dụng:")
                if not matched.empty:
                    display = matched[["antecedents", "consequents", "support", "confidence", "lift"]].copy()
                    display["antecedents"] = display["antecedents"].apply(lambda x: ", ".join(sorted(x)))
                    display["consequents"] = display["consequents"].apply(lambda x: ", ".join(sorted(x)))
                    display["support"] = display["support"].apply(lambda x: f"{x*100:.1f}%")
                    display["confidence"] = display["confidence"].apply(lambda x: f"{x*100:.0f}%")
                    display["lift"] = display["lift"].apply(lambda x: f"{x:.2f}")
                    display.columns = ["Antecedent (Nếu có)", "Consequent (Thì cần)", "Support", "Confidence", "Lift"]
                    st.dataframe(display.reset_index(drop=True), use_container_width=True)
                else:
                    st.info("Không có luật trực tiếp nào khớp.")

# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — SO SÁNH THUẬT TOÁN
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("So sánh hiệu suất Apriori vs FP-Growth")
    st.caption("Dùng cùng bộ tham số đang chọn ở sidebar")

    if st.button("▶️ Chạy so sánh", type="primary", use_container_width=True):
        with st.spinner("Đang chạy cả 2 thuật toán..."):
            # FP-Growth
            t0 = time.time()
            freq_fp = fpgrowth(df_enc, min_support=min_support, use_colnames=True)
            fp_ms = round((time.time() - t0) * 1000)
            rules_fp = pd.DataFrame()
            if not freq_fp.empty:
                rules_fp = association_rules(freq_fp, metric="confidence", min_threshold=min_confidence)
                rules_fp = rules_fp[rules_fp["lift"] >= min_lift]

            # Apriori
            t0 = time.time()
            freq_ap = apriori(df_enc, min_support=min_support, use_colnames=True)
            ap_ms = round((time.time() - t0) * 1000)
            rules_ap = pd.DataFrame()
            if not freq_ap.empty:
                rules_ap = association_rules(freq_ap, metric="confidence", min_threshold=min_confidence)
                rules_ap = rules_ap[rules_ap["lift"] >= min_lift]

        # ── Bảng so sánh ───────────────────────────────────────────────────
        col_fp, col_ap = st.columns(2)

        with col_fp:
            st.markdown("#### 🟢 FP-Growth")
            fp_win = "✅ Nhanh hơn" if fp_ms <= ap_ms else ""
            st.metric("Thời gian chạy", f"{fp_ms} ms", delta=fp_win if fp_win else None)
            st.metric("Số luật tìm được", len(rules_fp))
            st.metric("Số tập phổ biến", len(freq_fp))
            st.markdown("""
| Đặc điểm | Giá trị |
|---|---|
| Cấu trúc dữ liệu | FP-Tree |
| Duyệt CSDL | 2 lần |
| Sinh tập ứng viên | ❌ Không |
| Phù hợp | Dữ liệu lớn, thưa |
""")

        with col_ap:
            st.markdown("#### 🔵 Apriori")
            ap_win = "✅ Nhanh hơn" if ap_ms < fp_ms else ""
            st.metric("Thời gian chạy", f"{ap_ms} ms", delta=ap_win if ap_win else None)
            st.metric("Số luật tìm được", len(rules_ap))
            st.metric("Số tập phổ biến", len(freq_ap))
            st.markdown("""
| Đặc điểm | Giá trị |
|---|---|
| Cấu trúc dữ liệu | Candidate list |
| Duyệt CSDL | Nhiều lần |
| Sinh tập ứng viên | ✅ Có |
| Phù hợp | Dữ liệu nhỏ, đơn giản |
""")

        st.info(
            "**Nhận xét:** FP-Growth xây dựng cấu trúc cây FP-Tree, chỉ cần duyệt CSDL 2 lần "
            "và không sinh tập ứng viên — nên nhanh hơn đáng kể với dữ liệu lớn. "
            "Apriori đơn giản hơn về cài đặt nhưng phải duyệt lại dữ liệu nhiều lần khi k tăng. "
            "Cả hai thuật toán cho cùng kết quả luật kết hợp."
        )

        # ── Biểu đồ thời gian ───────────────────────────────────────────────
        import altair as alt
        chart_data = pd.DataFrame({
            "Thuật toán": ["FP-Growth", "Apriori"],
            "Thời gian (ms)": [fp_ms, ap_ms],
        })
        chart = (
            alt.Chart(chart_data)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("Thuật toán", axis=alt.Axis(labelFontSize=13)),
                y=alt.Y("Thời gian (ms)", axis=alt.Axis(labelFontSize=12)),
                color=alt.Color(
                    "Thuật toán",
                    scale=alt.Scale(
                        domain=["FP-Growth", "Apriori"],
                        range=["#1D9E75", "#185FA5"],
                    ),
                    legend=None,
                ),
                tooltip=["Thuật toán", "Thời gian (ms)"],
            )
            .properties(title="Thời gian chạy (ms)", height=260)
        )
        st.altair_chart(chart, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — TẤT CẢ LUẬT
# ════════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Tất cả luật kết hợp tìm được")

    if rules.empty:
        st.info("Không có luật nào. Thử giảm Min Support hoặc Min Confidence ở sidebar.")
    else:
        st.caption(f"Tổng {len(rules)} luật — hiển thị toàn bộ, sắp xếp theo Confidence giảm dần")

        # Thanh lọc nhanh
        filter_ing = st.text_input("🔍 Lọc theo nguyên liệu:", placeholder="Nhập tên nguyên liệu để lọc...")

        display_all = rules[["antecedents", "consequents", "support", "confidence", "lift"]].copy()
        display_all["antecedents"] = display_all["antecedents"].apply(lambda x: ", ".join(sorted(x)))
        display_all["consequents"] = display_all["consequents"].apply(lambda x: ", ".join(sorted(x)))
        display_all["support"] = display_all["support"].apply(lambda x: f"{x*100:.1f}%")
        display_all["confidence"] = display_all["confidence"].apply(lambda x: f"{x*100:.0f}%")
        display_all["lift"] = display_all["lift"].apply(lambda x: f"{x:.2f}")
        display_all.columns = ["Antecedent (Nếu có)", "Consequent (Thì cần)", "Support", "Confidence", "Lift"]
        display_all.index = range(1, len(display_all) + 1)

        if filter_ing.strip():
            mask = (
                display_all["Antecedent (Nếu có)"].str.contains(filter_ing, case=False, na=False)
                | display_all["Consequent (Thì cần)"].str.contains(filter_ing, case=False, na=False)
            )
            display_all = display_all[mask]
            st.caption(f"Kết quả lọc: {len(display_all)} luật")

        st.dataframe(display_all, use_container_width=True, height=500)