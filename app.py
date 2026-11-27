"""
app.py  -  Streamlit frontend (UI only).
All logic lives in backend.py.   Run with:  streamlit run app.py
"""
import os
import datetime
import streamlit as st

import backend
from backend import ImageDatabase, META_FILTER_OPTIONS, DB_FILE, IMAGE_DIR, BASE_DIR, VECTOR_DIM

SYNC_INCREMENTAL = "追加分だけ更新 (速い)"
SYNC_FULL = "すべて作り直す (時間がかかる)"


# ----------------------------------------------------------------------------
# Backend instance (created once, reused across Streamlit reruns)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="AIモデルを読み込み中... (初回のみ時間がかかります)")
def get_db():
    return ImageDatabase()


def with_progress(fn, *args, **kwargs):
    """Run a backend function and show a Streamlit progress bar for it."""
    bar = st.progress(0.0, text="画像を解析中...")

    def callback(done, total):
        bar.progress(done / total, text=f"画像を解析中... ({done}/{total})")

    try:
        return fn(*args, progress=callback, **kwargs)
    finally:
        bar.empty()


db = get_db()
if not db.initialized:
    with_progress(db.initialize)

# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
st.sidebar.header("設定")

st.sidebar.subheader("検索設定")
top_k = st.sidebar.slider("検索結果の表示件数", 1, 5, 3)
threshold = st.sidebar.slider(
    "絞り込みの厳しさ",
    0.0, 1.0, 0.1,
    help="数字を上げるほど、入力した言葉によく合う画像だけが表示されます。"
         "結果が出ないときは数字を下げてみてください。",
)

st.sidebar.markdown("---")

st.sidebar.subheader("保存状況")
status_box = st.sidebar.container()  # filled in after uploads are handled

st.sidebar.subheader("画像の追加")
uploaded_files = st.sidebar.file_uploader(
    "追加する画像を選択",
    type=[ext.lstrip(".") for ext in backend.VALID_EXTENSIONS],
    accept_multiple_files=True,
)
if uploaded_files:
    saved_count = sum(db.save_uploaded_file(uf.name, uf.getbuffer()) for uf in uploaded_files)
    if saved_count:
        st.sidebar.info(
            f"{saved_count} 件の画像を保存しました。"
            "「画像リストを更新」を押すと検索できるようになります。"
        )

with status_box:
    if db.db_file_exists:
        st.success("保存データあり (次回起動時もそのまま使えます)")
    else:
        st.warning("保存データはまだありません")
    pending = db.count_pending_changes()
    if pending:
        st.warning(f"未反映の変更が {pending} 件あります。「画像リストを更新」を押してください。")

st.sidebar.subheader("更新方法")
sync_mode = st.sidebar.radio(
    "画像リストの更新方法",
    [SYNC_INCREMENTAL, SYNC_FULL],
    help="通常は「追加分だけ更新」で十分です。うまく表示されないときは「すべて作り直す」を選んでください。",
)

if st.sidebar.button("画像リストを更新"):
    mode_key = "incremental" if sync_mode == SYNC_INCREMENTAL else "full"
    with st.spinner("画像リストを更新中..."):
        with_progress(db.update_database, mode_key)
    st.sidebar.success("更新が完了しました。")
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.write(f"登録されている画像: {len(db.image_paths)} 枚")

with st.sidebar.expander("🔧 開発者向け情報"):
    st.write("**プログラムの場所:**")
    st.code(BASE_DIR)
    st.write("**画像フォルダの場所:**")
    st.code(os.path.abspath(IMAGE_DIR))
    st.write("**フォルダ内の全ファイル:**")
    try:
        all_files_raw = os.listdir(IMAGE_DIR)
        if all_files_raw:
            st.code("\n".join(all_files_raw))
        else:
            st.warning("フォルダは空です。")
    except Exception as e:
        st.error(f"フォルダ読み込みエラー: {e}")

# ----------------------------------------------------------------------------
# MAIN UI
# ----------------------------------------------------------------------------
st.title("AI画像管理システム")

if db.image_paths:
    st.metric("登録済みの画像数", f"{len(db.image_paths)} 枚")
else:
    st.info("現在、登録されている画像はありません。左側の「画像リストを更新」を押してください。")


# ----------------------------------------------------------------------------
# Shared result cards (used by the image search tab and the prompt search tab)
# ----------------------------------------------------------------------------
def render_results(results, key_prefix):
    cols = st.columns(len(results))
    for i, r in enumerate(results):
        md, meta = r["meta"], r["file_meta"]
        with cols[i]:
            st.image(r["path"], caption=f"{i + 1}位 | 一致度: {r['score']:.2f}",
                     use_container_width=True)
            if md["has_meta"]:
                st.success(f"✅ メタデータあり ({md['source']})")
            else:
                st.warning("⚠️ メタデータなし")

            # Why this image was found
            reasons = []
            if r.get("img_score") is not None:
                reasons.append(f"画像の内容 {r['img_score']:.2f}")
            if r.get("prompt_score") is not None:
                reasons.append(f"プロンプトの意味 {r['prompt_score']:.2f}")
            if r.get("matched"):
                reasons.append("プロンプトに含まれる言葉: " + " / ".join(r["matched"]))
            if reasons:
                st.caption(" ・ ".join(reasons))

            if r.get("prompt"):
                with st.expander("プロンプトを見る"):
                    st.text_area("プロンプト", value=r["prompt"], height=120, disabled=True,
                                 key=f"{key_prefix}_pr_{r['path']}")
                    if r.get("negative_prompt"):
                        st.text_area("ネガティブプロンプト", value=r["negative_prompt"], height=80,
                                     disabled=True, key=f"{key_prefix}_ng_{r['path']}")

            info_lines = [
                f"**ファイル名:** {os.path.basename(r['path'])}",
                f"**自動判定:** {meta['keyword']}",
                f"**メタデータ:** {'あり' if md['has_meta'] else 'なし'}",
                f"**作成元 / 機種:** {md['source']}",
                f"**種類:** {meta['filetype']}",
                f"**サイズ:** {meta['size']}",
                f"**解像度:** {meta['resolution']}",
                f"**更新日:** {meta['date']}",
            ]
            st.markdown("\n".join(f"- {line}" for line in info_lines))

            # --- Delete (two-step: button -> confirm) ---
            path = r["path"]
            if st.session_state.get("pending_delete") == path:
                st.error("この画像を完全に削除しますか? (元に戻せません)")
                c_yes, c_no = st.columns(2)
                if c_yes.button("削除する", key=f"{key_prefix}_yes_{path}", type="primary"):
                    with_progress(db.delete_image, path)
                    st.session_state.pop("pending_delete", None)
                    st.session_state["flash"] = f"{os.path.basename(path)} を削除しました。"
                    st.rerun()
                if c_no.button("キャンセル", key=f"{key_prefix}_no_{path}"):
                    st.session_state.pop("pending_delete", None)
                    st.rerun()
            else:
                if st.button("🗑 この画像を削除", key=f"{key_prefix}_del_{path}"):
                    st.session_state["pending_delete"] = path
                    st.rerun()


st.markdown("---")

# Message left by a delete action (shown once after the page reruns)
flash = st.session_state.pop("flash", None)
if flash:
    st.success(flash)

tab1, tab2, tab3 = st.tabs([
    "画像検索",
    "画像情報一覧",
    "動作状況",
])

# ----------------------------------------------------------------------------
# Tab 1: Image search
# ----------------------------------------------------------------------------
with tab1:
    st.subheader("言葉で画像を探す")

    col_filter1, col_filter2 = st.columns(2)
    with col_filter1:
        meta_filter = st.selectbox(
            "メタデータで絞り込み",
            META_FILTER_OPTIONS,
            help="メタデータとは、画像に埋め込まれた撮影情報(カメラ名など)や、"
                 "AIで作成されたときの情報のことです。スクリーンショットやSNSから保存した画像には、"
                 "ほとんど含まれていません。",
        )
    with col_filter2:
        use_date = st.checkbox("日付で絞り込む (画像の更新日)")
        today = datetime.date.today()
        date_range = st.date_input(
            "期間",
            value=(today - datetime.timedelta(days=30), today),
            disabled=not use_date,
        )

    query = st.text_input(
        "探したい画像を言葉で入力してください",
        "",
        placeholder="例: dog, sunset, cat",
        help="画像の内容 (AIが画像を見て判断) と、画像に埋め込まれた生成プロンプトの両方から探します。"
             "プロンプトが日本語の画像は、日本語の言葉でも見つかります。",
    )

    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        use_image = st.checkbox(
            "画像の内容で探す", value=True,
            help="AIが画像そのものを見て、言葉に近い画像を探します。メタデータがない画像もここで見つかります。",
        )
        use_prompt = st.checkbox(
            "プロンプトも探す", value=True,
            help="画像に埋め込まれた生成プロンプトも探します。プロンプトに入力した言葉がそのまま含まれる画像は、上位に表示されます。"
                 "スペースまたはカンマ(,)で複数の言葉を入力できます。",
        )
        st.caption(f"プロンプトが保存されている画像: {db.prompt_count} 枚 / 登録画像 {len(db.image_paths)} 枚")
    with col_opt2:
        exclude = st.text_input(
            "除外する言葉 (任意)",
            "",
            placeholder="例: monochrome, blurry",
            help="この言葉がプロンプトに含まれる画像は、結果から除きます。",
        )

    if query and not (use_image or use_prompt):
        st.warning("「画像の内容で探す」か「プロンプトも探す」のどちらかを選んでください。")
    elif query and len(db.image_paths) > 0:
        date_from = date_to = None
        if use_date and isinstance(date_range, (tuple, list)) and len(date_range) == 2:
            date_from, date_to = date_range

        results = db.search_combined(
            query, top_k=top_k, threshold=threshold,
            meta_filter=meta_filter, date_from=date_from, date_to=date_to,
            use_image=use_image, use_prompt=use_prompt, exclude=exclude,
        )

        st.markdown("### 検索結果 (近い順)")
        if not results:
            st.info("条件に合う画像が見つかりませんでした。"
                    "「絞り込みの厳しさ」やフィルター、除外する言葉を調整してみてください。")
        else:
            render_results(results, "img")

# ----------------------------------------------------------------------------
# Tab 2: Image info list
# ----------------------------------------------------------------------------
with tab2:
    st.subheader("画像情報一覧")
    st.write("登録されている画像の情報と、メタデータ (撮影情報・AI作成情報) の有無を一覧で確認できます。")

    if db.image_paths:
        rows, n_with = db.get_metadata_table()
        c1, c2, c3 = st.columns(3)
        c1.metric("登録画像数", len(rows))
        c2.metric("メタデータあり", n_with)
        c3.metric("メタデータなし", len(rows) - n_with)
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info("表示できる画像情報がありません。")

# ----------------------------------------------------------------------------
# Tab 3: Operation status
# ----------------------------------------------------------------------------
with tab3:
    st.subheader("動作状況")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        lt = db.load_time
        st.metric("起動時の読み込み時間", f"{lt:.4f} 秒" if lt is not None else "未計測")
    with m2:
        ls = db.last_search_ms
        st.metric("直近の検索時間", f"{ls:.2f} ms" if ls is not None else "検索未実行")
    with m3:
        sync = db.last_sync
        st.metric("直近の更新時間", f"{sync['seconds']:.2f} 秒" if sync else "未実行",
                  delta=f"{sync['encoded']} 件を新しく処理 ({sync['mode']})" if sync else None,
                  delta_color="off")
    with m4:
        st.metric("登録画像数", len(db.image_paths))

    st.markdown("#### 動作ログ")
    if db.perf_log:
        st.code("\n".join(db.perf_log))
    else:
        st.info("ログはまだありません。")

    with st.expander("技術情報 (開発者向け)"):
        st.code(f"""FAISS Index Type: IndexFlatL2
Vector Dimensions: {VECTOR_DIM}
Embedding Model: OpenAI CLIP (ViT-B/32)
Inference Device: {db.device.upper()}
Prompt Index Entries: {db.prompt_index.ntotal}
Saved Data Path: {DB_FILE}""")
