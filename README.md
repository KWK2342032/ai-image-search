# AI画像管理システム / AI Image Management System

AI生成画像を「言葉」で探せるローカル画像検索アプリです。画像に埋め込まれた生成プロンプト（メタデータ）と、CLIPによる画像内容の理解を組み合わせて検索します。
A local app for finding AI-generated images by describing them in words. It combines prompts embedded in image metadata with CLIP-based understanding of the image content.

> 🚧 卒業研究として開発中です / Work in progress (graduation research project)

<!-- TODO: スクリーンショットまたはデモGIFをここに / add a screenshot or demo GIF here -->
<!-- ![demo](docs/demo.gif) -->

## 背景 / Motivation

AI画像生成を続けると、数百〜数千枚の画像がたまり、目的の画像を探すのが難しくなります。プロンプトは画像ファイル内に保存されていますが、ツールごとに形式が異なり、SNSなどから保存した画像にはメタデータ自体がありません。
After generating AI images for a while, you end up with hundreds or thousands of files and finding one becomes hard. Prompts are stored inside the files, but every tool uses a different format, and images saved from social media often have no metadata at all.

## 主な機能 / Features

- **意味検索 / Semantic search** — CLIP (ViT-B/32) で画像と検索語をベクトル化し、FAISSで類似画像を検索。メタデータがない画像も見つかります。
  CLIP embeds images and queries; FAISS finds the closest matches, so images without metadata are still searchable.
- **プロンプト抽出 / Prompt extraction** — Stable Diffusion WebUI (PNG `parameters` / JPEG・WebP EXIF UserComment)、ComfyUI（ノードグラフJSON）、NovelAI の形式に対応。ポジティブ／ネガティブプロンプトを分けて取得します。
  Reads A1111 WebUI, ComfyUI (node-graph JSON) and NovelAI formats, separating positive and negative prompts.
- **複合スコア / Combined ranking** — `max(画像類似度, プロンプト類似度) + キーワード一致ボーナス`。プロンプトに検索語がそのまま含まれる画像を上位に表示します。
  `max(image similarity, prompt similarity) + keyword bonus`, so exact prompt matches rank first.
- **フィルター / Filters** — メタデータの有無、更新日の期間、除外ワード / metadata presence, date range, excluded words.
- **差分更新 / Incremental sync** — 変更のないファイルはベクトルを再利用し、追加・変更分だけを再計算します。
  Reuses stored vectors for unchanged files and only re-encodes new or modified ones.
- **永続化 / Persistence** — FAISSインデックスをディスクに保存し、次回起動時はすぐに検索可能。
  Indexes are saved to disk so the next start-up is instant.
- **自動分類 / Zero-shot labels** — CLIPのゼロショット分類で「犬・猫・人物・料理…」などのラベルを自動付与。
- **動作状況タブ / Performance tab** — 読み込み時間・検索時間・更新時間とログを表示。

## 仕組み / How it works

```
画像フォルダ ──┬─> メタデータ解析 (PIL / EXIF) ──> プロンプト ──> CLIP text ──> FAISS (prompt index)
               └─> CLIP image encoder ─────────────────────────────────────────> FAISS (image index)

検索語 ──> CLIP text ──> 両インデックスを検索 ──> スコア統合・フィルター ──> Streamlit UI
```

| ファイル / File | 役割 / Role |
|---|---|
| `backend.py` | CLIP・FAISS・メタデータ解析・同期・検索（Streamlitに依存しない） / all logic, no UI dependency |
| `app.py` | Streamlit UI のみ / UI only |
| `tests/` | 解析処理のユニットテスト / unit tests for the parsing logic |

## 使い方 / Getting started

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py            # Windows: run.bat でも起動できます
```

1. `test_images/` フォルダに画像を入れる（またはサイドバーからアップロード）
   Put images in `test_images/` (or upload them from the sidebar).
2. 「画像リストを更新」を押す / Click "画像リストを更新" (update image list).
3. 検索欄に `dog`, `sunset`, `1girl, outdoor` などを入力 / Search with words like `dog`, `sunset`, `1girl, outdoor`.

初回はCLIPモデルのダウンロードに時間がかかります。GPU (CUDA) があれば自動で使用します。
The first run downloads the CLIP model. A CUDA GPU is used automatically if available.

テスト / Tests:

```bash
pytest
```

## 性能 / Performance

<!-- TODO: 実測値を記入 / fill in measured values from the 動作状況 tab -->
| 項目 / Metric | 値 / Value |
|---|---|
| 登録画像数 / Images indexed | 〇〇 |
| 検索時間 / Search time | 〇〇 ms |
| 全件作り直し / Full rebuild | 〇〇 s |
| 差分更新 (1件追加) / Incremental (1 new image) | 〇〇 s |
| 実行環境 / Hardware | CPU / GPU: 〇〇 |

## 今後の課題 / Roadmap

- [ ] 日本語の意味検索（現在CLIPは英語のみ対応。日本語はプロンプトのキーワード一致のみ） / Japanese semantic search (CLIP is English-only; Japanese currently matches prompt keywords only), e.g. a multilingual CLIP model
- [ ] 大量画像向けのインデックス (`IndexIVFFlat` / `IndexHNSWFlat`) / approximate indexes for large collections
- [ ] 検索精度の定量評価 (Recall@k) / quantitative evaluation of search quality
- [ ] 類似画像・重複画像の検出 / near-duplicate detection
- [ ] 画像から検索 (image-to-image search)

## 技術スタック / Tech stack

Python · PyTorch · OpenAI CLIP (ViT-B/32) · FAISS · Streamlit · Pillow · NumPy
