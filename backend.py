"""
backend.py  -  all non-UI logic of the AI image management system.

Contains: CLIP embedding, FAISS index, metadata detection, persistence,
sync (full / incremental), search with filters, delete, and performance logging.

This file does NOT import streamlit. The UI lives in app.py.
"""
import os
import re
import time
import json
import datetime
from functools import lru_cache

import numpy as np
import faiss
import torch
import clip
from PIL import Image

# ----------------------------------------------------------------------------
# Constants / paths
# ----------------------------------------------------------------------------
# Anchor all paths to this script's own directory, not the CWD streamlit was launched from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB_FILE = os.path.join(BASE_DIR, "faiss_index.bin")
PATH_FILE = os.path.join(BASE_DIR, "image_paths.json")
PROMPT_DB_FILE = os.path.join(BASE_DIR, "faiss_prompt_index.bin")  # prompt-text vectors
IMAGE_DIR = os.path.join(BASE_DIR, "test_images")

VECTOR_DIM = 512  # matches CLIP ViT-B/32 embedding size
VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".jfif", ".bmp")

# Combined search: an image whose prompt literally contains the typed word(s) gets this much
# extra score (x fraction of the typed words found), so exact prompt hits rank first.
KEYWORD_BONUS = 0.15

# Candidate labels used for zero-shot classification (shown as "keyword")
CANDIDATE_LABELS = [
    "a photo of a dog", "a photo of a cat", "a sunset", "a flower",
    "a photo of a person", "food", "an illustration or artwork", "a landscape",
]

META_FILTER_RULES = {
    "すべて": lambda md: True,
    "メタデータあり": lambda md: md["has_meta"],
    "メタデータなし": lambda md: not md["has_meta"],
}
META_FILTER_OPTIONS = list(META_FILTER_RULES.keys())


# ----------------------------------------------------------------------------
# Metadata detection (pure functions)
# ----------------------------------------------------------------------------
def split_terms(text):
    """
    Split a search string into terms.
    If it contains a comma (, 、 ，) the commas separate the terms, so phrases such as
    "red hair" stay together. Otherwise whitespace separates the terms.
    """
    text = (text or "").strip().lower()
    if not text:
        return []
    if re.search(r"[,、，]", text):
        parts = re.split(r"[,、，]", text)
    else:
        parts = re.split(r"[\s　]+", text)
    return [p.strip() for p in parts if p.strip()]


def parse_sd_parameters(text):
    """
    Split an AUTOMATIC1111-style 'parameters' string into (prompt, negative_prompt).
    Format:  <prompt>\nNegative prompt: <negative>\nSteps: 20, Sampler: ...
    """
    text = str(text).replace("\r\n", "\n").strip()
    steps = re.search(r"(?:^|\n)Steps: ", text)
    body = text[:steps.start()] if steps else text
    neg = re.search(r"(?:^|\n)Negative prompt:\s*", body)
    if neg:
        return body[:neg.start()].strip(), body[neg.end():].strip()
    return body.strip(), ""


def _decode_user_comment(uc):
    """EXIF UserComment -> str. A1111 writes 'UNICODE\\0' + UTF-16 text in JPEG/WebP."""
    if isinstance(uc, bytes):
        head, body = uc[:8], uc[8:]
        if head == b"UNICODE\x00":
            cands = []
            for enc in ("utf-16-be", "utf-16-le"):
                try:
                    cands.append(body.decode(enc))
                except UnicodeDecodeError:
                    pass
            for c in cands:
                if "Steps:" in c:
                    return c.replace("\x00", "")
            return (cands[0] if cands else "").replace("\x00", "")
        if head.startswith(b"ASCII"):
            return body.decode("ascii", "ignore").replace("\x00", "")
        uc = uc.decode("utf-8", "ignore")
    return str(uc).replace("\x00", "")


def parse_comfy_prompt(raw):
    """ComfyUI 'prompt' JSON (node graph) -> (prompt, negative_prompt), best effort."""
    try:
        nodes = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
    except Exception:
        return "", ""
    if not isinstance(nodes, dict):
        return "", ""

    def node_text(ref, depth=0):
        if depth > 8 or not (isinstance(ref, list) and ref):
            return ""
        node = nodes.get(str(ref[0]))
        if not isinstance(node, dict):
            return ""
        inputs = node.get("inputs", {}) or {}
        texts = []
        for k, v in inputs.items():
            if k.startswith("text") and isinstance(v, str) and v.strip() and v.strip() not in texts:
                texts.append(v.strip())
        if texts:
            return " ".join(texts)
        for k, v in inputs.items():          # follow conditioning chains
            if k.startswith("conditioning") and isinstance(v, list):
                t = node_text(v, depth + 1)
                if t:
                    return t
        return ""

    for node in nodes.values():              # KSampler-like nodes know pos / neg
        inputs = node.get("inputs", {}) if isinstance(node, dict) else {}
        if "positive" in inputs and "negative" in inputs:
            pos, neg = node_text(inputs["positive"]), node_text(inputs["negative"])
            if pos or neg:
                return pos, neg
    texts = []                               # fallback: every text-encode node
    for node in nodes.values():
        if isinstance(node, dict) and "CLIPTextEncode" in str(node.get("class_type", "")):
            t = " ".join(v.strip() for k, v in (node.get("inputs") or {}).items()
                         if k.startswith("text") and isinstance(v, str) and v.strip())
            if t:
                texts.append(t)
    return (texts[0] if texts else ""), ""


def inspect_metadata(path):
    """
    Detect whether an image carries embedded metadata, and extract the prompt.

    kind:
      "ai"     -> AI-generation info (Stable Diffusion / ComfyUI / NovelAI)
      "camera" -> EXIF with camera make/model
      "other"  -> EXIF present but no camera info (e.g. editing software)
      "none"   -> no metadata
    prompt / negative_prompt: generation prompt text ("" when not available)
    """
    result = {"has_meta": False, "kind": "none", "source": "-", "detail": "-",
              "prompt": "", "negative_prompt": ""}
    try:
        with Image.open(path) as img:
            info = dict(img.info)
            exif = img.getexif()
            # JPEG/WebP from A1111 store the prompt in EXIF UserComment
            user_comment = ""
            try:
                uc = exif.get_ifd(0x8769).get(0x9286)
                if uc:
                    user_comment = _decode_user_comment(uc)
            except Exception:
                pass
    except Exception:
        return result

    if "parameters" in info:
        pos, neg = parse_sd_parameters(info["parameters"])
        result.update(has_meta=True, kind="ai", source="Stable Diffusion (WebUI)",
                      detail=str(info["parameters"]).replace("\n", " ")[:80],
                      prompt=pos, negative_prompt=neg)
    elif "prompt" in info or "workflow" in info:
        pos, neg = parse_comfy_prompt(info.get("prompt", "{}"))
        result.update(has_meta=True, kind="ai", source="ComfyUI",
                      detail="workflow / prompt 情報あり", prompt=pos, negative_prompt=neg)
    elif str(info.get("Software", "")).lower() == "novelai":
        pos, neg = "", ""
        try:
            c = json.loads(info.get("Comment", ""))
            pos, neg = str(c.get("prompt", "")), str(c.get("uc", ""))
        except Exception:
            pos = str(info.get("Description", ""))
        result.update(has_meta=True, kind="ai", source="NovelAI", detail="生成情報あり",
                      prompt=pos.strip(), negative_prompt=neg.strip())
    elif "Steps:" in user_comment:
        pos, neg = parse_sd_parameters(user_comment)
        result.update(has_meta=True, kind="ai", source="Stable Diffusion (WebUI)",
                      detail=user_comment.replace("\n", " ")[:80],
                      prompt=pos, negative_prompt=neg)
    elif exif:
        make, model = exif.get(0x010F), exif.get(0x0110)
        software, taken = exif.get(0x0131), exif.get(0x0132)
        camera = " ".join(str(x).strip() for x in (make, model) if x)
        if camera:
            kind, source = "camera", camera
        else:
            kind, source = "other", (str(software) if software else "EXIF")
        result.update(has_meta=True, kind=kind, source=source,
                      detail=str(taken) if taken else f"EXIFタグ {len(exif)} 件")
    return result


@lru_cache(maxsize=None)
def _inspect_cached(path, mtime):
    return inspect_metadata(path)


def get_meta_info(path):
    """Cached metadata inspection (re-computed automatically when the file changes)."""
    try:
        mtime = os.path.getmtime(path)
    except Exception:
        mtime = 0
    return _inspect_cached(path, mtime)


# ----------------------------------------------------------------------------
# Main backend class
# ----------------------------------------------------------------------------
class ImageDatabase:
    def __init__(self):
        os.makedirs(IMAGE_DIR, exist_ok=True)

        # CLIP
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        with torch.no_grad():
            tokens = clip.tokenize(CANDIDATE_LABELS).to(self.device)
            feats = self.model.encode_text(tokens)
            feats /= feats.norm(dim=-1, keepdim=True)
        self._label_feats = feats.cpu().numpy().astype("float32")

        # Database state
        self.index = faiss.IndexFlatL2(VECTOR_DIM)
        self.image_paths = []
        self.image_labels = {}
        self.image_mtimes = {}

        # Prompt search state (prompt text of each image + CLIP vectors of those prompts)
        self.image_prompts = {}                    # path -> prompt text (non-empty only)
        self.prompt_index = faiss.IndexFlatL2(VECTOR_DIM)
        self.prompt_paths = []                     # path of each vector in prompt_index
        self._indexed_texts = []                   # prompt text of each vector in prompt_index

        # Performance / log state
        self.perf_log = []
        self.load_time = None
        self.last_search_ms = None
        self.last_sync = None  # dict: mode, seconds, encoded, total

        self.initialized = False

    # ---- logging -----------------------------------------------------------
    def log_event(self, message):
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.perf_log.append(f"[{stamp}] {message}")
        self.perf_log = self.perf_log[-50:]

    # ---- startup -----------------------------------------------------------
    def initialize(self, progress=None):
        """Load the saved index, or build one if none exists. Call once at startup."""
        if self.initialized:
            return
        self.initialized = True
        has_saved_db = self._load_from_disk()
        if not has_saved_db or len(self.image_paths) == 0:
            self.update_database("full", progress=progress)

    # ---- CLIP --------------------------------------------------------------
    def embed_image(self, path):
        """Real CLIP image embedding, L2-normalized, 512-dim."""
        image = Image.open(path).convert("RGB")
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model.encode_image(image_input)
            feat /= feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy().astype("float32")[0]

    def embed_text(self, query):
        """Real CLIP text embedding, L2-normalized, 512-dim."""
        with torch.no_grad():
            tokens = clip.tokenize([query], truncate=True).to(self.device)
            feat = self.model.encode_text(tokens)
            feat /= feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy().astype("float32")[0]

    def embed_texts(self, texts):
        """CLIP text embeddings for a list of strings (long prompts are cut at 77 tokens)."""
        with torch.no_grad():
            tokens = clip.tokenize(list(texts), truncate=True).to(self.device)
            feat = self.model.encode_text(tokens)
            feat /= feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy().astype("float32")

    def classify_image_label(self, image_vec):
        """Zero-shot classification against CANDIDATE_LABELS."""
        sims = self._label_feats @ image_vec
        return CANDIDATE_LABELS[int(np.argmax(sims))]

    # ---- file metadata -----------------------------------------------------
    def get_image_metadata(self, path):
        """Real file info: size, resolution, modified date, file type, CLIP keyword."""
        meta = {"size": "N/A", "resolution": "N/A", "date": "N/A",
                "filetype": "N/A", "keyword": "N/A"}
        try:
            size_bytes = os.path.getsize(path)
            if size_bytes >= 1024 * 1024:
                meta["size"] = f"{size_bytes / (1024 * 1024):.2f} MB"
            else:
                meta["size"] = f"{size_bytes / 1024:.1f} KB"
        except Exception:
            pass
        try:
            with Image.open(path) as img:
                meta["resolution"] = f"{img.width} x {img.height}"
                meta["filetype"] = img.format or os.path.splitext(path)[1].lstrip(".").upper()
        except Exception:
            meta["filetype"] = os.path.splitext(path)[1].lstrip(".").upper()
        try:
            mtime = os.path.getmtime(path)
            meta["date"] = datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")
        except Exception:
            pass
        meta["keyword"] = self.image_labels.get(path, "N/A")
        return meta

    def get_metadata_table(self):
        """Rows for the metadata tab, plus the number of images that have metadata."""
        rows, n_with = [], 0
        for vec_id, path in enumerate(self.image_paths):
            m = self.get_image_metadata(path)
            md = get_meta_info(path)
            n_with += int(md["has_meta"])
            rows.append({
                "No.": vec_id + 1,
                "ファイル名": os.path.basename(path),
                "ファイルサイズ": m["size"],
                "解像度": m["resolution"],
                "自動判定": m["keyword"],
                "メタデータ": "あり" if md["has_meta"] else "なし",
                "作成元 / 機種": md["source"],
                "詳細": md["detail"],
            })
        return rows, n_with

    # ---- persistence -------------------------------------------------------
    @property
    def db_file_exists(self):
        return os.path.exists(DB_FILE)

    def _save_to_disk(self):
        if len(self.image_paths) > 0:
            faiss.write_index(self.index, DB_FILE)
            with open(PATH_FILE, "w", encoding="utf-8") as f:
                json.dump({
                    "paths": self.image_paths,
                    "labels": self.image_labels,
                    "mtimes": self.image_mtimes,
                    "prompts": self.image_prompts,
                }, f, ensure_ascii=False)
            if self.prompt_index.ntotal > 0:
                faiss.write_index(self.prompt_index, PROMPT_DB_FILE)
            elif os.path.exists(PROMPT_DB_FILE):
                os.remove(PROMPT_DB_FILE)
        else:
            # Nothing indexed: remove stale files so the status stays truthful
            for p in (DB_FILE, PATH_FILE, PROMPT_DB_FILE):
                if os.path.exists(p):
                    os.remove(p)

    def _load_from_disk(self):
        if os.path.exists(DB_FILE) and os.path.exists(PATH_FILE):
            try:
                t0 = time.perf_counter()
                index = faiss.read_index(DB_FILE)
                elapsed = time.perf_counter() - t0
                with open(PATH_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                paths = data.get("paths", [])
                # If the project folder moved or files vanished, force a rebuild
                if index.ntotal != len(paths) or any(not os.path.exists(p) for p in paths):
                    return False
                self.index = index
                self.image_paths = paths
                self.image_labels = data.get("labels", {})
                self.image_mtimes = data.get("mtimes", {})
                self.load_time = elapsed
                self._load_prompt_data(data, paths)
                self.log_event(f"保存データを読み込みました ({index.ntotal} 件, {elapsed:.4f} 秒)")
                return True
            except Exception:
                return False
        return False

    def _load_prompt_data(self, data, paths):
        """Restore prompt text + prompt index; rebuild them if missing (older save files)."""
        prompts = data.get("prompts")
        rebuilt = False
        if prompts is None:                       # saved by the previous version: read the files once
            prompts = {}
            for p in paths:
                pr = get_meta_info(p).get("prompt", "")
                if pr:
                    prompts[p] = pr
            rebuilt = True
        self.image_prompts = prompts
        self.prompt_paths = [p for p in paths if p in prompts]
        self._indexed_texts = [prompts[p] for p in self.prompt_paths]
        pidx = None
        if os.path.exists(PROMPT_DB_FILE):
            try:
                pidx = faiss.read_index(PROMPT_DB_FILE)
            except Exception:
                pidx = None
        if pidx is not None and pidx.ntotal == len(self.prompt_paths):
            self.prompt_index = pidx
        else:
            self.prompt_index = faiss.IndexFlatL2(VECTOR_DIM)
            self.prompt_paths, self._indexed_texts = [], []   # nothing reusable
            self._build_prompt_index()
            rebuilt = True
        if rebuilt:
            self._save_to_disk()
            self.log_event(f"プロンプト検索用データを作成しました ({len(self.image_prompts)} 件)")

    def _build_prompt_index(self):
        """(Re)build the vector index of prompt texts, re-using vectors of unchanged prompts."""
        paths = [p for p in self.image_paths if self.image_prompts.get(p)]
        texts = [self.image_prompts[p] for p in paths]
        cache = {}
        if self.prompt_index.ntotal > 0 and self.prompt_index.ntotal == len(self._indexed_texts):
            old = self.prompt_index.reconstruct_n(0, self.prompt_index.ntotal)
            for t, v in zip(self._indexed_texts, old):
                cache[t] = v
        missing = list(dict.fromkeys(t for t in texts if t not in cache))
        for i in range(0, len(missing), 64):
            batch = missing[i:i + 64]
            for t, v in zip(batch, self.embed_texts(batch)):
                cache[t] = v
        index = faiss.IndexFlatL2(VECTOR_DIM)
        if texts:
            index.add(np.array([cache[t] for t in texts]).astype("float32"))
        self.prompt_index, self.prompt_paths, self._indexed_texts = index, paths, texts

    @property
    def prompt_count(self):
        return len(self.image_prompts)

    # ---- folder scanning ---------------------------------------------------
    def list_image_files(self):
        return sorted(
            os.path.join(IMAGE_DIR, f)
            for f in os.listdir(IMAGE_DIR)
            if f.lower().endswith(VALID_EXTENSIONS)
        )

    def count_pending_changes(self):
        """Number of files added / removed / modified since the last sync."""
        on_disk = set(self.list_image_files())
        indexed = set(self.image_paths)
        changed = sum(
            1 for p in on_disk & indexed
            if self.image_mtimes.get(p) != os.path.getmtime(p)
        )
        return len(on_disk - indexed) + len(indexed - on_disk) + changed

    def save_uploaded_file(self, name, data):
        """
        Save an uploaded image into the image folder.
        Returns True if a file was written, False if an identical file already exists
        (so re-running the UI does not touch the file's modified time).
        """
        stem, ext = os.path.splitext(os.path.join(IMAGE_DIR, os.path.basename(name)))
        data = bytes(data)
        # Same name but different content: save as name_1, name_2 ... instead of overwriting.
        # Streamlit re-runs this on every rerun, so stop if any of those already holds this data.
        dest, n = f"{stem}{ext}", 0
        while os.path.exists(dest):
            with open(dest, "rb") as f:
                if f.read() == data:
                    return False
            n += 1
            dest = f"{stem}_{n}{ext}"
        with open(dest, "wb") as f:
            f.write(data)
        return True

    # ---- sync --------------------------------------------------------------
    def update_database(self, mode="full", progress=None):
        """
        mode = "full"        -> re-encode every image with CLIP
        mode = "incremental" -> reuse stored vectors for unchanged files,
                                encode only new / modified ones
        progress: optional callback progress(done, total)
        """
        t0 = time.perf_counter()
        files = self.list_image_files()

        if not files:
            self.image_paths, self.image_labels, self.image_mtimes = [], {}, {}
            self.image_prompts, self.prompt_paths, self._indexed_texts = {}, [], []
            self.prompt_index = faiss.IndexFlatL2(VECTOR_DIM)
            self.index = faiss.IndexFlatL2(VECTOR_DIM)
            self._save_to_disk()
            self.log_event("更新完了: 画像フォルダが空です")
            return

        # Vectors that can be reused in incremental mode
        old_vecs = {}
        idx, old_paths = self.index, self.image_paths
        if mode == "incremental" and idx.ntotal > 0 and idx.ntotal == len(old_paths):
            all_vecs = idx.reconstruct_n(0, idx.ntotal)
            for i, p in enumerate(old_paths):
                old_vecs[p] = all_vecs[i]

        features, current_paths, labels, mtimes, prompts = [], [], {}, {}, {}
        encoded, failed = 0, 0

        for i, path in enumerate(files):
            try:
                mtime = os.path.getmtime(path)
                reusable = (
                    path in old_vecs
                    and self.image_mtimes.get(path) == mtime
                    and path in self.image_labels
                )
                if reusable:
                    feat = old_vecs[path]
                    label = self.image_labels[path]
                    prompt = self.image_prompts.get(path, "")
                else:
                    feat = self.embed_image(path)
                    label = self.classify_image_label(feat)
                    prompt = get_meta_info(path).get("prompt", "")
                    encoded += 1
                features.append(feat)
                current_paths.append(path)
                labels[path] = label
                mtimes[path] = mtime
                if prompt:
                    prompts[path] = prompt
            except Exception:
                failed += 1
            if progress:
                progress(i + 1, len(files))

        if features:
            index = faiss.IndexFlatL2(VECTOR_DIM)
            index.add(np.array(features).astype("float32"))
            self.index = index
            self.image_paths = current_paths
            self.image_labels = labels
            self.image_mtimes = mtimes
            self.image_prompts = prompts
            self._build_prompt_index()
            self._save_to_disk()

        elapsed = time.perf_counter() - t0
        mode_name = "追加分だけ更新" if mode == "incremental" else "すべて作り直し"
        self.last_sync = {"mode": mode_name, "seconds": elapsed,
                          "encoded": encoded, "total": len(current_paths)}
        msg = (f"更新完了 [{mode_name}]: {len(current_paths)} 件中 "
               f"{encoded} 件を新しく処理, {elapsed:.2f} 秒")
        if failed:
            msg += f" (読み込み失敗 {failed} 件)"
        self.log_event(msg)

    def delete_image(self, path, progress=None):
        """Delete the file from disk and update the FAISS index to stay consistent."""
        if os.path.exists(path):
            os.remove(path)
        self.update_database("incremental", progress=progress)

    # ---- search ------------------------------------------------------------
    def search(self, query, top_k=3, threshold=0.0, meta_filter="すべて",
               date_from=None, date_to=None):
        """
        Semantic search. Searches everything, then applies threshold / metadata /
        date filters, then keeps the top results.

        Returns a list of dicts: {"path", "score", "meta" (metadata info), "file_meta"}.
        """
        n_total = len(self.image_paths)
        if not query or n_total == 0:
            return []

        query_np = np.array([self.embed_text(query)]).astype("float32")
        t0 = time.perf_counter()
        distances, indices = self.index.search(query_np, n_total)
        self.last_search_ms = (time.perf_counter() - t0) * 1000

        rule = META_FILTER_RULES[meta_filter]
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1 or idx >= n_total:
                continue
            path = self.image_paths[idx]
            score = 1 - (dist / 2.0)  # cosine similarity from squared L2 (normalized vectors)
            if score < threshold:
                continue
            md = get_meta_info(path)
            if not rule(md):
                continue
            if date_from and date_to:
                file_date = datetime.date.fromtimestamp(os.path.getmtime(path))
                if not (date_from <= file_date <= date_to):
                    continue
            results.append({
                "path": path,
                "score": float(score),
                "meta": md,
                "file_meta": self.get_image_metadata(path),
            })
            if len(results) >= top_k:
                break
        return results

    # ---- prompt search -----------------------------------------------------
    def _prompt_result(self, path, score, **extra):
        md = get_meta_info(path)
        r = {
            "path": path,
            "score": float(score),
            "meta": md,
            "file_meta": self.get_image_metadata(path),
            "prompt": self.image_prompts.get(path, ""),
            "negative_prompt": md.get("negative_prompt", ""),
        }
        r.update(extra)
        return r

    def search_prompt(self, query, mode="keyword", top_k=3, threshold=0.0,
                      match_all=True, exclude=""):
        """
        Search images by the prompt text stored in their metadata.

        mode="keyword"  -> the prompt must contain the typed word(s) (partial match, case-insensitive).
                           match_all=True: every word must appear (AND); False: any word (OR).
                           Result score = fraction of the typed words that were found.
        mode="semantic" -> CLIP text embedding of the query vs. of each prompt (meaning-based).
                           Results below `threshold` (cosine similarity) are dropped.
        exclude: words that must NOT appear in the prompt (both modes).

        Returns the same kind of dicts as search(), plus "prompt", "negative_prompt", "matched".
        """
        if not query or not query.strip() or not self.image_prompts:
            return []
        excl = split_terms(exclude)

        def excluded(path):
            text = self.image_prompts[path].lower()
            return any(x in text for x in excl)

        if mode == "semantic":
            n = self.prompt_index.ntotal
            if n == 0:
                return []
            query_np = np.array([self.embed_text(query)]).astype("float32")
            t0 = time.perf_counter()
            distances, indices = self.prompt_index.search(query_np, n)
            self.last_search_ms = (time.perf_counter() - t0) * 1000
            results = []
            for dist, i in zip(distances[0], indices[0]):
                if i == -1 or i >= len(self.prompt_paths):
                    continue
                path = self.prompt_paths[i]
                score = 1 - (dist / 2.0)
                if score < threshold or excluded(path):
                    continue
                results.append(self._prompt_result(path, score, matched=[]))
                if len(results) >= top_k:
                    break
            return results

        terms = split_terms(query)
        if not terms:
            return []
        t0 = time.perf_counter()
        scored = []
        for order, path in enumerate(self.prompt_paths):
            if excluded(path):
                continue
            text = self.image_prompts[path].lower()
            hits = [t for t in terms if t in text]
            if not hits or (match_all and len(hits) < len(terms)):
                continue
            occurrences = sum(text.count(t) for t in hits)
            scored.append((len(hits), occurrences, -order, path, hits))
        scored.sort(reverse=True)
        self.last_search_ms = (time.perf_counter() - t0) * 1000
        return [self._prompt_result(path, len(hits) / len(terms), matched=hits)
                for _, _, _, path, hits in scored[:top_k]]

    # ---- combined search (image content + prompt) ----------------------------
    def search_combined(self, query, top_k=3, threshold=0.0, meta_filter="すべて",
                        date_from=None, date_to=None,
                        use_image=True, use_prompt=True, exclude=""):
        """
        One search over everything. For every image the score is

            max(image similarity, prompt similarity) + KEYWORD_BONUS * (share of typed words
                                                                       found in its prompt)

        image similarity  : CLIP(query) vs CLIP(image)           (use_image)
        prompt similarity : CLIP(query) vs CLIP(prompt text)     (use_prompt)
        keyword share     : typed words found in the prompt text (use_prompt; also works for Japanese)

        An image is kept if its similarity reaches `threshold` OR its prompt contains a typed word.
        `exclude` words drop every image whose prompt contains them. Metadata / date filters
        work as in search().

        Returns dicts: path, score, meta, file_meta, prompt, negative_prompt, matched,
        img_score (None if unused), prompt_score (None if the image has no prompt).
        """
        n_total = len(self.image_paths)
        if not query or not query.strip() or n_total == 0 or not (use_image or use_prompt):
            return []

        query_np = np.array([self.embed_text(query)]).astype("float32")
        img_scores, prm_scores, search_ms = {}, {}, 0.0

        if use_image:
            t0 = time.perf_counter()
            distances, indices = self.index.search(query_np, n_total)
            search_ms += (time.perf_counter() - t0) * 1000
            for dist, i in zip(distances[0], indices[0]):
                if 0 <= i < n_total:
                    img_scores[self.image_paths[i]] = 1 - (dist / 2.0)

        terms = []
        if use_prompt and self.prompt_index.ntotal > 0:
            t0 = time.perf_counter()
            distances, indices = self.prompt_index.search(query_np, self.prompt_index.ntotal)
            search_ms += (time.perf_counter() - t0) * 1000
            for dist, i in zip(distances[0], indices[0]):
                if 0 <= i < len(self.prompt_paths):
                    prm_scores[self.prompt_paths[i]] = 1 - (dist / 2.0)
            terms = split_terms(query)
        self.last_search_ms = search_ms

        excl = split_terms(exclude)
        rule = META_FILTER_RULES[meta_filter]
        candidates = []
        for path in self.image_paths:
            text = self.image_prompts.get(path, "").lower()
            if excl and any(x in text for x in excl):
                continue
            hits = [t for t in terms if t in text] if text else []
            keyword_share = len(hits) / len(terms) if terms else 0.0
            base = max(img_scores.get(path, -1.0), prm_scores.get(path, -1.0))
            if base < threshold and not hits:
                continue
            candidates.append((max(base, 0.0) + KEYWORD_BONUS * keyword_share, path, hits))
        candidates.sort(key=lambda c: c[0], reverse=True)   # stable: ties keep file order

        results = []
        for score, path, hits in candidates:
            md = get_meta_info(path)
            if not rule(md):
                continue
            if date_from and date_to:
                file_date = datetime.date.fromtimestamp(os.path.getmtime(path))
                if not (date_from <= file_date <= date_to):
                    continue
            results.append({
                "path": path,
                "score": float(score),
                "meta": md,
                "file_meta": self.get_image_metadata(path),
                "prompt": self.image_prompts.get(path, ""),
                "negative_prompt": md.get("negative_prompt", ""),
                "matched": hits,
                "img_score": float(img_scores[path]) if path in img_scores else None,
                "prompt_score": float(prm_scores[path]) if path in prm_scores else None,
            })
            if len(results) >= top_k:
                break
        return results
