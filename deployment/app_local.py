import os
import threading
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DEMO_SAMPLES_DIR = BASE_DIR.parent / "demo_samples"

MODEL_CATALOG = {
    "EfficientNetV2S Fine-tuned (109,4 MB · Akurasi Tertinggi)": {
        "file": MODELS_DIR / "efficientnetv2s_finetuned_best.keras",
        "tta_upload": True,
        "short": "EfficientNetV2S Fine-tuned (+TTA)",
    },
    "EfficientNetB0 Fine-tuned (31,9 MB · Edge / Live Cepat)": {
        "file": MODELS_DIR / "efficientnetb0_finetuned_best.keras",
        "tta_upload": False,
        "short": "EfficientNetB0 Fine-tuned (Edge)",
    },
}
DEFAULT_MODEL_KEY = "EfficientNetV2S Fine-tuned (109,4 MB · Akurasi Tertinggi)"

IMG_SIZE = (224, 224)
CONF_THRESHOLD = 0.60
CLASSES = ["cardboard", "glass", "metal", "organic", "paper", "plastic", "fabric"]
LABEL_ID = {
    "cardboard": "Kardus",
    "glass": "Kaca",
    "metal": "Logam",
    "organic": "Organik",
    "paper": "Kertas",
    "plastic": "Plastik",
    "fabric": "Kain",
}
RECYCLING_GUIDE = {
    "cardboard": "Lipat pipih, pastikan kering dan bebas minyak, lalu masukkan ke wadah kertas/kardus.",
    "glass": "Bilas sisa cairan, pisahkan tutupnya, dan letakkan hati-hati di wadah kaca agar tidak pecah.",
    "metal": "Kosongkan dan bilas kaleng/logam, lalu masukkan ke wadah daur ulang logam.",
    "organic": "Pisahkan dari plastik/kemasan; cocok untuk kompos atau pengolahan sampah organik.",
    "paper": "Pastikan kering dan tidak tercampur sisa makanan, lalu masukkan ke wadah kertas.",
    "plastic": "Kosongkan dan bilas botol/wadah plastik, remukkan bila memungkinkan, lalu masukkan ke wadah plastik.",
    "fabric": "Jika masih layak pakai dapat didonasikan; jika rusak masukkan ke pengumpulan limbah tekstil.",
}

LOADED_MODELS = {}
PRED_LOCK = threading.Lock()
STREAM_HISTORY = deque(maxlen=3)
LATEST_LIVE = {
    "frame": None,
    "gradcam": None,
    "scores": {},
    "summary": "Menunggu umpan kamera dari Tab **1. Live Kamera**...",
}

DEVICE_KIND = "GPU" if tf.config.list_physical_devices("GPU") else "CPU (i9-14900HX Local)"


def get_model(model_key: str):
    if model_key not in LOADED_MODELS:
        cfg = MODEL_CATALOG[model_key]
        mpath = cfg["file"]
        if not mpath.exists():
            raise FileNotFoundError(f"Model tidak ditemukan: {mpath}")
        print(f"[DeepBin] Memuat {mpath.name} ({mpath.stat().st_size / 1e6:.1f} MB) ...")
        mdl = tf.keras.models.load_model(mpath)
        _ = mdl(np.zeros((1, 224, 224, 3), dtype=np.float32), training=False)
        LOADED_MODELS[model_key] = mdl
        print(f"[DeepBin] {mpath.name} siap!")
    return LOADED_MODELS[model_key]


def call_layer_inference(layer, x):
    try:
        return layer(x, training=False)
    except TypeError:
        return layer(x)


def compute_gradcam(mdl, img_0_255, class_idx):
    x = tf.cast(tf.expand_dims(img_0_255, axis=0), tf.float32)
    gap_idx = next((i for i, l in enumerate(mdl.layers) if l.name == "gap"), None)
    if gap_idx is None:
        return None
    for layer in mdl.layers[1:gap_idx]:
        if layer.name == "train_augmentation":
            continue
        x = call_layer_inference(layer, x)
    conv_maps = x

    with tf.GradientTape() as tape:
        tape.watch(conv_maps)
        h = conv_maps
        logits = None
        for layer in mdl.layers[gap_idx:]:
            h = call_layer_inference(layer, h)
            if layer.name == "logits":
                logits = h
                break
        if logits is None:
            logits = h
        score = logits[:, class_idx]

    grads = tape.gradient(score, conv_maps)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    raw_cam = tf.squeeze(conv_maps[0] @ pooled_grads[..., tf.newaxis])
    heatmap = tf.maximum(raw_cam, 0.0)
    max_val = float(tf.reduce_max(heatmap))
    if max_val > 1e-8:
        heatmap = heatmap / max_val
    else:
        abs_cam = tf.abs(raw_cam)
        heatmap = abs_cam / (tf.reduce_max(abs_cam) + 1e-8)
    return heatmap.numpy()


def overlay_gradcam(img_uint8, heatmap, alpha=0.42):
    hm_resized = np.array(
        Image.fromarray(np.uint8(255 * heatmap)).resize(
            (img_uint8.shape[1], img_uint8.shape[0]), Image.Resampling.BILINEAR
        )
    ) / 255.0
    jet = plt.colormaps["jet"](hm_resized)[:, :, :3]
    blended = (1.0 - alpha) * (img_uint8.astype(np.float32) / 255.0) + alpha * jet
    return Image.fromarray(np.clip(blended * 255.0, 0, 255).astype(np.uint8))


def format_summary(top_cls, top_conf, model_short, ms, mode_label):
    if top_conf >= CONF_THRESHOLD:
        status_line = (
            f"**Status Smart-Bin:** Pemilahan otomatis (confidence {top_conf:.1%} >= {CONF_THRESHOLD:.0%}; "
            "akurasi uji pada ambang ini: 89,5%)."
        )
    else:
        status_line = (
            f"**Status Smart-Bin:** Perlu pemeriksaan manual (confidence {top_conf:.1%} < {CONF_THRESHOLD:.0%}). "
            "Dekatkan objek sampah ke kamera dan hindari latar terlalu ramai."
        )
    return (
        f"### Prediksi Utama: **{LABEL_ID[top_cls]} ({top_cls})** ({top_conf:.1%})\n\n"
        f"{status_line}\n\n"
        f"**Saran pemilahan:** {RECYCLING_GUIDE[top_cls]}\n\n"
        f"_Model: {model_short} · {mode_label} · {ms} ms ({DEVICE_KIND})_"
    )


def classify_live(pil_img, model_key, show_gradcam, use_smoothing):
    if pil_img is None:
        return LATEST_LIVE["scores"], LATEST_LIVE["gradcam"], LATEST_LIVE["summary"]

    t0 = time.perf_counter()
    img = ImageOps.exif_transpose(pil_img).convert("RGB")
    resized = img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)

    with PRED_LOCK:
        mdl = get_model(model_key)
        raw_probs = mdl(arr[np.newaxis, ...], training=False).numpy()[0]
        if use_smoothing:
            STREAM_HISTORY.append(raw_probs)
            probs = np.mean(list(STREAM_HISTORY), axis=0)
        else:
            STREAM_HISTORY.clear()
            probs = raw_probs

        top_idx = int(np.argmax(probs))
        gradcam_out = None
        if show_gradcam:
            hm = compute_gradcam(mdl, arr, top_idx)
            if hm is not None:
                gradcam_out = overlay_gradcam(np.asarray(resized, dtype=np.uint8), hm)

    ms = int((time.perf_counter() - t0) * 1000)
    top_cls = CLASSES[top_idx]
    top_conf = float(probs[top_idx])
    scores = {f"{LABEL_ID[c]} ({c})": float(probs[i]) for i, c in enumerate(CLASSES)}
    summary = format_summary(
        top_cls, top_conf, MODEL_CATALOG[model_key]["short"], ms, "Live Stream"
    )

    LATEST_LIVE["frame"] = img.copy()
    LATEST_LIVE["gradcam"] = gradcam_out if gradcam_out is not None else resized
    LATEST_LIVE["scores"] = scores
    LATEST_LIVE["summary"] = summary
    return scores, gradcam_out, summary


def classify_upload(pil_img, model_key, show_gradcam):
    if pil_img is None:
        return {}, None, "Silakan unggah foto sampah atau klik contoh di bawah."

    t0 = time.perf_counter()
    img = ImageOps.exif_transpose(pil_img).convert("RGB")
    resized = img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    use_tta = MODEL_CATALOG[model_key]["tta_upload"]

    with PRED_LOCK:
        mdl = get_model(model_key)
        probs = mdl(arr[np.newaxis, ...], training=False).numpy()[0]
        if use_tta:
            probs_flip = mdl(arr[:, ::-1, :][np.newaxis, ...], training=False).numpy()[0]
            probs = 0.5 * (probs + probs_flip)

        top_idx = int(np.argmax(probs))
        gradcam_out = None
        if show_gradcam:
            hm = compute_gradcam(mdl, arr, top_idx)
            if hm is not None:
                gradcam_out = overlay_gradcam(np.asarray(resized, dtype=np.uint8), hm)

    ms = int((time.perf_counter() - t0) * 1000)
    top_cls = CLASSES[top_idx]
    top_conf = float(probs[top_idx])
    scores = {f"{LABEL_ID[c]} ({c})": float(probs[i]) for i, c in enumerate(CLASSES)}
    summary = format_summary(
        top_cls, top_conf, MODEL_CATALOG[model_key]["short"], ms, "Upload / Snapshot"
    )
    return scores, gradcam_out, summary


def reset_smoothing():
    STREAM_HISTORY.clear()
    return "Riwayat smoothing direset."


def read_mirror():
    return (
        LATEST_LIVE["frame"],
        LATEST_LIVE["gradcam"],
        LATEST_LIVE["scores"],
        LATEST_LIVE["summary"],
    )


def build_demo():
    # Preload default model at startup so first prediction is instant
    get_model(DEFAULT_MODEL_KEY)

    example_rows = []
    if DEMO_SAMPLES_DIR.exists():
        for fname in ["demo_cardboard.jpg", "demo_metal.jpg", "demo_organic.jpg"]:
            p = DEMO_SAMPLES_DIR / fname
            if p.exists():
                example_rows.append([str(p), DEFAULT_MODEL_KEY, True])

    model_choices = list(MODEL_CATALOG.keys())

    with gr.Blocks(title="DeepBin Localhost — Klasifikasi 7 Material Sampah") as demo:
        gr.Markdown(
            "# DeepBin Localhost — Klasifikasi 7 Jenis Material Sampah\n"
            f"Berjalan lokal di **`http://127.0.0.1:7860`** ({DEVICE_KIND}) · "
            "Mendukung **Kamera HP via Kabel USB** (Iriun / DroidCam / Camo / `adb reverse`), Upload Foto, dan Live Grad-CAM."
        )

        with gr.Tab("1. Live Kamera (USB Kabel HP / Webcam)"):
            gr.Markdown(
                "**Cara pakai kamera HP via kabel USB:** Colok HP ke laptop -> buka **Iriun Webcam / DroidCam / Camo** -> "
                "di kotak kamera di bawah, klik ikon gear/kamera lalu pilih **Iriun / DroidCam / Camo** -> klik **Record / Start**."
            )
            with gr.Row():
                with gr.Column():
                    live_cam = gr.Image(
                        sources=["webcam"],
                        streaming=True,
                        type="pil",
                        label="Live Kamera USB HP",
                    )
                    live_model = gr.Dropdown(
                        choices=model_choices,
                        value=DEFAULT_MODEL_KEY,
                        label="Model Aktif (V2S paling akurat; B0 paling cepat 5 FPS)",
                    )
                    with gr.Row():
                        live_gc = gr.Checkbox(value=True, label="Grad-CAM Live")
                        live_smooth = gr.Checkbox(value=True, label="Smoothing 3 Frame")
                    reset_btn = gr.Button("Reset Smoothing")
                    reset_msg = gr.Markdown("")
                with gr.Column():
                    live_lbl = gr.Label(num_top_classes=7, label="Probabilitas Real-Time")
                    live_gc_img = gr.Image(type="pil", label="Fokus Grad-CAM Real-Time")
                    live_md = gr.Markdown()

            live_cam.stream(
                fn=classify_live,
                inputs=[live_cam, live_model, live_gc, live_smooth],
                outputs=[live_lbl, live_gc_img, live_md],
                stream_every=0.6,
                time_limit=600,
            )
            reset_btn.click(reset_smoothing, outputs=[reset_msg])

        with gr.Tab("2. Upload & Contoh Foto"):
            with gr.Row():
                with gr.Column():
                    up_img = gr.Image(type="pil", label="Unggah / Ambil Foto Sampah")
                    up_model = gr.Dropdown(
                        choices=model_choices,
                        value=DEFAULT_MODEL_KEY,
                        label="Model Aktif",
                    )
                    up_gc = gr.Checkbox(value=True, label="Tampilkan Peta Panas Grad-CAM")
                    up_btn = gr.Button("Klasifikasikan", variant="primary")
                with gr.Column():
                    up_lbl = gr.Label(num_top_classes=7, label="Probabilitas 7 Material Sampah")
                    up_cam = gr.Image(type="pil", label="Visualisasi Grad-CAM (Fokus Model)")
                    up_md = gr.Markdown()
            up_btn.click(
                classify_upload,
                inputs=[up_img, up_model, up_gc],
                outputs=[up_lbl, up_cam, up_md],
            )
            if example_rows:
                gr.Examples(
                    examples=example_rows,
                    inputs=[up_img, up_model, up_gc],
                    outputs=[up_lbl, up_cam, up_md],
                    fn=classify_upload,
                    cache_examples=False,
                    label="Contoh Foto Siap Klik (Kardus, Logam, Organik)",
                )

        with gr.Tab("3. Layar Proyektor (Mirror jika pakai adb reverse di HP)"):
            gr.Markdown(
                "Khusus jika Anda streaming langsung dari Chrome HP via `adb reverse tcp:7860 tcp:7860`. "
                "Buka tab ini di laptop proyektor agar layar otomatis memperbarui umpan HP."
            )
            with gr.Row():
                m_frame = gr.Image(type="pil", label="Umpan Live Kamera HP")
                m_gc = gr.Image(type="pil", label="Fokus Grad-CAM")
            with gr.Row():
                m_lbl = gr.Label(num_top_classes=7, label="Probabilitas 7 Kelas")
                m_md = gr.Markdown(LATEST_LIVE["summary"])
            m_btn = gr.Button("Refresh Manual")
            m_btn.click(read_mirror, outputs=[m_frame, m_gc, m_lbl, m_md])
            if hasattr(gr, "Timer"):
                gr.Timer(0.8).tick(read_mirror, outputs=[m_frame, m_gc, m_lbl, m_md])

    return demo


if __name__ == "__main__":
    allowed = [str(BASE_DIR)]
    if DEMO_SAMPLES_DIR.exists():
        allowed.append(str(DEMO_SAMPLES_DIR))
    app = build_demo()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        allowed_paths=allowed,
    )
