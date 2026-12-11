from pathlib import Path
import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

MODEL_PATH = Path("deepbin_selected.keras")
IMG_SIZE = (224, 224)
USE_TTA = True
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

model = tf.keras.models.load_model(MODEL_PATH)


def call_layer_inference(layer, x):
    try:
        return layer(x, training=False)
    except TypeError:
        return layer(x)


def compute_gradcam(img_0_255, class_idx):
    x = tf.cast(tf.expand_dims(img_0_255, axis=0), tf.float32)
    gap_idx = next((i for i, l in enumerate(model.layers) if l.name == "gap"), None)
    if gap_idx is None:
        return None
    for layer in model.layers[1:gap_idx]:
        if layer.name == "train_augmentation":
            continue
        x = call_layer_inference(layer, x)
    conv_maps = x

    with tf.GradientTape() as tape:
        tape.watch(conv_maps)
        h = conv_maps
        logits = None
        for layer in model.layers[gap_idx:]:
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


def classify_waste(pil_img, show_gradcam):
    if pil_img is None:
        return {}, None, "Silakan unggah foto sampah terlebih dahulu."

    img = ImageOps.exif_transpose(pil_img).convert("RGB")
    resized = img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)

    probs = model.predict(arr[np.newaxis, ...], verbose=0)[0]
    if USE_TTA:
        probs_flip = model.predict(arr[:, ::-1, :][np.newaxis, ...], verbose=0)[0]
        probs = 0.5 * (probs + probs_flip)

    top_idx = int(np.argmax(probs))
    top_cls = CLASSES[top_idx]
    top_conf = float(probs[top_idx])

    gradcam_out = None
    if show_gradcam:
        hm = compute_gradcam(arr, top_idx)
        if hm is not None:
            gradcam_out = overlay_gradcam(np.asarray(resized, dtype=np.uint8), hm)

    scores = {f"{LABEL_ID[c]} ({c})": float(probs[i]) for i, c in enumerate(CLASSES)}

    if top_conf >= CONF_THRESHOLD:
        status_line = (
            f"**Status Smart-Bin:** Pemilahan otomatis (confidence {top_conf:.1%} >= {CONF_THRESHOLD:.0%}; "
            "akurasi uji pada ambang ini: 89,5%)."
        )
    else:
        status_line = (
            f"**Status Smart-Bin:** Perlu pemeriksaan manual (confidence {top_conf:.1%} < {CONF_THRESHOLD:.0%}). "
            "Foto kemungkinan berisi material campuran atau objek transparan yang ambigu."
        )

    summary = (
        f"### Prediksi Utama: **{LABEL_ID[top_cls]} ({top_cls})** ({top_conf:.1%})\n\n"
        f"{status_line}\n\n"
        f"**Saran pemilahan:** {RECYCLING_GUIDE[top_cls]}\n\n"
        "_Model: EfficientNetV2S Fine-tuned (+TTA) pada dataset primer DeepBin (IS794 Deep Learning, UMN). "
        "Model mengklasifikasikan satu material dominan per foto._"
    )
    return scores, gradcam_out, summary


demo = gr.Interface(
    fn=classify_waste,
    inputs=[
        gr.Image(type="pil", label="Unggah / Ambil Foto Sampah"),
        gr.Checkbox(value=True, label="Tampilkan Peta Panas Grad-CAM"),
    ],
    outputs=[
        gr.Label(num_top_classes=7, label="Probabilitas 7 Material Sampah"),
        gr.Image(type="pil", label="Visualisasi Grad-CAM (Fokus Model)"),
        gr.Markdown(label="Hasil & Rekomendasi Pemilahan"),
    ],
    title="DeepBin: Klasifikasi 7 Jenis Material Sampah",
    description=(
        "Unggah foto sampah untuk mengklasifikasikan material dominannya (Kardus, Kaca, Logam, Organik, "
        "Kertas, Plastik, atau Kain) lengkap dengan peta panas Grad-CAM dan rekomendasi pemilahan."
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
