"""Model code for the OCT dashboard.
Rebuilds the SAME architecture as the Colab notebook, loads the trained weights,
and gives prediction (with optional flip TTA) and Grad-CAM."""
import json
import os

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import DenseNet121, EfficientNetB0, MobileNetV2, VGG16
from tensorflow.keras.applications import densenet, efficientnet, mobilenet_v2, vgg16

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
WEIGHTS_PATH = os.path.join(MODEL_DIR, "best_oct_model.weights.h5")
CONFIG_PATH = os.path.join(MODEL_DIR, "model_config.json")

# ---- must stay identical to the notebook (same layers, same order) ----------
augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
    layers.RandomTranslation(0.05, 0.05),
    layers.RandomContrast(0.1),
], name="augmentation")

BACKBONES = {
    "MobileNetV2": (MobileNetV2, mobilenet_v2.preprocess_input),
    "VGG16": (VGG16, vgg16.preprocess_input),
    "DenseNet121": (DenseNet121, densenet.preprocess_input),
    "EfficientNetB0": (EfficientNetB0, efficientnet.preprocess_input),
}


def _add_head(x, num_classes):
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    return layers.Dense(num_classes, activation="softmax", dtype="float32")(x)


def _build_custom_cnn(img_size, num_classes):
    inputs = layers.Input((img_size, img_size, 3))
    x = augment(inputs)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in [32, 64, 128, 256, 256]:
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.1)(x)
    return models.Model(inputs, _add_head(x, num_classes), name="Custom_CNN")


def _build_pretrained(name, img_size, num_classes):
    backbone, preprocess = BACKBONES[name]
    inputs = layers.Input((img_size, img_size, 3))
    x = augment(inputs)
    x = preprocess(x)
    base = backbone(include_top=False, weights=None, input_tensor=x)  # weights come from our file
    return models.Model(inputs, _add_head(base.output, num_classes), name=name)


def build_model(name, img_size, num_classes):
    if name == "Custom CNN":
        return _build_custom_cnn(img_size, num_classes)
    if name in BACKBONES:
        return _build_pretrained(name, img_size, num_classes)
    raise ValueError(f"Unknown model name in model_config.json: {name!r}")


def load_config():
    with open(CONFIG_PATH) as f:
        return json.load(f)


def load_model():
    """Returns (model, config). Raises FileNotFoundError if the model files are missing."""
    for p in (CONFIG_PATH, WEIGHTS_PATH):
        if not os.path.exists(p):
            raise FileNotFoundError(p)
    cfg = load_config()
    model = build_model(cfg["model_name"], cfg["img_size"], len(cfg["class_names"]))
    model.load_weights(WEIGHTS_PATH)
    return model, cfg


# ---- prediction ------------------------------------------------------------
def preprocess(pil_image, img_size):
    """Same steps as the notebook's load_image(): RGB -> resize -> uint8 -> float32 (0..255)."""
    arr = np.array(pil_image.convert("RGB"))
    img = tf.image.resize(arr, (img_size, img_size))
    img = tf.cast(tf.cast(img, tf.uint8), tf.float32)
    return tf.expand_dims(img, 0).numpy()


def predict_probs(model, batch, use_tta=True):
    probs = model.predict(batch, verbose=0)
    if use_tta:  # same as the notebook: average the image and its mirrored copy
        flipped = tf.image.flip_left_right(batch).numpy()
        probs = (probs + model.predict(flipped, verbose=0)) / 2
    return probs[0]


# ---- Grad-CAM --------------------------------------------------------------
_GRAD_MODELS = {}   # one (conv-layer, output) helper model per loaded model


def _last_4d_layer(model):
    """Last layer that still outputs a 4D feature map (batch, h, w, channels)."""
    for layer in reversed(model.layers):
        try:
            if len(layer.output.shape) == 4:
                return layer.name
        except Exception:
            continue
    return None


def _get_grad_model(model):
    key = id(model)
    if key not in _GRAD_MODELS:
        name = _last_4d_layer(model)
        if name is None:
            return None
        _GRAD_MODELS[key] = tf.keras.models.Model(
            model.inputs, [model.get_layer(name).output, model.output])
    return _GRAD_MODELS[key]


def gradcam_heatmap(model, batch, class_idx=None):
    """Returns (heatmap 0..1 at input size, class_idx), or (None, None) if not possible."""
    grad_model = _get_grad_model(model)
    if grad_model is None:
        return None, None
    x = tf.convert_to_tensor(batch, dtype=tf.float32)
    with tf.GradientTape() as tape:
        # training=False is essential: it switches OFF the random augmentation layers
        # (flip / rotation / zoom / shift / contrast). Without it the heatmap is computed on a
        # randomly distorted copy of the image and changes on every run.
        conv_out, preds = grad_model(x, training=False)
        if class_idx is None:
            class_idx = int(tf.argmax(preds[0]))
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)
    if grads is None:
        return None, None
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    heat = tf.squeeze(conv_out[0] @ weights[..., tf.newaxis])
    heat = tf.maximum(heat, 0)
    heat = (heat / (tf.reduce_max(heat) + 1e-8)).numpy()
    size = batch.shape[1]
    heat = tf.image.resize(heat[..., None], (size, size)).numpy().squeeze()
    return np.clip(heat, 0.0, 1.0), int(class_idx)


def gradcam_overlay(model, batch, class_idx=None, alpha=0.4):
    """Returns an RGB uint8 image with the Grad-CAM heatmap on top, or None if not possible."""
    import matplotlib
    heat, _ = gradcam_heatmap(model, batch, class_idx)
    if heat is None:
        return None
    colored = matplotlib.colormaps["jet"](heat)[..., :3]
    overlay = np.clip((1 - alpha) * batch[0] / 255.0 + alpha * colored, 0, 1)
    return (overlay * 255).astype(np.uint8)


# ---- OOD gate: "does this image look like the OCT scans the model was trained on?" -------
# The rule-based validator only checks colour / brightness / one horizontal band, so a dark or
# gray image with a bright stripe passes it. This second check uses the model's OWN features:
# real OCT scans land close to one of the 8 class centres in feature space, anything else lands
# far away. Statistics come from the training set (see colab_ood_export.py).
OOD_PATH = os.path.join(MODEL_DIR, "ood_stats.npz")
_FEAT_MODELS = {}


def _get_feature_model(model):
    """Model that outputs the 1024-d GlobalAveragePooling vector (before the classifier head)."""
    key = id(model)
    if key not in _FEAT_MODELS:
        gap = next(l for l in model.layers if isinstance(l, layers.GlobalAveragePooling2D))
        _FEAT_MODELS[key] = tf.keras.models.Model(model.inputs, gap.output)
    return _FEAT_MODELS[key]


def extract_features(model, batch):
    """L2-normalised feature vectors, shape (n, 1024). training=False keeps augmentation OFF."""
    f = _get_feature_model(model)(tf.convert_to_tensor(batch, tf.float32), training=False)
    f = tf.cast(f, tf.float32).numpy()
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)


def load_ood_stats():
    """Returns dict(means, precision, threshold) or None if the file was not exported yet."""
    if not os.path.exists(OOD_PATH):
        return None
    d = np.load(OOD_PATH)
    return {"means": d["means"], "precision": d["precision"], "threshold": float(d["threshold"])}


def ood_score(model, batch, stats):
    """Smallest Mahalanobis distance to any class centre. Bigger = less like training OCT."""
    f = extract_features(model, batch)[0]
    diff = stats["means"] - f                                   # (classes, dim)
    d2 = np.einsum("cd,de,ce->c", diff, stats["precision"], diff)
    return float(np.sqrt(d2.min()))
