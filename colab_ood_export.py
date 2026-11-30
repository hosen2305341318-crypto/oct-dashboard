# ============================================================================
# Paste into a NEW cell at the END of the notebook (after colab_export.py) and run it.
# It saves model/ood_stats.npz, which the dashboard uses to reject images that are NOT
# OCT scans even when they are dark / gray (the case the rule-based check misses).
# ============================================================================
import numpy as np
from sklearn.covariance import LedoitWolf

gap_layer = next(l for l in best_model.layers if isinstance(l, layers.GlobalAveragePooling2D))
feat_model = tf.keras.Model(best_model.inputs, gap_layer.output)


def get_features(paths, labels):
    ds = make_dataset(paths, labels)                     # no shuffle, no augmentation
    feats, ys = [], []
    for x, y in ds:
        f = tf.cast(feat_model(x, training=False), tf.float32).numpy()
        feats.append(f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8))
        ys.append(y.numpy())
    return np.concatenate(feats), np.concatenate(ys)


# 1) class centres + shared covariance from (up to 1000 per class) TRAINING images
idx = np.concatenate([np.random.RandomState(SEED).permutation(np.where(y_train == c)[0])[:1000]
                      for c in range(NUM_CLASSES)])
f_tr, y_tr = get_features(train_paths[idx], y_train[idx])
means = np.stack([f_tr[y_tr == c].mean(0) for c in range(NUM_CLASSES)])
precision = LedoitWolf().fit(f_tr - means[y_tr]).precision_


def scores(f):
    diff = f[:, None, :] - means[None]                   # (n, classes, dim)
    return np.sqrt(np.einsum("ncd,de,nce->nc", diff, precision, diff).min(1))


# 2) threshold = 99th percentile on VALIDATION OCT images (~1% of real OCT rejected)
f_va, _ = get_features(val_paths, y_val)
threshold = float(np.percentile(scores(f_va), 99))

# 3) check: how many real TEST OCT images pass, and do fake dark images get rejected?
f_te, _ = get_features(test_paths, y_test)
print(f"Threshold: {threshold:.3f}")
print(f"Real OCT test images accepted: {(scores(f_te) <= threshold).mean() * 100:.2f}%")

fake = np.zeros((4, IMG_SIZE, IMG_SIZE, 3), np.float32)
fake[0, 100:110] = 230                                   # black bg + white bar
fake[1] = 110; fake[1, 80:90] = 250                      # gray bg + white bar
fake[2] = 30;  fake[2, 60:160, 60:160] = 200             # gray square on dark bg
fake[3] = np.random.RandomState(0).randint(0, 80, (IMG_SIZE, IMG_SIZE, 1))  # dark noise
f_fake = tf.cast(feat_model(fake, training=False), tf.float32).numpy()
f_fake /= np.linalg.norm(f_fake, axis=1, keepdims=True) + 1e-8
for name, s in zip(["black+bar", "gray+bar", "square", "noise"], scores(f_fake)):
    print(f"  {name:10s} score={s:.2f} -> {'REJECTED' if s > threshold else 'accepted'}")

np.savez_compressed(f"{export_dir}/ood_stats.npz", means=means.astype(np.float32),
                    precision=precision.astype(np.float32), threshold=threshold)
print("Saved", f"{export_dir}/ood_stats.npz", "-> copy it into the dashboard's model/ folder")
# Colab: from google.colab import files; files.download(f"{export_dir}/ood_stats.npz")
