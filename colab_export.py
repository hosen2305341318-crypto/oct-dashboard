# ============================================================================
# Paste this into a NEW cell at the END of your notebook (Kaggle or Colab) and run it,
# after the whole notebook has finished so `best_model` holds the final weights.
# It saves the 2 files the dashboard needs into the `model/` folder of this app.
# ============================================================================
import json, os

export_dir = "/kaggle/working/dashboard_model"      # on Colab use f"{OUT_DIR}/dashboard_model"
os.makedirs(export_dir, exist_ok=True)

# clean copy without optimizer state (keeps the file small)
clean_model = build_model(best_name)
clean_model.set_weights(best_model.get_weights())

weights_file = f"{export_dir}/best_oct_model.weights.h5"
clean_model.save_weights(weights_file)

config = {
    "model_name": best_name,           # e.g. "DenseNet121"  (the champion from stage 1)
    "class_names": list(class_names),  # exact order used in training
    "img_size": IMG_SIZE,
}
config_file = f"{export_dir}/model_config.json"
json.dump(config, open(config_file, "w"), indent=2)

print("Saved:", config)
print(f"Weights size: {os.path.getsize(weights_file) / 1e6:.1f} MB")
print("TensorFlow version:", tf.__version__)
print(os.listdir(export_dir))

# Colab only: download the two files
# from google.colab import files
# files.download(weights_file); files.download(config_file)
