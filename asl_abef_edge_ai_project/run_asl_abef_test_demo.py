import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from asl_abef_model import ASLABEFCNN


ORIGINAL_TO_NEW = {0: 0, 1: 1, 4: 2, 5: 3}
CLASS_NAMES = ["A", "B", "E", "F"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="models/asl_abef_cnn.pt")
    parser.add_argument("--config-path", default="models/asl_abef_cnn.json")
    parser.add_argument("--test-csv", default="sign_mnist_test.csv")
    return parser.parse_args()


def load_test_samples(test_csv: str):
    df = pd.read_csv(test_csv)
    df = df[df["label"].isin(ORIGINAL_TO_NEW.keys())].copy()

    labels_original = df["label"].astype(int).values
    labels_new = np.array([ORIGINAL_TO_NEW[int(x)] for x in labels_original], dtype=np.int64)

    pixels = df.drop(columns=["label"]).values.astype(np.float32)
    images = pixels.reshape(-1, 1, 28, 28) / 255.0

    return images, labels_new


def load_model(model_path: str, config_path: str, device):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    class_names = config.get("class_names", CLASS_NAMES)

    checkpoint = torch.load(model_path, map_location=device)
    model = ASLABEFCNN(num_classes=len(class_names)).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    return model, class_names


@torch.no_grad()
def predict_one(model, image_np, device):
    tensor = torch.tensor(image_np, dtype=torch.float32).unsqueeze(0).to(device)

    start = time.perf_counter()
    logits = model(tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    end = time.perf_counter()

    probs = torch.softmax(logits, dim=1)[0]
    conf, pred_idx = torch.max(probs, dim=0)

    inference_ms = (end - start) * 1000
    return int(pred_idx.item()), float(conf.item()), inference_ms


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_model(args.model_path, args.config_path, device)
    images, labels = load_test_samples(args.test_csv)

    print(f"Loaded {len(images)} A/B/E/F test samples.")
    print(f"Device: {device}")
    print("Press n for next sample, q to quit.")

    while True:
        idx = random.randint(0, len(images) - 1)

        image = images[idx]
        true_label = int(labels[idx])
        pred_label, confidence, inference_ms = predict_one(model, image, device)

        true_name = class_names[true_label]
        pred_name = class_names[pred_label]
        fps_est = 1000.0 / max(inference_ms, 1e-6)

        img_28 = (image[0] * 255).astype(np.uint8)
        display = cv2.resize(img_28, (280, 280), interpolation=cv2.INTER_NEAREST)
        display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)

        cv2.putText(display, f"True: {true_name}", (20, 320 - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(display, f"Pred: {pred_name} ({confidence:.2f})", (20, 320 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(display, f"Inference: {inference_ms:.2f} ms | FPS: {fps_est:.1f}", (20, 320 + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        canvas = np.zeros((420, 520, 3), dtype=np.uint8)
        canvas[20:300, 120:400] = display[:280, :280]
        cv2.putText(canvas, f"True: {true_name}", (20, 335),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(canvas, f"Pred: {pred_name} ({confidence:.2f})", (20, 370),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(canvas, f"{inference_ms:.2f} ms | {fps_est:.1f} FPS est.", (20, 405),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        cv2.imshow("ASL ABEF Edge AI Test Demo", canvas)
        key = cv2.waitKey(0) & 0xFF

        if key == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
