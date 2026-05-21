import cv2
from ultralytics import YOLO


ALLOWED_CLASS_NAMES = {"car", "bus", "truck", "train", "teddy bear", "book", "sports ball"}


def main():
    model = YOLO("yolov8n.pt")

    allowed_class_ids = [
        class_id
        for class_id, class_name in model.names.items()
        if class_name in ALLOWED_CLASS_NAMES
    ]

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть вебку")

    window_name = "Playroom Vision"
    cv2.namedWindow(window_name)

    while True:
        success, frame = cap.read()

        if not success:
            break

        results = model(
            frame,
            classes=allowed_class_ids,
            verbose=False,
        )

        annotated_frame = results[0].plot()

        cv2.imshow(window_name, annotated_frame)

        if cv2.waitKey(1) == 27:
            break

        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()