import cv2

prediction_buffer = []
BUFFER_SIZE = 5

def smooth_prediction(pred):
    prediction_buffer.append(pred)

    if len(prediction_buffer) > BUFFER_SIZE:
        prediction_buffer.pop(0)

    return max(set(prediction_buffer), key=prediction_buffer.count)

def draw_prediction(frame, text):
    stable_text = smooth_prediction(text)

    cv2.rectangle(frame, (0, 0), (640, 80), (0, 0, 0), -1)

    cv2.putText(
        frame,
        f"Prediction: {stable_text}",
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )

    return frame