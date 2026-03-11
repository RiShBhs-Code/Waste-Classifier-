import cv2
from tensorflow.keras.models import load_model
from utils.preprocess import preprocess_image

model = load_model("../model/waste_classifier.h5")

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()
    if not ret:
        break

    img = preprocess_image(frame)

    prediction = model.predict(img)[0][0]

    label = "Wet Waste" if prediction > 0.5 else "Dry Waste"

    cv2.putText(frame, label, (20,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0,255,0), 2)

    cv2.imshow("Waste Classifier", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()