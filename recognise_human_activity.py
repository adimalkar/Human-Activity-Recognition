# Required imports
from collections import deque
import numpy as np
import cv2


# Parameters class include important paths and constants
class Parameters:
    def __init__(self):
        self.CLASSES = open("model/action_recognition_kinetics.txt"
                            ).read().strip().split("\n")
        self.ACTION_RESNET = 'model/resnet-34_kinetics.onnx'
#        self.VIDEO_PATH = None
        self.VIDEO_PATH = "test/example1.mp4"
        # SAMPLE_DURATION is maximum deque size
        self.SAMPLE_DURATION = 16
        self.SAMPLE_SIZE = 112


# Initialise instance of Class Parameter
param = Parameters()

# A Double ended queue to store our frames captured and with time
# old frames will pop
# out of the deque
captures = deque(maxlen=param.SAMPLE_DURATION)
recent_predictions = deque(maxlen=6)

# load the human activity recognition model
print("[INFO] loading human activity recognition model...")
net = cv2.dnn.readNet(model=param.ACTION_RESNET)

print("[INFO] accessing video stream...")
# Take video file as input if given else turn on web-cam
# So, the input should be mp4 file or live web-cam video
vs = cv2.VideoCapture(param.VIDEO_PATH if param.VIDEO_PATH else 0)

while True:
    # Loop over and read capture from the given video input
    (grabbed, capture) = vs.read()

    # break when no frame is grabbed (or end if the video)
    if not grabbed:
        print("[INFO] no capture read from stream - exiting")
        break

    # resize frame and append it to our deque
    capture = cv2.resize(capture, dsize=(550, 400))
    captures.append(capture)

    # Process further only when the deque is filled
    if len(captures) < param.SAMPLE_DURATION:
        continue

    # now that our captures array is filled we can
    # construct our image blob
    # We will use SAMPLE_SIZE as height and width for
    # modifying the captured frame
    imageBlob = cv2.dnn.blobFromImages(captures, 1.0,
                                       (param.SAMPLE_SIZE,
                                        param.SAMPLE_SIZE),
                                       (114.7748, 107.7354, 99.4750),
                                       swapRB=True, crop=True)

    # Manipulate the image blob to make it fit as as input
    # for the pre-trained OpenCV's
    # Human Action Recognition Model
    imageBlob = np.transpose(imageBlob, (1, 0, 2, 3))
    imageBlob = np.expand_dims(imageBlob, axis=0)

    # Forward pass through model to make prediction
    net.setInput(imageBlob)
    outputs = net.forward()
    
    # Numerically stable softmax to compute confidence probabilities
    logits = outputs[0]
    exp_logits = np.exp(logits - np.max(logits))
    probabilities = exp_logits / np.sum(exp_logits)
    
    top_idx = int(np.argmax(probabilities))
    confidence = float(probabilities[top_idx])
    raw_label = param.CLASSES[top_idx]
    
    # Filter by confidence threshold to suppress noise during transitions/idle states
    CONFIDENCE_THRESHOLD = 0.30
    if confidence >= CONFIDENCE_THRESHOLD:
        recent_predictions.append(raw_label)
    else:
        recent_predictions.append("Uncertain")
        
    # Temporal smoothing: majority vote across rolling window
    smoothed_label = max(set(recent_predictions), key=recent_predictions.count)
    display_text = f"{smoothed_label} ({confidence * 100:.1f}%)" if smoothed_label != "Uncertain" else "Uncertain / Idle"

    # Show the predicted activity with dynamic banner width
    banner_width = max(340, len(display_text) * 14 + 20)
    cv2.rectangle(capture, (0, 0), (banner_width, 45), (20, 20, 20), -1)
    cv2.rectangle(capture, (0, 0), (banner_width, 45), (0, 255, 120), 2)
    cv2.putText(capture, display_text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (255, 255, 255), 2)

    # Display it on the screen
    cv2.imshow("Human Activity Recognition", capture)

    key = cv2.waitKey(1) & 0xFF
    # Press key 'q' to break the loop
    if key == ord("q"):
        break

# Clean up video capture resources
vs.release()
cv2.destroyAllWindows()