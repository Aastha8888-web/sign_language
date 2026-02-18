import cv2 # for accessing webcam and working with it
import numpy as np # for converting image data into numpy arrays
import os # to work with filepaths
from matplotlib import pyplot as plt # to visualize data
import time # sleep between each frame
import mediapipe as mp # keypoints from body and face

mp_holistic = mp.solutions.holistic # loads the holistic model, to make out detections
mp_drawing = mp.solutions.drawing_utils # loads the drawing utilities/tools, to visualize from  holistic

# accessing our webcam -> step 3
def mediapipe_detection(image, model):
    """mediapath detection function"""
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.setflags(write=False)  # converting image to nonwritable to save space
    results = model.process(image)  # actual detection, image is from opencv
#🔹 This runs the MediaPipe model (holistic) on the frame.
#🔹 It returns a results object containing all detected landmarks, poses, etc.
    image.setflags(write=True)  # setting back to writable
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # color conversion
    return image, results

def draw_landmarks(image, results):
    """for drawing detected landmarks on face, pose, right hand and left hand after detection"""
    mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS) # for drawing face connections
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS) # for drawing pose connections
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS) # for drawing eft hand connections
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS) # fordrawing right hand connections
      #plt.imshow(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)) # for showing keypoints finally


def draw_styled_landmarks(image, results):
    """Draws styled face, pose, and hand landmarks on the given image."""

    # Draw face connections
    mp_drawing.draw_landmarks(
        image,
        results.face_landmarks,
        mp_holistic.FACEMESH_CONTOURS,
        mp_drawing.DrawingSpec(color=(80, 110, 10), thickness=1, circle_radius=1),
        mp_drawing.DrawingSpec(color=(80, 256, 121), thickness=1, circle_radius=1)
    )

    # Draw pose connections
    mp_drawing.draw_landmarks(
        image,
        results.pose_landmarks,
        mp_holistic.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(80, 22, 10), thickness=2, circle_radius=4),
        mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=2, circle_radius=2)
    )

    # Draw left hand connections
    mp_drawing.draw_landmarks(
        image,
        results.left_hand_landmarks,
        mp_holistic.HAND_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
        mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2)
    )

    # Draw right hand connections
    mp_drawing.draw_landmarks(
        image,
        results.right_hand_landmarks,
        mp_holistic.HAND_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=4),
        mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
    )


# storing ladnmark value in arrays and extracting their x, y and that sorta values

# extracts all the keypoints from results to be converted to numpy array that csn be fed into lstm model
def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in # res part is for extracting x,y, depth and how that point is visible for pose
                     results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(
        132)
    lh = np.array([[res.x, res.y, res.z] for res in
                   results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(
        21 * 3)

    rh = np.array([[res.x, res.y, res.z] for res in
                   results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(
        21 * 3)
    face = np.array([[res.x, res.y, res.z] for res in
                   results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(
        1404)  # flatten for our lstm model
    return np.concatenate([pose, face, lh, rh]) # returns a big numpy array that contains all of our extracted landmarks

# accessing our webcam from the first frame?
cap = cv2.VideoCapture(0)

 # height
# Height (4 is the property ID for height)

# setting initial tracking confidence and then probably increasing it that way
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
#checking if webcam is still open looping thru all the frames in camera
  while cap.isOpened():
    # boolean if frame is running, frame is for the frames consecutively
    ret, frame = cap.read()
    # shows back to user -> doubt

    # make detection
    image, results = mediapipe_detection(frame, holistic)
    print(results)

    draw_styled_landmarks(image, results)
    cv2.imshow('OpenCV Feed', image) # # opens the webcam and displays the image which is changed due to raw landmarks

    # to escape from loop by pressing q
    if cv2.waitKey(10) & 0xFF == ord('q'):
      break



# set up a function to make our detections. we need model to

# when we get a feed from opencv it reads it as bgr and then we
#need to convert it to rgb thru this func?

 # to release webcam
cap.release()
  # to close all windows opened by opencv
cv2.destroyAllWindows()

# TODO: above was part 2 of 11

#TODO: extract keypoint values

#TODO: setting folders for collection
#path for  landmarks to be saved which is also the data we train it with
DATA_PATH = os.path.join('MP_Data')

#actions that we try to detect
actions = np.array(['hello', 'thanks', 'iloveyou'])

# 30 videos almost, 3 diffferent actions and 30 sequences for them\
# for each action we record 30 videos
no_sequences = 30

# videos are going to be 30 frames in length, so for hello we do 30 frames and so on...
sequence_length = 30

#30*30*3*1662
#basically we are taking 30 videos for each action, and in each video we
# are calculating 30 frames each, which means its a large dataset.

# for hello, bye, iloveyou we make a folder each and then we
# have files, 30 of thme with 1 vid each and they contain 30 frames worth of data
# stored in numpy arrays
for action in actions:
    # like MP_DATA/hello/0 MP_DATA/hello/1 and so on...
    for sequence in range(no_sequences):
        try:
            os.makedirs(os.path.join(DATA_PATH, action, str(sequence))) # just making folders
        except:
            pass

#TODO: actually collecting data
#TODO: actually invigilating the data collected thru openegn webcam againa nd wantin to do it for  a thir time...

cap = cv2.VideoCapture(0) # opening webcam

# Set mediapipe model
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic: # again fetching the holistic object thru holistic model
    # NEW LOOP
    # Loop through actions
    for action in actions:
        # Loop through sequences aka videos
        for sequence in range(no_sequences):
            # Loop through video length aka sequence length
            for frame_num in range(sequence_length):

                # Read frame
                ret, frame = cap.read()

                # Make detections
                image, results = mediapipe_detection(frame, holistic)

                # Draw landmarks
                draw_styled_landmarks(image, results)

                # NEW Apply wait logic
                if frame_num == 0: # starting point of rrame is 0.
                    cv2.putText(image, 'STARTING COLLECTION', (120, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 4, cv2.LINE_AA)
                    cv2.putText(image, 'Collecting frames for {} Video Number {}'.format(action, sequence), (15, 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    # Show to screen
                    cv2.imshow('OpenCV Feed', image)
                    cv2.waitKey(2000) # wait time of 2 secs here
                else:
                    cv2.putText(image, 'Collecting frames for {} Video Number {}'.format(action, sequence), (15, 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    # Show to screen
                    cv2.imshow('OpenCV Feed', image)

                # NEW Export keypoints
                keypoints = extract_keypoints(results)
                npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
                np.save(npy_path, keypoints)

                # Break gracefully
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break

    cap.release()
    cv2.destroyAllWindows()




# set up a function to make our detections. we need model to

# when we get a feed from opencv it reads it as bgr and then we
#need to convert it to rgb thru this func?

 # to release webcam

  # to close all windows

# preprocess data and create labels and features
from sklearn.model_selection import train_test_split # allows to create a training and testing partition
from tensorflow.keras.utils import to_categorical # to convert into some byte data

label_map = {label:num for num, label in enumerate(actions)} # just giving labels to the words
# x data, y data
sequences, labels = [], []
# brinign all of our data and "structuring" it
# we had 1662 values per sequence
# windows is basically video and then sequence is the set of videos. so at first we append
# the frame to window and then append video to the sequence.
for action in actions:
    for sequence in np.array(os.listdir(os.path.join(DATA_PATH, action))).astype(int):
        window = [] # represents frames we got in our particular sequence
        for frame_num in range(sequence_length):
            res = np.load(os.path.join(DATA_PATH, action, str(sequence), "{}.npy".format(frame_num))) # grab frames using np.load and res is the keypoints
            window.append(res) # add them to the window
        sequences.append(window) # after that vid is done, append it to the sequence
        labels.append(label_map[action]) #appending labels too for some reaosn
        # 1662 keypoints
#np.array(sequences).shape -> (90, 30, 1662)

#np.array(labels).shape -> (90,)
X = np.array(sequences) # just storing our sequences in a numpy array

y = to_categorical(labels).astype(int) # just converting array to a diff type of array, more collected. its only 0,1,2

# test partition is going to be 5% of our data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05) # for creating a training nd testing split

#TODO: Build and tRAIN OUR lSTM MODEL -> Long short term memory, helps computers understand sequences
# Forget Gate:
# Decides what to forget from old information.
# 🗑️ Example: If the topic changes from “weather” to “sports,” it forgets weather-related info.
#
# Input Gate:
# Decides what new info to add to memory.
# 🧩 Example: Now it learns about the new sports topic.
#
# Output Gate:
# Decides what info to output at this time step.
# 📤 Example: It might predict the next word in a sentence.
from tensorflow.keras.models import Sequential # build a sequential neural network
from tensorflow.keras.layers import LSTM, Dense # temporal component for neural network to perform action detection
from tensorflow.keras.callbacks import TensorBoard # logging inside of our model if we want logs

log_dir = os.path.join('Logs')
tb_callback = TensorBoard(log_dir=log_dir) # on web browser, helps to moniter neural network accuracy


model = Sequential() # fetching form sequential api, makes it easy to create models
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30,1662))) # need to return the previous layer becuase ethe next layer is going to need those in tenserflow
# decided how much signal a neuron passes forward and makes the model run faster
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu')) # cuz this doesn't need to return to any other LSTM layer.
# dense layers are used for decision making, classification
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax')) # action layer, 3 neural network units for action.shape[0]
# softmax returns values that are at a probability of 0 to 1.

# idk tf happened with a couple of res and np.argmax thingy


#TODO: important -> with mediapipe holisitic + ltsm there is less data required
# and we can produce a hyper relaistic model and it is faster to train cuz very dense neural network
# almost 30-40 million parameters in the neural network

# compiling our model, loss can't change here, idk optimizer
# when a model is learning, it has a lot of weights, small numbers inside the
# network that control how it behaves
# optimizer is the algorithm that changes those weights step by step so that the
# model gets better.
model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])


#TODO: after this we are training our model
# epoch means it'll pass thru the dataset 2000 times here
model.fit(X_train, y_train, epochs=2000, callbacks=[tb_callback])
res = model.predict(X_test) # actually see the predictions

# so when we actually chekc with numpy, it shows the number of arrays that amount to 1 on summing em
# numpy argmax finds which action has the highest probability
#x_test contains keypoints and lstm model is run on it
res = model.predict(X_test)
#actions[np.argmax(res[4])
#actions[np.argmax(y_test[4])]
# to save weights
model.save('action.h5')

model.load_weights('action.h5')

from sklearn.metrics import multilabel_confusion_matrix, accuracy_score

yhat = model.predict(X_test) # making predictions here, idk what jackshit it does
ytrue = np.argmax(y_test, axis=1).tolist()
yhat = np.argmax(yhat, axis=1).tolist()

multilabel_confusion_matrix(ytrue, yhat)

accuracy_score(ytrue, yhat)

from scipy import stats

colors = [(245, 117, 16), (117, 245, 16), (16, 117, 245)]

# for rendering colors on the frame of opencv
def prob_viz(res, actions, input_frame, colors=None):
    """
    Visualizes the probability of each action on the frame.

    res: array of probabilities
    actions: list of action names
    input_frame: frame to draw on
    colors: list of RGB tuples, optional. Will repeat if fewer than actions.
    """
    output_frame = input_frame.copy()
    if colors is None:
        # Default colors if not provided
        colors = [(245, 117, 16), (117, 245, 16), (16, 117, 245)]

    # Repeat colors if there are fewer colors than actions
    if len(colors) < len(actions):
        import itertools
        colors = list(itertools.islice(itertools.cycle(colors), len(actions)))

    # Determine rectangle height dynamically
    height_per_action = 40
    y_start = 60

    for num, prob in enumerate(res):
        top_left = (0, y_start + num * height_per_action)
        bottom_right = (int(prob * input_frame.shape[1]), y_start + (num + 1) * height_per_action - 1)
        cv2.rectangle(output_frame, top_left, bottom_right, colors[num], -1)
        cv2.putText(
            output_frame,
            f"{actions[num]}: {prob:.2f}",
            (5, y_start + (num + 1) * height_per_action - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )
    return output_frame




sequence = []
sentence = []
predictions = []
threshold = 0.7

cap = cv2.VideoCapture(0)
# Set mediapipe model
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():

        # Read feed
        ret, frame = cap.read()

        # Make detections
        image, results = mediapipe_detection(frame, holistic)
        print(results)

        # Draw landmarks
        draw_styled_landmarks(image, results)

        # 2. Prediction logic
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-30:]

        if len(sequence) == 30:
            # makes predictions when 30 frames are ready
            res = model.predict(np.expand_dims(sequence, axis=0))[0]
            # returns the max probablitity
            print(actions[np.argmax(res)])
            predictions.append(np.argmax(res))

            # 3. Viz logic
            if np.unique(predictions[-10:])[0] == np.argmax(res):
                if res[np.argmax(res)] > threshold:

                    if len(sentence) > 0:
                        if actions[np.argmax(res)] != sentence[-1]:
                            sentence.append(actions[np.argmax(res)])
                    else:
                        sentence.append(actions[np.argmax(res)])

            if len(sentence) > 5:
                sentence = sentence[-5:]

            # Viz probabilities
            image = prob_viz(res, actions, image, colors)

        cv2.rectangle(image, (0, 0), (640, 40), (245, 117, 16), -1)
        cv2.putText(image, ' '.join(sentence), (3, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        # Show to screen
        cv2.imshow('OpenCV Feed', image)

        # Break gracefully
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()





