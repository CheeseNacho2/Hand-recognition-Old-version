import cv2
from picamera2 import Picamera2
import mediapipe as mp
import math

frame_width = 640
frame_height = 480

camera = Picamera2()
camera.configure(camera.create_preview_configuration(main={"format": 'RGB888', "size": (frame_width, frame_height)}))
camera.start()

mp_hands = mp.solutions.hands
hand_finder = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

#TODO wrist/hand points angle
fingers_indices = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
    [17, 18, 19, 20]]

def length(v):
    return math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

class Hand:
    def __init__(self, landmarks):
        self.landmarks = landmarks
        self.landmark_coords = []
        for id, lm in enumerate(self.landmarks.landmark):
            self.landmark_coords.append([lm.x, lm.y, lm.z])
        
    def draw_landmarks(self, img):
        mp_draw.draw_landmarks(img, self.landmarks, mp_hands.HAND_CONNECTIONS)
        
    def evaluate_finger(self, finger_index, draw_indicator=False, img=None):
        finger_landmarks = []
        for lm_id in fingers_indices[finger_index]:
            finger_landmarks.append(self.landmark_coords[lm_id])
        
        vectors = []
        for i in range(len(finger_landmarks) - 1):
            b = finger_landmarks[i+1]
            a = finger_landmarks[i]
            
            a_b = [
                b[0] - a[0],
                b[1] - a[1],
                b[2] - a[2]
                ]
            
            invMag = 1 / length(a_b)
            a_b[0] *= invMag
            a_b[1] *= invMag
            a_b[2] *= invMag
            
            vectors.append(a_b)
            
        angles = []
        for i in range(len(vectors) - 1):
            dot_product = dot(vectors[i+1], vectors[i])
            angles.append(math.acos(dot_product))
        
        finger_on = math.degrees(angles[0]) < 60
        
        if finger_index == 0: # thumb
            finger_on = math.degrees(angles[1]) < 45
    
        if draw_indicator:
            h, w, c = img.shape
            tip = finger_landmarks[len(finger_landmarks) - 1]
            cx, cy = int(tip[0] * w), int(tip[1] * h)
            if finger_on:
                col = (0, 255, 0)
            else:
                col = (0, 0, 255)
                
            cv2.circle(img, (cx, cy), 10, col, cv2.FILLED)
   
        return finger_on
        
def find_hands(img):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hand_finder.process(img_rgb)
    
    hands = []
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            hands.append(Hand(hand_landmarks))
            
    return hands

while True:
    frame = camera.capture_array()
    frame = cv2.flip(frame, 1)
    
    hands = find_hands(frame)
        
    if len(hands) > 0:
        count = 0
        for hand in hands:
            hand.draw_landmarks(frame)
            for finger_index in range(5):
                if hand.evaluate_finger(finger_index, True, frame):
                    count += 1
                    
        cv2.rectangle(frame, (10, 10), (100, 70), (0, 0, 255), cv2.FILLED)  # Draw a rectangle
        cv2.putText(frame, f"Count: {count}", (34, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)

    
    cv2.imshow("Frame", frame)

    if cv2.waitKey(1) & 0xFF == ord('x'):
        break

cv2.destroyAllWindows()