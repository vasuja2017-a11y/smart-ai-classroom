import cv2
import mediapipe as mp
import numpy as np
import os
import math
import time
import smtplib
import threading
import winsound

from email.mime.text import MIMEText


# ============================================================
# SETTINGS
# ============================================================

FACE_FOLDER = "student_faces"

CAMERA_INDEX = 0

RECOGNITION_THRESHOLD = 0.35

SLEEPING_EYE_THRESHOLD = 0.012

EATING_HAND_DISTANCE = 0.13

EMAIL_REPEAT_SECONDS = 30

SOUND_REPEAT_SECONDS = 3


# ============================================================
# GMAIL SETTINGS
# ============================================================
# Use a Gmail APP PASSWORD.
# Keep these details private.

SENDER_EMAIL = "kankanalaharshavardhini3@gmail.com"

RECEIVER_EMAIL = "vasuja2017@gmail.com"

SENDER_PASSWORD = "yktc weog zytk crxi"


# ============================================================
# CREATE STUDENT FOLDER
# ============================================================

os.makedirs(FACE_FOLDER, exist_ok=True)


# ============================================================
# MEDIAPIPE
# ============================================================

mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands


face_mesh = mp_face.FaceMesh(
    static_image_mode=False,
    max_num_faces=10,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=10,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ============================================================
# LAPTOP SOUND ALERT
# ============================================================

def alert_sound():

    try:

        winsound.Beep(
            1000,
            500
        )

    except Exception:

        pass


# ============================================================
# EMAIL
# ============================================================

def send_email(student, activity):

    try:

        message = MIMEText(
            "AI CLASSROOM ALERT\n\n"
            "Student: " + student + "\n"
            "Activity: " + activity + "\n"
            "Attendance: PRESENT\n"
        )

        message["Subject"] = (
            "AI Classroom Alert - " + student
        )

        message["From"] = SENDER_EMAIL
        message["To"] = RECEIVER_EMAIL

        with smtplib.SMTP(
            "smtp.gmail.com",
            587,
            timeout=10
        ) as server:

            server.starttls()

            server.login(
                SENDER_EMAIL,
                SENDER_PASSWORD
            )

            server.sendmail(
                SENDER_EMAIL,
                RECEIVER_EMAIL,
                message.as_string()
            )

        print("EMAIL SENT")

    except Exception:

        print("EMAIL FAILED")


def send_email_background(student, activity):

    thread = threading.Thread(
        target=send_email,
        args=(student, activity),
        daemon=True
    )

    thread.start()


# ============================================================
# FACE VECTOR
# ============================================================

def get_vector(face):

    points = []

    for landmark in face.landmark:

        points.append([
            landmark.x,
            landmark.y,
            landmark.z
        ])

    points = np.array(
        points,
        dtype=np.float32
    )

    nose = points[1].copy()

    points = points - nose

    scale = np.linalg.norm(
        points[33]
    )

    if scale > 0:

        points = points / scale

    return points.flatten()


# ============================================================
# FACE COMPARISON
# ============================================================

def compare_faces(v1, v2):

    if v1 is None or v2 is None:

        return 999

    if len(v1) != len(v2):

        return 999

    return np.mean(
        np.abs(v1 - v2)
    )


# ============================================================
# REGISTER STUDENT
# ============================================================

def register_student():

    print()
    print("================================")
    print("       REGISTER STUDENT")
    print("================================")

    name = input(
        "Enter student name: "
    ).strip()

    if name == "":

        print("Invalid name.")

        return

    folder = os.path.join(
        FACE_FOLDER,
        name
    )

    os.makedirs(
        folder,
        exist_ok=True
    )

    camera = cv2.VideoCapture(
        CAMERA_INDEX
    )

    if not camera.isOpened():

        print("Camera error.")

        return

    print()
    print("Look at the camera.")
    print("Press SPACE to register ONE photo.")
    print("Press Q to cancel.")

    while True:

        success, frame = camera.read()

        if not success:

            print("Could not read camera.")

            break

        frame = cv2.flip(
            frame,
            1
        )

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        result = face_mesh.process(
            rgb
        )

        cv2.putText(
            frame,
            "SPACE = REGISTER",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "Register",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == 32:

            if result.multi_face_landmarks:

                path = os.path.join(
                    folder,
                    "1.jpg"
                )

                cv2.imwrite(
                    path,
                    frame
                )

                print()
                print("REGISTERED:", name)

                break

            else:

                print(
                    "FACE NOT DETECTED"
                )

        elif key == ord("q"):

            break

    camera.release()

    cv2.destroyAllWindows()


# ============================================================
# LOAD STUDENTS
# ============================================================

def load_students():

    students = {}

    print("Loading students...")

    for name in os.listdir(
        FACE_FOLDER
    ):

        folder = os.path.join(
            FACE_FOLDER,
            name
        )

        if not os.path.isdir(folder):

            continue

        path = os.path.join(
            folder,
            "1.jpg"
        )

        if not os.path.exists(path):

            continue

        image = cv2.imread(
            path
        )

        if image is None:

            continue

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        result = face_mesh.process(
            rgb
        )

        if result.multi_face_landmarks:

            face = (
                result.multi_face_landmarks[0]
            )

            students[name] = get_vector(
                face
            )

    return students


# ============================================================
# RECOGNIZE STUDENT
# ============================================================

def recognize(face, students):

    current = get_vector(
        face
    )

    best_name = "Unknown"

    best_distance = 999

    for name, vector in students.items():

        d = compare_faces(
            current,
            vector
        )

        if d < best_distance:

            best_distance = d
            best_name = name

    if best_distance <= RECOGNITION_THRESHOLD:

        return best_name

    return "Unknown"


# ============================================================
# EYE DETECTION
# ============================================================

def eye_value(face):

    left = abs(
        face.landmark[159].y -
        face.landmark[145].y
    )

    right = abs(
        face.landmark[386].y -
        face.landmark[374].y
    )

    return (
        left + right
    ) / 2


# ============================================================
# EATING DETECTION
# ============================================================

def hand_near_mouth(
    face,
    hand_list
):

    if not hand_list:

        return False

    mouth = face.landmark[13]

    for hand in hand_list:

        for point in hand.landmark:

            d = math.sqrt(
                (point.x - mouth.x) ** 2 +
                (point.y - mouth.y) ** 2
            )

            if d < EATING_HAND_DISTANCE:

                return True

    return False


# ============================================================
# ACTIVITY DETECTION
# ============================================================

def detect_activity(
    face,
    hand_list
):

    if eye_value(face) < SLEEPING_EYE_THRESHOLD:

        return "SLEEPING"

    if hand_near_mouth(
        face,
        hand_list
    ):

        return "EATING"

    return "PRESENT"


# ============================================================
# SMART CLASS
# ============================================================

def smart_class():

    students = load_students()

    if not students:

        print()
        print("NO STUDENTS REGISTERED")
        print("Choose REGISTER first.")

        return

    print()
    print("================================")
    print("       SMART CLASS STARTED")
    print("================================")
    print("Press Q to exit.")
    print()

    camera = cv2.VideoCapture(
        CAMERA_INDEX
    )

    if not camera.isOpened():

        print("Camera error.")

        return

    attendance = set()

    last_email = {}

    last_sound_time = {}

    while True:

        success, frame = camera.read()

        if not success:

            break

        frame = cv2.flip(
            frame,
            1
        )

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        face_result = face_mesh.process(
            rgb
        )

        hand_result = hands.process(
            rgb
        )

        if hand_result.multi_hand_landmarks:

            hand_list = (
                hand_result.multi_hand_landmarks
            )

        else:

            hand_list = []


        # ====================================================
        # NO FACE
        # ====================================================

        if not face_result.multi_face_landmarks:

            cv2.putText(
                frame,
                "NO FACE DETECTED",
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )


        # ====================================================
        # PROCESS FACES
        # ====================================================

        if face_result.multi_face_landmarks:

            for face in (
                face_result.multi_face_landmarks
            ):

                name = recognize(
                    face,
                    students
                )

                activity = detect_activity(
                    face,
                    hand_list
                )


                # =================================================
                # RECOGNIZED STUDENT
                # =================================================

                if name != "Unknown":

                    attendance.add(name)

                    text = (
                        name +
                        " - " +
                        activity +
                        " - PRESENT"
                    )


                    # =============================================
                    # SOUND ALERT
                    # =============================================

                    if activity in (
                        "SLEEPING",
                        "EATING"
                    ):

                        now = time.time()

                        previous_sound = (
                            last_sound_time.get(
                                name,
                                0
                            )
                        )

                        if (
                            now - previous_sound
                            >= SOUND_REPEAT_SECONDS
                        ):

                            alert_sound()

                            last_sound_time[
                                name
                            ] = now


                        # =========================================
                        # EMAIL ALERT
                        # =========================================

                        previous_email = (
                            last_email.get(
                                name,
                                0
                            )
                        )

                        if (
                            now - previous_email
                            >= EMAIL_REPEAT_SECONDS
                        ):

                            send_email_background(
                                name,
                                activity
                            )

                            last_email[
                                name
                            ] = now

                    else:

                        text = (
                            name +
                            " - PRESENT"
                        )


                else:

                    text = (
                        "Unknown - " +
                        activity
                    )


                # =================================================
                # FACE BOX
                # =================================================

                h, w, _ = frame.shape

                xs = [
                    int(
                        p.x * w
                    )
                    for p in face.landmark
                ]

                ys = [
                    int(
                        p.y * h
                    )
                    for p in face.landmark
                ]

                x1 = max(
                    0,
                    min(xs) - 20
                )

                y1 = max(
                    0,
                    min(ys) - 20
                )

                x2 = min(
                    w - 1,
                    max(xs) + 20
                )

                y2 = min(
                    h - 1,
                    max(ys) + 20
                )


                # =================================================
                # DRAW BOX
                # =================================================

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )


                # =================================================
                # DISPLAY
                # =================================================

                cv2.putText(
                    frame,
                    text,
                    (
                        x1,
                        max(
                            30,
                            y1 - 10
                        )
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2
                )


        # ====================================================
        # TITLE
        # ====================================================

        cv2.putText(
            frame,
            "AI SMART CLASS",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Q = EXIT",
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )


        # ====================================================
        # SHOW CAMERA
        # ====================================================

        cv2.imshow(
            "AI Smart Class",
            frame
        )


        # ====================================================
        # QUIT
        # ====================================================

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            break


    # ========================================================
    # CLEAN UP CAMERA
    # ========================================================

    camera.release()

    cv2.destroyAllWindows()


    # ========================================================
    # ATTENDANCE
    # ========================================================

    print()
    print("================================")
    print("          ATTENDANCE")
    print("================================")

    for name in students:

        if name in attendance:

            print(
                name +
                " - PRESENT"
            )

        else:

            print(
                name +
                " - ABSENT"
            )

    print("================================")


# ============================================================
# MAIN MENU
# ============================================================

while True:

    print()
    print("================================")
    print("       AI CLASSROOM SYSTEM")
    print("================================")

    print("1. REGISTER")
    print("2. SMART CLASS")
    print("3. EXIT")

    print("================================")

    choice = input(
        "Enter choice: "
    ).strip()


    if choice == "1":

        register_student()


    elif choice == "2":

        smart_class()


    elif choice == "3":

        print()
        print("PROGRAM EXITED.")
        break


    else:

        print(
            "INVALID CHOICE"
        )


# ============================================================
# FINAL CLEANUP
# ============================================================

face_mesh.close()

hands.close()