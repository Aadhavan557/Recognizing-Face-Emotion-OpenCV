import cv2 
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model



alg = "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(alg)

model = "emotion_model.hdf5"
emotion_model = load_model(
    r"D:\aadhavan\PROJECTS\Recognizing_Face_Emotion\emotion_model.hdf5",
    compile=False)



emotion_labels = ['Angry','Sad','Neutral','Happy','Surprise','Fear','calm']

frame = cv2.VideoCapture(0) 

try:
    while True:
        ret,img = frame.read()
        if not ret:
              print("Camera not working")
              break
        grayImg = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(grayImg,1.3,5)
        
        for (x,y,w,h) in faces:
            # Extract Face Region
            face_roi = grayImg[y:y+h,x:x+w]

            if face_roi.size == 0:
                continue

            face_roi = cv2.resize(face_roi,(64,64))

            # Preprocess Face for Model
            face_roi = face_roi / 255.0
            face_roi = face_roi.astype('float32')
            face_roi = np.reshape(face_roi,(1,64,64,1))

            # Prediction 
            emotion_prediction = emotion_model.predict(face_roi)
            emotion = emotion_labels[np.argmax(emotion_prediction)]

            # Display Rectangle and Emotion Label
            cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)
            cv2.putText(img,emotion,(x,y-10),cv2.FONT_HERSHEY_SIMPLEX,0.9,(36,255,12),2)
        cv2.imshow('Emotion Recognition',img)
        key  = cv2.waitKey(1)
        if key == ord('q'):
            break
            
except Exception as e:
    print("Error :", e)    



finally:
    frame.release()
    cv2.destroyAllWindows()            

    