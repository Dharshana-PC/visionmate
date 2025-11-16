import os
import cv2
import torch
import openrouteservice
import pyttsx3
import speech_recognition as sr
from kivy.app import App
from kivy.clock import Clock
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.image import Image
from kivy.uix.button import Button
from kivy.graphics.texture import Texture
import numpy as np

# Initialize OpenRouteService API
ORS_API_KEY = "5b3ce3597851110001cf62480ce344ad5f544e458c2ed1cd23275a3b"
client = openrouteservice.Client(key=ORS_API_KEY)

# Load YOLOv5 model
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')

FOCAL_LENGTH = 700

class VisionAssistantApp(App):
    def build(self):
        self.capture = cv2.VideoCapture(0)
        self.image = Image()
        self.engine = pyttsx3.init()

        self.navigation_running = False

        layout = BoxLayout(orientation="vertical")
        layout.add_widget(self.image)

        self.btn_describe = Button(text="Describe Scene", size_hint=(1, 0.2))
        self.btn_describe.bind(on_press=self.describe_scene)
        layout.add_widget(self.btn_describe)

        self.btn_navigate = Button(text="Navigate", size_hint=(1, 0.2))
        self.btn_navigate.bind(on_press=self.start_navigation)
        layout.add_widget(self.btn_navigate)

        self.btn_exit = Button(text="Exit", size_hint=(1, 0.2))
        self.btn_exit.bind(on_press=self.stop_navigation)
        layout.add_widget(self.btn_exit)

        Clock.schedule_interval(self.update_frame, 1.0 / 15.0)
        return layout

    def update_frame(self, dt):
        ret, frame = self.capture.read()
        if ret:
            frame = cv2.flip(frame, 0)
            buf = frame.tobytes()
            texture = Texture.create(size=(frame.shape[1], frame.shape[0]), colorfmt='bgr')
            texture.blit_buffer(buf, colorfmt='bgr', bufferfmt='ubyte')
            self.image.texture = texture

    # ---------------------------
    # Detailed Scene Description
    # ---------------------------
    def describe_scene(self, instance):
        # Pause navigation temporarily
        was_running = self.navigation_running
        self.navigation_running = False

        ret, frame = self.capture.read()
        if not ret:
            return

        results = model(frame)
        df = results.pandas().xyxy[0]

        if df.empty:
            self.engine.say("No objects detected.")
            self.engine.runAndWait()
            return

        descriptions = []
        frame_width = frame.shape[1]

        for _, row in df.iterrows():
            name = row['name']

            # Position
            x_center = (row['xmin'] + row['xmax']) / 2
            if x_center < frame_width * 0.33:
                pos = "on the left"
            elif x_center > frame_width * 0.66:
                pos = "on the right"
            else:
                pos = "in front of you"

            # Size → approximate distance
            width = row['xmax'] - row['xmin']
            distance = int((FOCAL_LENGTH * 50) / width)

            if distance < 80:
                dist_text = "very near"
            elif distance < 150:
                dist_text = "near"
            else:
                dist_text = "far"

            descriptions.append(f"A {name} {pos}, it is {dist_text}.")

        final_sentence = " ".join(descriptions)

        self.engine.say(final_sentence)
        self.engine.runAndWait()

        # Resume navigation if it was running
        if was_running:
            self.navigation_running = True

    # ---------------------------
    # Navigation
    # ---------------------------
    def start_navigation(self, instance):
        if not self.navigation_running:
            self.navigation_running = True
            self.engine.say("Navigation started.")
            self.engine.runAndWait()
            Clock.schedule_interval(self.analyze_obstacles, 1.0)

    def analyze_obstacles(self, dt):
        if not self.navigation_running:
            return

        ret, frame = self.capture.read()
        if ret:
            results = model(frame)
            det = results.pandas().xyxy[0]

            if det.empty:
                self.engine.say("Path clear. Move forward.")
                self.engine.runAndWait()
                return

            det['width'] = det['xmax'] - det['xmin']
            det['distance'] = (FOCAL_LENGTH * 50) / det['width']
            nearest = det.loc[det['distance'].idxmin()]

            obj = nearest['name']
            dist = round(nearest['distance'] / 100, 2)

            x_center = (nearest['xmin'] + nearest['xmax']) / 2
            frame_width = frame.shape[1]
            angle = ((x_center - frame_width / 2) / frame_width) * 90

            direction = "left" if angle < 0 else "right"
            guidance = f"{obj} is {dist} meters away. Move {direction}."

            self.engine.say(guidance)
            self.engine.runAndWait()

    def stop_navigation(self, instance):
        self.navigation_running = False
        self.engine.say("Navigation stopped. Exiting.")
        self.engine.runAndWait()
        App.get_running_app().stop()


if __name__ == "__main__":
    VisionAssistantApp().run()
