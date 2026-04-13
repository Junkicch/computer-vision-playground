import mediapipe as mp
import os

# Configuration for Detectors
BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

try:
    # Detector de Mãos
    hand_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
        running_mode=VisionRunningMode.VIDEO, num_hands=2
    )
    hand_detector = mp.tasks.vision.HandLandmarker.create_from_options(hand_options)

    # Detector de Objetos (Pessoas, Objetos do cotidiano)
    obj_options = mp.tasks.vision.ObjectDetectorOptions(
        base_options=BaseOptions(model_asset_path='object_detector.task'),
        running_mode=VisionRunningMode.VIDEO, score_threshold=0.5
    )
    obj_detector = mp.tasks.vision.ObjectDetector.create_from_options(obj_options)
    print("Sistemas de IA inicializados com sucesso!")
except Exception as e:
    print(f"Erro na inicialização dos modelos: {e}")
