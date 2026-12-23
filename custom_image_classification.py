from ultralytics import YOLO
import numpy as np
import os
import warnings
import logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings("ignore")
import tensorflow as tf
tf.get_logger().setLevel(logging.ERROR)
import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)

FLOORING_TYPES_MODEL = "custom_classification_models/flooring_type_model1.h5"

# YOLOv8 Models Path
YOLO_ROOF_TYPE_EXCEPTION_MODEL="custom_classification_models/roof_model_exception_2nd.pt"
YOLO_ROOF_TYPE_MODEL = "custom_classification_models/roof_type_yolov8_model6.pt"
YOLO_WALL_TYPE_MODEL = "custom_classification_models/wall_type_yolov8model_version3.pt"
YOLO_CONST_TYPE_MODEL = "custom_classification_models/construction_status_model.pt"

# Label dictionaries
class_flooringtypes_labels = {0: 'cement_floor', 1: 'mud_floor', 2: 'tiled_floor'}

def load_tf_model(classify_model):
    return tf.keras.models.load_model(classify_model)

def load_yolov8_model(classify_model):
    return YOLO(classify_model)

def tf_flooring_type_result(image_data):
    model = load_tf_model(FLOORING_TYPES_MODEL)
    pred = model.predict(image_data,verbose=False)
    class_id = np.argmax(pred, axis=1)[0]
    return {
        "predicted_class_index": int(class_id),
        "predicted_label": class_flooringtypes_labels[class_id],
        "confidence": f"{np.max(pred) * 100:.2f}%"
    }


def yolo_rooftype_result(image_data):
    model = load_yolov8_model(YOLO_ROOF_TYPE_MODEL)
    results = model(image_data, verbose=False)
    predictions = results[0].probs
    class_id = predictions.top1
    max_conf = predictions.top1conf.item()
    class_name = model.names[class_id]

    if round(max_conf, 1) > 0.5:
        return {
            #"predicted_class_index": int(class_id),
            "predicted_label": class_name,
            "confidence": f"{max_conf * 100:.2f}%"
        }
    else:
        return {
            #"predicted_class_index": "nothing found",
            "predicted_label": "nothing found",
            "confidence": "0.0%"
        }

def yolo_rooftype_exception_result(image_data):
    model = load_yolov8_model(YOLO_ROOF_TYPE_EXCEPTION_MODEL)
    results = model(image_data, verbose=False)
    predictions = results[0].probs
    class_id = predictions.top1
    max_conf = predictions.top1conf.item()
    class_name = model.names[class_id]
    # print(model.names)
    if round(max_conf, 1) > 0.5:
        return {
            #"predicted_class_index": int(class_id),
            "predicted_label": class_name,
            "confidence": f"{max_conf * 100:.2f}%"
        }
    else:
        return {
            #"predicted_class_index": "nothing found",
            "predicted_label": "nothing found",
            "confidence": "0.0%"
        }

def yolo_walltype_result(image_data):
    model = load_yolov8_model(YOLO_WALL_TYPE_MODEL)
    results = model(image_data, verbose=False)
    predictions = results[0].probs
    class_id = predictions.top1
    max_conf = predictions.top1conf.item()
    class_name = model.names[class_id]
    # print(model.names)
    if round(max_conf, 1) > 0.5:
        return {
            "predicted_class_index": int(class_id),
            "predicted_label": class_name,
            "confidence": f"{max_conf * 100:.2f}%"
        }
    else:
        return {
            "predicted_class_index": "nothing found",
            "predicted_label": "nothing found",
            "confidence": "0.0%"
        }


def yolo_consttype_result(image_data):
    model = load_yolov8_model(YOLO_CONST_TYPE_MODEL)
    results = model(image_data, verbose=False)
    # results = model(image_data)
    predictions = results[0].probs
    class_id = predictions.top1
    max_conf = predictions.top1conf.item()
    class_name = model.names[class_id]

    if round(max_conf, 1) > 0.5:
        return {
            "predicted_class_index": int(class_id),
            "predicted_label": class_name,
            "confidence": f"{max_conf * 100:.2f}%"
        }
    else:
        return {
            "predicted_class_index": "nothing found",
            "predicted_label": "nothing found",
            "confidence": "0.0%"
        }