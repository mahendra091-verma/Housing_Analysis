from ultralytics import YOLO
from collections import Counter
import pandas as pd
import os
import warnings
import logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings("ignore")
import tensorflow as tf
tf.get_logger().setLevel(logging.ERROR)
import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)

DOOR_WINDOWS_MODEL="custom_object_detection_models/door_window_model_version_02.pt"

HOUSE_ITEMS_MODEL="custom_object_detection_models/house_hold_items_model_28_03_2025.pt"

CONST_ITEMS_MODEL="custom_object_detection_models/construction_status_model_version3.pt"

BASEMENT_ITEMS_MODEL="custom_object_detection_models/basement_detection_model_v2.pt"

PARTITION_ITEMS_MODEL="custom_object_detection_models/partition_model_version_1.pt"

CONST_ROOF_ITEMS_MODEL = "custom_object_detection_models/roof_slab_model_version_1.pt"

HOUSE_COMPLETE_MODEL = 'custom_object_detection_models/House_complete_version_3.pt'


def count_door_windows(image):
    model=YOLO(DOOR_WINDOWS_MODEL)
    results = model(image)

    # Check if results are a list (multiple results)
    if isinstance(results, list):
        results = results[0]  # Extract the first result if it's a list

    # Extract detections into a pandas DataFrame
    boxes = results.boxes.xywh.cpu().numpy()  # (x, y, width, height) format
    confidences = results.boxes.conf.cpu().numpy()  # confidence scores
    labels = results.boxes.cls.cpu().numpy()  # class labels (integer IDs)

    # Convert to DataFrame
    data = {
        'x_center': boxes[:, 0],
        'y_center': boxes[:, 1],
        'width': boxes[:, 2],
        'height': boxes[:, 3],
        'confidence': confidences,
        'class_id': labels,
        'class_name': [model.names[int(cls)] for cls in labels]
    }

    predictions_df = pd.DataFrame(data)

    # Filter for "door" and "window"
    filtered_predictions = predictions_df[predictions_df['class_name'].isin(['doors_count', 'windows_count'])]

    # Compute counts and average confidence in percentage
    summary = {
        'doors_count': int(filtered_predictions[filtered_predictions['class_name'] == 'doors_count'].shape[0]),
        'windows_count': int(filtered_predictions[filtered_predictions['class_name'] == 'windows_count'].shape[0]),
        'doors_confidence': str(round(
            filtered_predictions[filtered_predictions['class_name'] == 'doors_count']['confidence'].mean() * 100
        if not filtered_predictions[filtered_predictions['class_name'] == 'doors_count'].empty else 0.00,2))+"%",
        'windows_confidence': str(round(
            filtered_predictions[filtered_predictions['class_name'] == 'windows_count']['confidence'].mean() * 100
        if not filtered_predictions[filtered_predictions['class_name'] == 'windows_count'].empty else 0.00,2))+"%"
    }
    return summary

NEW_CLASS_MAPPING = {0: 'almirah', 1: 'bed', 2: 'bottle', 3: 'chair', 4: 'cooler', 5: 'cylinder', 6: 'dish_rack', 7: 'double_door', 8: 'fan', 9: 'frame', 10: 'jar', 11: 'lamp', 12
: 'mirror', 13: 'mixer', 14: 'pan', 15: 'plate', 16: 'refrigerators', 17: 'sewing_machine', 18: 'sofa', 19: 'stove', 20: 'table', 21: 'tool', 22: 'tv', 23: 'washing_machine', 24: 'watch', 25: 'water_can'}

def count_house_items_detections(image):
    """
    Perform object detection and count the occurrences of each class label.

    Args:
    - image: Input image for YOLOv8 model.
    - model: YOLOv8 model loaded using ultralytics.

    Returns:
    - A dictionary with labels as keys and their detection counts as values.
    """
    # Run model inference
    model = YOLO(HOUSE_ITEMS_MODEL)
    # Run model inference
    results = model(image, verbose=False, stream=False)
    # results = model(image)

    # Check if results are a list (handle multi-image case)
    if isinstance(results, list):
        results = results[0]  # Use the first result

    # Extract class labels from predictions
    labels = results.boxes.cls.cpu().numpy()  # Class IDs as integers
    confidences=results.boxes.conf.cpu().numpy()
    # Map class IDs to class names
    label_names = [NEW_CLASS_MAPPING[int(cls)] for cls, conf in zip(labels, confidences) if conf > 0.3]

    # Count occurrences of each detected class
    detected_counts = Counter(label_names)

    # Initialize all counts to 0
    full_counts = {label: 0 for label in NEW_CLASS_MAPPING.values()}

    # Update with detected counts
    full_counts.update(detected_counts)

    CLASS_MAPPING = {
        'ac':0,'almira':full_counts.get("almirah"),'bed':full_counts.get("bed"),'bottles':full_counts.get("bottle"),'chairs':full_counts.get("chair"),'cups':0,
        'cylinder':full_counts.get("cylinder"),'dish_rack':full_counts.get("dish_rack"),'fan':full_counts.get("fan"),'frame':full_counts.get("frame"),'hangers':0,
        'jar':full_counts.get("jar"),'jug':0,'ketly':0,'microwave':0,'mirror':full_counts.get("mirror"),'mixer':full_counts.get("mixer"),'pan':full_counts.get("pan"),
        'plates':full_counts.get("plate"),'refrigerator':full_counts.get("refrigerators"),'sofa':full_counts.get("sofa"),'spoon':0,'stove':full_counts.get("stove"),
        'table_lamp':full_counts.get("lamp"),'tables':full_counts.get("table"),'tools':full_counts.get("tool"),'tv':full_counts.get("tv"),'watch':full_counts.get("watch")
        ,'water_can':full_counts.get("water_can"),'sewing_machine':full_counts.get("sewing_machine"),'washing_machine':full_counts.get("washing_machine"),"cooler":full_counts.get("cooler"),"double_door":full_counts.get("double_door")
    }

    return CLASS_MAPPING

NEW_CONST_CLASSES={0: 'basement_complete', 1: 'empty_site', 2: 'lenter_complete', 3: 'roof_complete', 4: 'wall_complete'}

def construction_status_detections(image):
    """
    Perform object detection and count the occurrences of each class label.

    Args:
    - image: Input image for YOLOv8 model.
    - model: YOLOv8 model loaded using ultralytics.

    Returns:
    - A dictionary with labels as keys and their detection counts as values.
    """
    # Run model inference
    model = YOLO(CONST_ITEMS_MODEL)

    # Run model inference
    # results = model(image, verbose=False, stream=False)
    results = model(image)

    # Check if results are a list (handle multi-image case)
    if isinstance(results, list):
        results = results[0]  # Use the first result

    # Extract class labels from predictions
    labels = results.boxes.cls.cpu().numpy()  # Class IDs as integers
    confidences=results.boxes.conf.cpu().numpy()
    # Map class IDs to class names
    label_names = [NEW_CONST_CLASSES[int(cls)] for cls, conf in zip(labels, confidences) if conf > 0.3]

    # Count occurrences of each detected class
    detected_counts = Counter(label_names)

    # Initialize all counts to 0
    full_counts = {label: 0 for label in NEW_CONST_CLASSES.values()}

    # Update with detected counts
    full_counts.update(detected_counts)

    return full_counts

NEW_CONSTRUCTION_CLASSES={0: 'basement_complete', 1: 'empty_site', 2: 'lenter_complete', 3: 'roof_complete', 4: 'wall_complete'}
def construction_status_detections_only_two(image):
    """
    Perform object detection and count the occurrences of each class label.

    Args:
    - image: Input image for YOLOv8 model.
    - model: YOLOv8 model loaded using ultralytics.

    Returns:
    - A dictionary with labels as keys and their detection counts as values.
    """
    # Run model inference
    model = YOLO(CONST_ITEMS_MODEL)

    # Run model inference
    results = model(image, verbose=False, stream=False)
    # results = model(image)

    # Check if results are a list (handle multi-image case)
    if isinstance(results, list):
        results = results[0]  # Use the first result

    # Extract class labels from predictions
    labels = results.boxes.cls.cpu().numpy()  # Class IDs as integers
    confidences=results.boxes.conf.cpu().numpy()
    # Map class IDs to class names
    label_names = [NEW_CONSTRUCTION_CLASSES[int(cls)] for cls, conf in zip(labels, confidences) if conf > 0.25]

    # Count occurrences of each detected class
    detected_counts = Counter(label_names)

    # Initialize all counts to 0
    full_counts = {label: 0 for label in NEW_CONSTRUCTION_CLASSES.values()}
    # Update with detected counts
    full_counts.update(detected_counts)
    NEW_CLASS_MAPPING = {
        'basement_complete':full_counts.get("basement_complete"),'empty_site':full_counts.get("empty_site"),'wall_complete':full_counts.get("wall_complete"),
        "lenter_complete":full_counts.get("lenter_complete"),"roof_complete":full_counts.get("roof_complete")
    }

    return NEW_CLASS_MAPPING

NEW_BASEMENT_CLASSES={0: 'cement bed', 1: 'natural foundation', 2: 'partition', 3: 'pillars'}
def basement_detections_classes(image):
    """
    Perform object detection and count the occurrences of each class label.

    Args:
    - image: Input image for YOLOv8 model.
    - model: YOLOv8 model loaded using ultralytics.

    Returns:
    - A dictionary with labels as keys and their detection counts as values.
    """
    # Run model inference
    model = YOLO(BASEMENT_ITEMS_MODEL)

    # Run model inference
    results = model(image, verbose=False, stream=False)
    # results = model(image)

    # Check if results are a list (handle multi-image case)
    if isinstance(results, list):
        results = results[0]  # Use the first result

    # Extract class labels from predictions
    labels = results.boxes.cls.cpu().numpy()  # Class IDs as integers
    confidences = results.boxes.conf.cpu().numpy()
    # Map class IDs to class names
    label_names = [NEW_BASEMENT_CLASSES[int(cls)] for cls, conf in zip(labels, confidences) if conf > 0.25]

    # Count occurrences of each detected class
    detected_counts = Counter(label_names)

    # Initialize all counts to 0
    full_counts = {label: 0 for label in NEW_BASEMENT_CLASSES.values()}

    # Update with detected counts
    full_counts.update(detected_counts)

    NEW_CLASS_MAPPING = {
        'cement bed': full_counts.get("cement bed"),
        'natural foundation': full_counts.get("natural foundation"),
        'partition': full_counts.get("partition"), 'pillars': full_counts.get("pillars")
    }

    return NEW_CLASS_MAPPING

NEW_PARTITION_CLASSES={0:  'partition'}
def walling_partition_classes(image):
    """
    Perform object detection and count the occurrences of each class label.

    Args:
    - image: Input image for YOLOv8 model.
    - model: YOLOv8 model loaded using ultralytics.

    Returns:
    - A dictionary with labels as keys and their detection counts as values.
    """
    # Run model inference
    model = YOLO(PARTITION_ITEMS_MODEL)

    # Run model inference
    results = model(image, verbose=False, stream=False)
    # results = model(image)

    # Check if results are a list (handle multi-image case)
    if isinstance(results, list):
        results = results[0]  # Use the first result

    # Extract class labels from predictions
    labels = results.boxes.cls.cpu().numpy()  # Class IDs as integers
    confidences = results.boxes.conf.cpu().numpy()
    # Map class IDs to class names
    label_names = [NEW_PARTITION_CLASSES[int(cls)] for cls, conf in zip(labels, confidences) if conf > 0.25]

    # Count occurrences of each detected class
    detected_counts = Counter(label_names)

    # Initialize all counts to 0
    full_counts = {label: 0 for label in NEW_PARTITION_CLASSES.values()}

    # Update with detected counts
    full_counts.update(detected_counts)

    NEW_CLASS_MAPPING = {

        'partition': full_counts.get("partition"),
    }

    return NEW_CLASS_MAPPING

NEW_SLAB_CLASSES={0: 'lenter_complete', 1: 'roof_complete', 2: 'wall_complete'}
def construction_status_detections_only_slab(image):
    """
    Perform object detection and count the occurrences of each class label.

    Args:
    - image: Input image for YOLOv8 model.
    - model: YOLOv8 model loaded using ultralytics.

    Returns:
    - A dictionary with labels as keys and their detection counts as values.
    """
    # Run model inference
    model = YOLO(CONST_ROOF_ITEMS_MODEL)
    # print(model.names)
    # Run model inference
    results = model(image, verbose=False, stream=False)
    # results = model(image)

    # Check if results are a list (handle multi-image case)
    if isinstance(results, list):
        results = results[0]  # Use the first result

    # Extract class labels from predictions
    labels = results.boxes.cls.cpu().numpy()  # Class IDs as integers
    confidences=results.boxes.conf.cpu().numpy()
    # Map class IDs to class names
    label_names = [NEW_SLAB_CLASSES[int(cls)] for cls, conf in zip(labels, confidences) if conf > 0.25]

    # Count occurrences of each detected class
    detected_counts = Counter(label_names)

    # Initialize all counts to 0
    full_counts = {label: 0 for label in NEW_SLAB_CLASSES.values()}
    # Update with detected counts
    full_counts.update(detected_counts)
    NEW_CLASS_MAPPING = {
        'wall_complete':full_counts.get("wall_complete"),"lenter_complete":full_counts.get("lenter_complete"),"roof_complete":full_counts.get("roof_complete")
    }

    return NEW_CLASS_MAPPING

# NEW_HOUSE_COMPLETE_CLASSES={0: 'Door', 1: 'House_complete', 2: 'House_incomplete', 3: 'whitewash_complete', 4: 'whitewash_incomplete'}
# NEW_HOUSE_COMPLETE_CLASSES={0: 'Door', 1: 'House_complete', 2: 'House_incomplete', 3: 'cement_floor', 4: 'cladding_of_tiles', 5: 'false_ceiling', 6: 'granite', 7: 'marble', 8: 'shahabad_stone', 9: 'tiles', 10: 'whitewash_complete', 11: 'whitewash_incomplete'}
#
# def house_complete_status(image):
#     """
#     Perform object detection and count the occurrences of each class label.
#
#     Args:
#     - image: Input image for YOLOv8 model.
#     - model: YOLOv8 model loaded using ultralytics.
#
#     Returns:
#     - A dictionary with labels as keys and their detection counts as values.
#     """
#     # Run model inference
#     model = YOLO(HOUSE_COMPLETE_MODEL)
#
#     results = model(image, verbose=False, stream=False)
#
#
#     # Check if results are a list (handle multi-image case)
#     if isinstance(results, list):
#         results = results[0]  # Use the first result
#
#     # Extract class labels from predictions
#     labels = results.boxes.cls.cpu().numpy()  # Class IDs as integers
#
#     confidences=results.boxes.conf.cpu().numpy()
#     # Map class IDs to class names
#     label_names = [NEW_HOUSE_COMPLETE_CLASSES[int(cls)] for cls, conf in zip(labels, confidences) if conf > 0.40]
#
#     # Count occurrences of each detected class
#     detected_counts = Counter(label_names)
#
#     # Initialize all counts to 0
#     full_counts = {label: 0 for label in NEW_HOUSE_COMPLETE_CLASSES.values()}
#     # Update with detected counts
#     full_counts.update(detected_counts)
#     NEW_CLASS_MAPPING ={
#         'door':full_counts.get("Door"),'house_complete':full_counts.get("House_complete"),'house_incomplete':full_counts.get("House_incomplete"),
#         "whitewash_complete":full_counts.get("whitewash_complete"),"whitewash_incomplete":full_counts.get("whitewash_incomplete")
#     }
#
#     return NEW_CLASS_MAPPING




from ultralytics import YOLO
from collections import Counter


NEW_HOUSE_COMPLETE_CLASSES = {
    0: 'Door',
    1: 'House_complete',
    2: 'House_incomplete',
    3: 'cement_floor',
    4: 'cladding_of_tiles',
    5: 'false_ceiling',
    6: 'granite',
    7: 'marble',
    8: 'shahabad_stone',
    9: 'tiles',
    10: 'whitewash_complete',
    11: 'whitewash_incomplete'
}


# =========================================================
# LOAD MODEL ONLY ONCE
# =========================================================
house_complete_model = YOLO(HOUSE_COMPLETE_MODEL)


def house_complete_status(image):
    """
    Perform object detection and return count and
    confidence values for each detected class.
    """

    # Use already loaded model
    results = house_complete_model(
        image,
        verbose=False,
        stream=False
    )

    # Check if results is a list
    if isinstance(results, list):
        results = results[0]

    # Extract class IDs and confidence
    labels = results.boxes.cls.cpu().numpy()
    confidences = results.boxes.conf.cpu().numpy()

    # Initialize all classes
    full_counts = {
        label: {
            "count": 0,
            "confidence": []
        }
        for label in NEW_HOUSE_COMPLETE_CLASSES.values()
    }

    # Process detections
    for cls, conf in zip(labels, confidences):

        if conf > 0.40:

            class_name = NEW_HOUSE_COMPLETE_CLASSES[int(cls)]

            # Increase count
            full_counts[class_name]["count"] += 1

            # Add confidence
            full_counts[class_name]["confidence"].append(
                round(float(conf), 4)
            )

    return full_counts