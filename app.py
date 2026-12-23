import os
import warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings("ignore")
import asyncio
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
from io import BytesIO
import requests
from pydantic import BaseModel
import base64
from PIL import Image,UnidentifiedImageError
from tensorflow.keras.preprocessing.image import img_to_array
from fastapi.responses import JSONResponse
import pathlib
from custom_object_detection import *
from custom_image_classification import *
from datetime import datetime
import json
import tensorflow as tf
tf.get_logger().setLevel(logging.ERROR)
import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)
from typing import List, Optional
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

# Initialize FastAPI
app = FastAPI()

#----------------------Main Folder----------------------
HOUSE_DETAILS_FOLDER = "house_details_images"
INTERNAL_DETAILS_FOLDER = "internal_house_details_images"
HOUSE_DETAILS_PHASE_TWO_FOLDER="house_details_phase_two_images"
HOUSE_API_FOLDER="house_api"
HOUSE_DETAILS_STAGE3_FOLDER = "house_details_stage3_images"
HOUSE_DETAILS_STAGE_SLAB_FOLDER = "house_details_stage_slab_images"
HOUSE_DETAILS_STAGE_BL_FOLDER = "house_details_stagebl_images"
MATCHED_IMAGES_FOLDER = "match_images"
HOUSE_DETAILS_STAGEBL_PLUS_FOLDER = "house_details_stagebl_plus"
HOUSE_COMPLETE_FOLDER = "house_complete"
HOUSE_API_FOLDER_v3="house_api_v3"

os.makedirs(HOUSE_DETAILS_STAGEBL_PLUS_FOLDER, exist_ok=True)
os.makedirs(HOUSE_DETAILS_FOLDER, exist_ok=True)
os.makedirs(INTERNAL_DETAILS_FOLDER, exist_ok=True)
os.makedirs(HOUSE_DETAILS_PHASE_TWO_FOLDER,exist_ok=True)
os.makedirs(HOUSE_API_FOLDER,exist_ok=True)
os.makedirs(HOUSE_DETAILS_STAGE3_FOLDER,exist_ok=True)
os.makedirs(HOUSE_DETAILS_STAGE_SLAB_FOLDER,exist_ok=True)
os.makedirs(HOUSE_DETAILS_STAGE_BL_FOLDER,exist_ok=True)
os.makedirs(MATCHED_IMAGES_FOLDER, exist_ok=True)
os.makedirs(HOUSE_DETAILS_STAGEBL_PLUS_FOLDER, exist_ok=True)
os.makedirs(HOUSE_COMPLETE_FOLDER, exist_ok=True)
os.makedirs(HOUSE_API_FOLDER_v3,exist_ok=True)
#-------------------------------------------------------------

# -------------------Exception Folder--------------------------
HOUSE_DETAILS_STAGE3_EXCEPTION_FOLDER = "house_details_stage3_images/stage3_exception"
HOUSE_DETAILS_STAGE_SLAB_EXCEPTION_FOLDER = "house_details_stage_slab_images/stage_slab_exception"
HOUSE_DETAILS_STAGE_BL_EXCEPTION_FOLDER = "house_details_stagebl_images/stagebl_exception"
HOUSE_DETAILS_PHASE_TWO_EXCEPTION_FOLDER="house_details_phase_two_images/phase_two_exception"
HOUSE_DETAILS_STAGEBL_PLUS_FOLDER_EXC = "house_details_stagebl_plus/house_details_stagebl_plus_exc"
HOUSE_COMPLETE_EXC_FOLDER = "house_complete/house_complete_exe"

os.makedirs(HOUSE_DETAILS_STAGE3_EXCEPTION_FOLDER, exist_ok=True)
os.makedirs(HOUSE_DETAILS_STAGE_SLAB_EXCEPTION_FOLDER, exist_ok=True)
os.makedirs(HOUSE_DETAILS_STAGE_BL_EXCEPTION_FOLDER, exist_ok=True)
os.makedirs(HOUSE_DETAILS_PHASE_TWO_EXCEPTION_FOLDER, exist_ok=True)
os.makedirs(HOUSE_DETAILS_STAGEBL_PLUS_FOLDER_EXC, exist_ok=True)
os.makedirs(HOUSE_COMPLETE_EXC_FOLDER, exist_ok=True)
#------------------------------------------------------------------

def generate_unique_id(input_type,client_id):
    """Generate a unique ID based on input type and current timestamp."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = f"{input_type}_{timestamp}_{client_id}"
    return unique_id

def save_image(image, folder, unique_id):
    """Save an image to the specified folder with a unique ID."""
    file_path = os.path.join(folder, f"{unique_id}.png")
    image.save(file_path)
    return file_path

def save_json_response(response,folder,unique_id):
    file_path=os.path.join(folder,f"{unique_id}.json")
    with open(file_path,"w") as file:
        json.dump(response,file,indent=4)
    return file_path

# Helper Functions
def preprocess_image(image):
    """Resize and normalize image for model input."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize((224, 224))
    image_array = img_to_array(image) / 255.0
    return np.expand_dims(image_array, axis=0)

def load_image_from_base64(base64_data):
    """Decode base64 string into an image."""
    try:
        header, encoded = base64_data.split(",", 1) if "," in base64_data else ("", base64_data)
        image_data = base64.b64decode(encoded)
        return Image.open(BytesIO(image_data))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid Base64 image data.")

def load_image_from_url(url):
    """Download image from URL."""
    try:
        response = requests.get(url)
        response.raise_for_status()
        return Image.open(BytesIO(response.content))
    except requests.RequestException:
        raise HTTPException(status_code=400, detail=f"Invalid Url of image.")

@app.get("/")
async def root():
    return {"Status": "Server is up and running."}


@app.post("/house_details/")
async def predict_image(
        beneficiary_id:str=Form(None),
        file: UploadFile = File(None),
        url: str = Form(None),
        base64_data: str = Form(None),
        surveyor_roof_type:str=Form(None),
        surveyor_wall_type:str=Form(None),
        application_id:str=Form(None),
):
    try:

        if not (file or url or base64_data):
            raise HTTPException(status_code=400, detail="Provide exactly one of 'file', 'url', or 'base64_data'.")
        # Ensure only one input type is provided
        # if sum([bool(file), bool(url), bool(base64_data)]) != 1:
        #     raise HTTPException(status_code=400, detail="Provide exactly one of 'file', 'url', or 'base64_data'.")

        if not beneficiary_id or not beneficiary_id.strip():
            raise HTTPException(status_code=400, detail="Missing 'beneficiary_id'.")

        # Load the image from the appropriate input
        if file:
            image_bytes = await file.read()
            if not image_bytes:
                raise HTTPException(status_code=400, detail="invalid image file.")
            image = Image.open(BytesIO(image_bytes))
            input_type ="file"
            unique_id = generate_unique_id(input_type,beneficiary_id)

        elif url:
            if not url.strip():
                raise HTTPException(status_code=400, detail="invalid image url.")
            image = load_image_from_url(url)
            input_type = "url"
            unique_id = generate_unique_id(input_type,beneficiary_id)

        elif base64_data:
            if not base64_data.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data.")

            image = load_image_from_base64(base64_data)
            input_type = "base64_image"
            unique_id = generate_unique_id(input_type,beneficiary_id)
        # Preprocess the image
        house_type_dict = dict()

        rooftype_data = yolo_rooftype_result(image)

        walltype_data = yolo_walltype_result(image)

        if rooftype_data.get("predicted_class_index")!="nothing found" and walltype_data.get("predicted_class_index")!="nothing found":

            house_type_dict["predicted_class_index"]=2

        elif (rooftype_data.get("predicted_class_index")=="nothing found" and walltype_data.get("predicted_class_index")!="nothing found") or (rooftype_data.get("predicted_class_index")!="nothing found" and walltype_data.get("predicted_class_index")=="nothing found"):

            house_type_dict["predicted_class_index"] = 1

        else:

            house_type_dict["predicted_class_index"] = 0

        predicted_label=f"{rooftype_data.get('predicted_label')} with {walltype_data.get('predicted_label')}"
        house_type_dict["predicted_label"] = predicted_label.replace("_"," ")

        house_type_dict["confidence"]=f"{round((float(rooftype_data.get('confidence')[:-1])+float(walltype_data.get('confidence')[:-1]))/2,2)}%"


        doorwindow_res=count_door_windows(image)

        # Construct response
        response = {
            "filename": file.filename if file else None,
            "input_type": "file" if file else "url" if url else "base64",
            "beneficiary_id":beneficiary_id,
            "surveyor_roof_type":surveyor_roof_type,
            "surveyor_wall_type":surveyor_wall_type,
            "application_id":application_id,
            "house_type": house_type_dict,
            "wall_type":walltype_data,
            "roof_type":rooftype_data,
            "door_windows": doorwindow_res,
        }

        save_image(image, HOUSE_DETAILS_FOLDER, unique_id)
        save_json_response(response,HOUSE_DETAILS_FOLDER, unique_id)

        # print("External record Added into database.")

        return JSONResponse(content=response)

    except HTTPException as http_exc:
        # Re-raise expected HTTP errors
        raise http_exc
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail="Something Went wrong.")


@app.post("/internal_house_details/")
async def predict_hdetails(
        beneficiary_id:str=Form(None),
        file: UploadFile = File(None),
        url: str = Form(None),
        base64_data: str = Form(None),
        surveyor_roof_type:str=Form(None),
        surveyor_wall_type:str=Form(None),
        application_id:str=Form(None),
):
    try:
        # Ensure only one input type is provided
        if not (file or url or base64_data):
            raise HTTPException(status_code=400, detail="Provide exactly one of 'file', 'url', or 'base64_data'.")

        if not beneficiary_id or not beneficiary_id.strip():
            raise HTTPException(status_code=400, detail="Missing 'beneficiary_id'.")
        # Load the image from the appropriate input
        if file:
            input_type = "file"
            unique_id = generate_unique_id(input_type,beneficiary_id)
            image_bytes = await file.read()
            if not image_bytes:
                raise HTTPException(status_code=400, detail="invalid image file.")
            image = Image.open(BytesIO(image_bytes))

        elif url:
            if not url.strip():
                raise HTTPException(status_code=400, detail="invalid image url.")

            input_type = "url"
            unique_id = generate_unique_id(input_type,beneficiary_id)
            image = load_image_from_url(url)

        elif base64_data:
            if not base64_data.strip():
                raise HTTPException(status_code=400, detail="invalid image file.")
            input_type = "base64"
            unique_id = generate_unique_id(input_type,beneficiary_id)
            image = load_image_from_base64(base64_data)

        # Preprocess the image
        image_array = preprocess_image(image)
        rooftype_data = yolo_rooftype_result(image)
        walltype_data=yolo_walltype_result(image)

        floortype_data=tf_flooring_type_result(image_array)

        doorwindow_res=count_door_windows(image)

        house_items_res=count_house_items_detections(image)

        house_classification_data=dict()

        kitchen_items=house_items_res.get('cylinder') > 0 or house_items_res.get('stove') > 0
        hall_items=house_items_res.get('bed')>0

        all_items_count=0
        for count in house_items_res.values():
            all_items_count+=count

        if all_items_count > 0:
            house_classification_data["dwelling_unit"] = "yes"

            if hall_items == True and kitchen_items == True:
                house_classification_data["house_type"] = "single_room"
            else:
                house_classification_data["house_type"] = "multiple_room"

        else:
            house_classification_data["house_type"] = "none"
            house_classification_data["dwelling_unit"] = "no"

        # Construct response
        response = {
            "filename": file.filename if file else None,
            "input_type": "file" if file else "url" if url else "base64",
            "beneficiary_id":beneficiary_id,
            "surveyor_roof_type": surveyor_roof_type,
            "surveyor_wall_type": surveyor_wall_type,
            "application_id": application_id,
            "roof_type":rooftype_data,
            "wall_type":walltype_data,
            "flooring_type":floortype_data,
            "door_windows": doorwindow_res,
            "house_hold_items":house_items_res,
            "house_classification":house_classification_data
        }

        save_image(image, INTERNAL_DETAILS_FOLDER, unique_id)
        save_json_response(response,INTERNAL_DETAILS_FOLDER, unique_id)

        print("Internal record Added into database.")

        return JSONResponse(content=response)

    except HTTPException as http_exc:
        # Re-raise expected HTTP errors
        raise http_exc
    except Exception:
        raise HTTPException(status_code=500, detail="Something Went wrong.")
# Markout images

@app.post("/house_details_phase_two/")
async def predict_hdetails_pt(
        beneficiary_id:str=Form(None),
        file: UploadFile = File(None),
        url: str = Form(None),
        base64_data: str = Form(None),
        surveyor_roof_type:str=Form(None),
        surveyor_wall_type:str=Form(None),
        application_id:str=Form(None),
):
    try:
        # Ensure only one input type is provided
        if not (file or url or base64_data):
            raise HTTPException(status_code=400, detail="Provide exactly one of 'file', 'url', or 'base64_data'.")

        if not beneficiary_id or not beneficiary_id.strip():
            raise HTTPException(status_code=400, detail="Missing 'beneficiary_id'.")

        if file:
            image_bytes = await file.read()
            if not image_bytes:
                raise HTTPException(status_code=400, detail="invalid image file.")
            image = Image.open(BytesIO(image_bytes))
            input_type ="file"
            unique_id = generate_unique_id(input_type,beneficiary_id)

        elif url:
            if not url.strip():
                raise HTTPException(status_code=400, detail="invalid image url.")
            image = load_image_from_url(url)
            input_type = "url"
            unique_id = generate_unique_id(input_type,beneficiary_id)

        elif base64_data:
            if base64_data.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data.")
            image = load_image_from_base64(base64_data)
            input_type = "base64_image"
            unique_id = generate_unique_id(input_type,beneficiary_id)

        const_detection_data=construction_status_detections(image)

        consttype_data=yolo_consttype_result(image)

        const_status=dict()
        empty_site_count=const_detection_data.get('empty_site')
        basement_count=const_detection_data.get('basement_complete')
        wall_count=const_detection_data.get('wall_complete')
        lenter_count=const_detection_data.get('lenter_complete')
        roof_count=const_detection_data.get('roof_complete')

        '''
        if empty_site_count>0:

            const_status["progress"] = "empty site"

            const_status["overall_status"] ="incomplete"

        elif basement_count>0 and (wall_count==0 and lenter_count==0 and roof_count==0):

            const_status["progress"] = ("basement complete")

            const_status["overall_status"] = "incomplete"

        elif wall_count>0 and (lenter_count==0 and roof_count==0):

            const_status["progress"] = ("basement complete", "wall complete")

            const_status["overall_status"] = "incomplete"

        elif lenter_count>0 and roof_count==0:

            const_status["progress"] = ("basement complete", "wall complete", "lenter complete")

            const_status["overall_status"] = "incomplete"

        elif roof_count>0:

            const_status["progress"] = ("basement complete", "wall complete", "lenter complete", "roof complete")

            const_status["overall_status"] = "complete"

        else:

            if consttype_data.get("predicted_label") == "15_construction_status":

                const_status["progress"] = ("basement completed",)

                const_status["overall_status"] = "incomplete"

            elif consttype_data.get("predicted_label") == "25_construction_status":

                const_status["progress"] = ("basement complete", "wall in progress")

                const_status["overall_status"] = "incomplete"

            elif consttype_data.get("predicted_label") == "50_construction_status":

                const_status["progress"] = ("basement complete", "wall in progress", "lenter in progress")

                const_status["overall_status"] = "incomplete"

            elif consttype_data.get("predicted_label") == "75_construction_status":

                const_status["progress"] = ("basement complete", "wall in progress ", "lenter complete")

                const_status["overall_status"] = "incomplete"

            elif consttype_data.get("predicted_label") == "100_construction_status":

                const_status["progress"] = ("basement complete", "wall complete", "lenter complete", "roof complete")

                const_status["overall_status"] = "complete"

            else:
                const_status["progress"] = "empty site"
                const_status["overall_status"] = "incomplete"
        '''

        if empty_site_count>0 or basement_count>0 or wall_count>0 or lenter_count>0 or roof_count>0:
            const_status["progress"] = "empty site"
            const_status["overall_status"] ="incomplete"
        else:
            if consttype_data.get("predicted_label") == "15_construction_status" or consttype_data.get("predicted_label") == "25_construction_status" or consttype_data.get("predicted_label") == "50_construction_status" or consttype_data.get("predicted_label") == "75_construction_status" or consttype_data.get("predicted_label") == "100_construction_status":
                const_status["progress"] = "empty site"
                const_status["overall_status"] = "incomplete"
            else:
                const_status["progress"] = "nothing found"
                const_status["overall_status"] = "incomplete"



        doorwindow_res=count_door_windows(image)

        # Construct response
        response = {
            "filename": file.filename if file else None,
            "input_type": "file" if file else "url" if url else "base64",
            "beneficiary_id":beneficiary_id,
            "surveyor_roof_type": surveyor_roof_type,
            "surveyor_wall_type": surveyor_wall_type,
            "application_id": application_id,
            "construction_status":const_status,
            "door_windows": doorwindow_res,
        }
        basements_data = response["construction_status"]["progress"]
        if basements_data == "empty site":
            save_image(image, HOUSE_DETAILS_PHASE_TWO_FOLDER, unique_id)
            save_json_response(response,HOUSE_DETAILS_PHASE_TWO_FOLDER, unique_id)

            return JSONResponse(content=response)
        else:
            save_image(image, HOUSE_DETAILS_PHASE_TWO_EXCEPTION_FOLDER, unique_id)
            save_json_response(response, HOUSE_DETAILS_PHASE_TWO_EXCEPTION_FOLDER, unique_id)

            return JSONResponse(content=response)

    except HTTPException as http_exc:
        # Re-raise expected HTTP errors
        raise http_exc
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail="Something Went wrong.")

class HDPhaseTwoJSONValid(BaseModel):
    beneficiary_id: str=None
    url: str=None
    base64_data: str=None
    surveyor_roof_type: str=None
    surveyor_wall_type: str=None
    application_id: str=None

@app.post("/house_details_phase_two_json/")
async def predict_h_details_pt_json(request:HDPhaseTwoJSONValid):
    try:
        url=request.url
        base64_data=request.base64_data
        beneficiary_id=request.beneficiary_id
        surveyor_roof_type=request.surveyor_roof_type
        surveyor_wall_type=request.surveyor_wall_type
        application_id=request.application_id
        # Ensure only one input type is provided
        if not (url or base64_data):
            raise HTTPException(status_code=400, detail="Provide exactly one of 'file', 'url', or 'base64_data'.")

        if not beneficiary_id or not beneficiary_id.strip():
            raise HTTPException(status_code=400, detail="Missing 'beneficiary_id'.")

        if url:
            if not url.strip():
                raise HTTPException(status_code=400, detail="invalid image url.")
            image = load_image_from_url(url)
            input_type = "url"
            unique_id = generate_unique_id(input_type, beneficiary_id)

        elif base64_data:
            if not base64_data.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data.")
            image = load_image_from_base64(base64_data)
            input_type = "base64_image"
            unique_id = generate_unique_id(input_type, request.beneficiary_id)

        const_detection_data = construction_status_detections(image)

        consttype_data = yolo_consttype_result(image)

        const_status = dict()
        empty_site_count = const_detection_data.get('empty_site')
        basement_count = const_detection_data.get('basement_complete')
        wall_count = const_detection_data.get('wall_complete')
        lenter_count = const_detection_data.get('lenter_complete')
        roof_count = const_detection_data.get('roof_complete')

        if empty_site_count > 0:

            const_status["progress"] = "empty site"

            const_status["overall_status"] = "incomplete"

        elif basement_count > 0 and (wall_count == 0 and lenter_count == 0 and roof_count == 0):

            const_status["progress"] = ("basement complete")

            const_status["overall_status"] = "incomplete"

        elif wall_count > 0 and (lenter_count == 0 and roof_count == 0):

            const_status["progress"] = ("basement complete", "wall complete")

            const_status["overall_status"] = "incomplete"

        elif lenter_count > 0 and roof_count == 0:

            const_status["progress"] = ("basement complete", "wall complete", "lenter complete")

            const_status["overall_status"] = "incomplete"

        elif roof_count > 0:

            const_status["progress"] = ("basement complete", "wall complete", "lenter complete", "roof complete")

            const_status["overall_status"] = "complete"

        else:

            if consttype_data.get("predicted_label") == "15_construction_status":

                const_status["progress"] = ("basement completed",)

                const_status["overall_status"] = "incomplete"

            elif consttype_data.get("predicted_label") == "25_construction_status":

                const_status["progress"] = ("basement complete", "wall in progress")

                const_status["overall_status"] = "incomplete"

            elif consttype_data.get("predicted_label") == "50_construction_status":

                const_status["progress"] = ("basement complete", "wall in progress", "lenter in progress")

                const_status["overall_status"] = "incomplete"

            elif consttype_data.get("predicted_label") == "75_construction_status":

                const_status["progress"] = ("basement complete", "wall in progress ", "lenter complete")

                const_status["overall_status"] = "incomplete"

            elif consttype_data.get("predicted_label") == "100_construction_status":

                const_status["progress"] = ("basement complete", "wall complete", "lenter complete", "roof complete")

                const_status["overall_status"] = "complete"

            else:
                const_status["progress"] = "empty site"
                const_status["overall_status"] = "incomplete"

        doorwindow_res = count_door_windows(image)

        # Construct response
        response = {
            "input_type":"url" if url else "base64",
            "beneficiary_id": beneficiary_id,
            "surveyor_roof_type": surveyor_roof_type,
            "surveyor_wall_type": surveyor_wall_type,
            "application_id": application_id,
            "construction_status": const_status,
            "door_windows": doorwindow_res,
        }

        save_image(image, HOUSE_DETAILS_PHASE_TWO_FOLDER, unique_id)
        save_json_response(response, HOUSE_DETAILS_PHASE_TWO_FOLDER, unique_id)

        return JSONResponse(content=response)

    except HTTPException as http_exc:
        # Re-raise expected HTTP errors
        raise http_exc

    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail="Something Went wrong.")


# House hold items Roof Type And Flooring Type
@app.post("/houseapiv2/")
async def predict_hapiv2(
        background_tasks: BackgroundTasks,
        beneficiary_id: str = Form(...),
        file1: Optional[UploadFile] = File(None),
        file2: Optional[UploadFile] = File(None),
        file3: Optional[UploadFile] = File(None),
        url1: Optional[str] = Form(None),
        url2: Optional[str] = Form(None),
        url3: Optional[str] = Form(None),
        base64_data1: Optional[str] = Form(None),
        base64_data2: Optional[str] = Form(None),
        base64_data3: Optional[str] = Form(None),
        surveyor_roof_type: Optional[str] = Form(None),
        surveyor_wall_type: Optional[str] = Form(None),
        application_id: Optional[str] = Form(None),
):
    try:

        if not (file1 or url1 or base64_data1) or not (file2 or url2 or base64_data2) or not (
                file3 or url3 or base64_data3):
            raise HTTPException(status_code=400, detail="At least three valid image inputs are required.")

        if not application_id or not application_id.strip():
            raise HTTPException(status_code=400, detail="Missing application id.")

        if not surveyor_roof_type or not surveyor_roof_type.strip():
            raise HTTPException(status_code=400, detail="Missing surveyor roof type.")

        if not surveyor_wall_type or not surveyor_wall_type.strip():
            raise HTTPException(status_code=400, detail="Missing surveyor wall type.")

        image1 = None
        unique_id1 = None
        if file1:
            image_bytes1 = await file1.read()
            if not image_bytes1:
                raise HTTPException(status_code=400, detail="invalid image file1.")

            image1 = Image.open(BytesIO(image_bytes1))
            input_type1 = f"file1"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        elif url1:
            if not url1.strip():
                raise HTTPException(status_code=400, detail="invalid image url1.")
            image1 = load_image_from_url(url1)
            input_type1 = f"url1"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        elif base64_data1:
            if not base64_data1.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data1.")

            image1 = load_image_from_base64(base64_data1)
            input_type1 = f"base641"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        image2 = None
        unique_id2 = None
        if file2:
            image_bytes2 = await file2.read()
            if not image_bytes2:
                raise HTTPException(status_code=400, detail="invalid image file2.")

            image2 = Image.open(BytesIO(image_bytes2))
            input_type2 = f"file2"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)

        elif url2:
            if not url2.strip():
                raise HTTPException(status_code=400, detail="invalid image url2.")

            image2 = load_image_from_url(url2)
            input_type2 = f"url2"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)
        elif base64_data2:
            if not base64_data2.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data2.")
            image2 = load_image_from_base64(base64_data2)
            input_type2 = f"base642"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)

        image3 = None
        unique_id3 = None
        if file3:
            image_bytes3 = await file3.read()
            if not image_bytes3:
                raise HTTPException(status_code=400, detail="invalid image file3.")

            image3 = Image.open(BytesIO(image_bytes3))
            input_type3 = f"file3"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        elif url3:
            if not url3.strip():
                raise HTTPException(status_code=400, detail="invalid image url3.")

            image3 = load_image_from_url(url3)
            input_type3 = f"url3"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        elif base64_data3:
            if not base64_data3.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data3.")

            image3 = load_image_from_base64(base64_data3)
            input_type3 = f"base643"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        image1_max_roof_confidence=30
        roof_type_data=None
        if image1:

            image1_roof_type=yolo_rooftype_result(image1)

            image1_roof_confidence = float(image1_roof_type.get('confidence')[:-1])

            if image1_roof_confidence>image1_max_roof_confidence:

                max_roof_type_data = image1_roof_type
                roof_type_data = max_roof_type_data

            else:

                max_roof_confidence = 0.0
                max_roof_type_data = None

                if image2 and image3:

                    rooftype_task2 = asyncio.to_thread(yolo_rooftype_result, image2)
                    rooftype_task3 = asyncio.to_thread(yolo_rooftype_result, image3)

                    rooftype_data2,rooftype_data3 = await asyncio.gather(rooftype_task2,rooftype_task3)

                    roof_confidence_score2 = (float(rooftype_data2.get('confidence')[:-1]))
                    roof_confidence_score3 = (float(rooftype_data3.get('confidence')[:-1]))


                    if roof_confidence_score2 > max_roof_confidence:
                        max_roof_confidence = roof_confidence_score2
                        max_roof_type_data = rooftype_data2

                    if roof_confidence_score3 > max_roof_confidence:
                        max_roof_confidence = roof_confidence_score3
                        max_roof_type_data = rooftype_data3
                    roof_type_data=max_roof_type_data
        if (roof_type_data is not None) and (roof_type_data.get("predicted_label")=="rcc_roof"):

            rooftype_except_task2 = asyncio.to_thread(yolo_rooftype_exception_result, image2)
            rooftype_except_task3 = asyncio.to_thread(yolo_rooftype_exception_result, image3)

            rooftype_except_data2, rooftype_except_data3 = await asyncio.gather(rooftype_except_task2, rooftype_except_task3)

            roof_confidence_score2 = (float(rooftype_except_data2.get('confidence')[:-1]))
            roof_confidence_score3 = (float(rooftype_except_data3.get('confidence')[:-1]))
            if roof_confidence_score2<roof_confidence_score3:
                roof_type_data["predicted_label"]=rooftype_except_data3.get("predicted_label")
                roof_type_data["confidence"]=rooftype_except_data3.get("confidence")
            elif roof_confidence_score2>roof_confidence_score3:
                roof_type_data["predicted_label"] = rooftype_except_data2.get("predicted_label")
                roof_type_data["confidence"] = rooftype_except_data2.get("confidence")
        elif (roof_type_data == None):

            rooftype_except_task2 = asyncio.to_thread(yolo_rooftype_exception_result, image2)
            rooftype_except_task3 = asyncio.to_thread(yolo_rooftype_exception_result, image3)

            rooftype_except_data2, rooftype_except_data3 = await asyncio.gather(rooftype_except_task2, rooftype_except_task3)

            roof_confidence_score2 = (float(rooftype_except_data2.get('confidence')[:-1]))
            roof_confidence_score3 = (float(rooftype_except_data3.get('confidence')[:-1]))

            if roof_confidence_score2 < roof_confidence_score3:
                roof_type_data = {
                    "predicted_label": rooftype_except_data3.get("predicted_label", ""),
                    "confidence": rooftype_except_data3.get("confidence", "0%")
                }
            elif rooftype_except_data2:
                roof_type_data = {
                    "predicted_label": rooftype_except_data2.get("predicted_label", ""),
                    "confidence": rooftype_except_data2.get("confidence", "0%")
                }


        max_floor_confidence = 0.0
        floor_type_data = None
        max_floor_type_data = None
        if image3:

            floortype_task3 = asyncio.to_thread(tf_flooring_type_result, preprocess_image(image3))
            floortype_task2 = asyncio.to_thread(tf_flooring_type_result, preprocess_image(image2))
            floortype_task1 = asyncio.to_thread(tf_flooring_type_result, preprocess_image(image1))

            floortype_data3,floortype_data2,floortype_data1 = await asyncio.gather(floortype_task3,floortype_task2,floortype_task1)

            floor_confidence_score3 = (float(floortype_data3.get('confidence')[:-1]))
            floor_confidence_score2 = (float(floortype_data2.get('confidence')[:-1]))
            floor_confidence_score1 = (float(floortype_data1.get('confidence')[:-1]))

            if floor_confidence_score3 > max_floor_confidence:
                max_floor_confidence=floor_confidence_score3
                max_floor_type_data = floortype_data3

            if floor_confidence_score2 > max_floor_confidence:
                max_floor_confidence = floor_confidence_score2
                max_floor_type_data = floortype_data2

            if floor_confidence_score1 > max_floor_confidence:
                max_floor_confidence = floor_confidence_score1
                max_floor_type_data = floortype_data1


            floor_type_data=max_floor_type_data

        house_hold_data = None
        max_household_count = 0
        if image3:

            house_items_task3 = asyncio.to_thread(count_house_items_detections, image3)
            house_items_task2 = asyncio.to_thread(count_house_items_detections, image2)
            house_items_task1 = asyncio.to_thread(count_house_items_detections, image1)

            house_items_data3,house_items_data2,house_items_data1 = await asyncio.gather(house_items_task3,house_items_task2,house_items_task1)

            items_count3 = sum(house_items_data3.values())
            items_count2 = sum(house_items_data2.values())
            items_count1 = sum(house_items_data1.values())

            if items_count3 > max_household_count:
                max_household_count=items_count3
                house_hold_data=house_items_data3

            if items_count2 > max_household_count:
                max_household_count = items_count2
                house_hold_data = house_items_data2

            if items_count1 > max_household_count:
                max_household_count = items_count1
                house_hold_data = house_items_data1


        if max_household_count == 0:
            house_hold_data=house_items_data1

        if roof_type_data is None:

            result_roof_type_data = {"predicted_label":"nothing found","confidence":"0.0%"}

        else:
            result_roof_type_data = {k:v for k,v in roof_type_data.items() if k!="predicted_class_index"}

        if floor_type_data is None:

            result_floor_type_data={"predicted_label":"nothing found","confidence":"0.0%"}

        else:
            result_floor_type_data={k:v for k,v in floor_type_data.items() if k!="predicted_class_index"}


        house_classification_data = {
            "dwelling_unit": "yes" if max_household_count > 0 else "no",
            "house_type": "Double" if max_household_count > 0 else "none",
        }

        if (house_hold_data.get('bed', 0) > 0) and (house_hold_data.get('cylinder', 0) > 0 or house_hold_data.get('stove', 0) > 0):
            house_classification_data["house_type"] = "Single"
        elif ((house_hold_data.get('bed', 0) > 0) and house_hold_data.get('tv', 0) > 0) or ((house_hold_data.get('bed', 0) > 0) and house_hold_data.get('refrigerator', 0) > 0) or ((house_hold_data.get('bed', 0) > 0) and house_hold_data.get('table', 0) > 0) or ((house_hold_data.get('bed', 0) > 0) and house_hold_data.get('cooler', 0) > 0) and (house_hold_data.get('cylinder', 0) == 0 and house_hold_data.get('stove', 0) == 0):
            house_classification_data["house_type"] = "Double"
        elif (house_hold_data.get('bed', 0) > 0) or house_hold_data.get('tv', 0) > 0 or house_hold_data.get('refrigerator', 0) > 0 or house_hold_data.get('table', 0) > 0 or house_hold_data.get('cooler', 0) > 0 and house_hold_data.get('cylinder', 0) == 0 and house_hold_data.get('stove', 0) == 0:
            house_classification_data["house_type"] = "Three"

        # # Construct response
        response = {
            "beneficiary_id": beneficiary_id,
            "application_id": application_id,
            "surveyor_roof_type": surveyor_roof_type,
            "surveyor_wall_type": surveyor_wall_type,
            "roof_type":result_roof_type_data,
            "flooring_type":result_floor_type_data,
            "house_hold_items":house_hold_data,
            "house_classification":house_classification_data

        }
        background_tasks.add_task(save_image,image1,HOUSE_API_FOLDER,unique_id1)
        background_tasks.add_task(save_image,image2,HOUSE_API_FOLDER,unique_id2)
        background_tasks.add_task(save_image,image3,HOUSE_API_FOLDER,unique_id3)
        background_tasks.add_task(save_json_response,response, HOUSE_API_FOLDER,unique_id1)

        return JSONResponse(content=response)

    except HTTPException as http_exc:
        # Re-raise expected HTTP errors
        raise http_exc

    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail="Something went wrong.")


# wall complete
@app.post("/house_details_stage3/")
async def predict_hdetails_s3(
        background_tasks: BackgroundTasks,
        beneficiary_id: str = Form(...),
        file1: Optional[UploadFile] = File(None),
        file2: Optional[UploadFile] = File(None),
        file3: Optional[UploadFile] = File(None),
        url1: Optional[str] = Form(None),
        url2: Optional[str] = Form(None),
        url3: Optional[str] = Form(None),
        base64_data1: Optional[str] = Form(None),
        base64_data2: Optional[str] = Form(None),
        base64_data3: Optional[str] = Form(None),
        surveyor_roof_type: Optional[str] = Form(None),
        surveyor_wall_type: Optional[str] = Form(None),
        application_id: Optional[str] = Form(None),
):
    try:

        if not (file1 or url1 or base64_data1) or not (file2 or url2 or base64_data2) or not (
                file3 or url3 or base64_data3):
            raise HTTPException(status_code=400, detail="At least three valid image inputs are required.")

        if not application_id or not application_id.strip():
            raise HTTPException(status_code=400, detail="Missing application id.")

        if not surveyor_roof_type or not surveyor_roof_type.strip():
            raise HTTPException(status_code=400, detail="Missing surveyor roof type.")

        if not surveyor_wall_type or not surveyor_wall_type.strip():
            raise HTTPException(status_code=400, detail="Missing surveyor wall type.")

        image1 = None
        unique_id1 = None
        if file1:
            image_bytes1 = await file1.read()
            if not image_bytes1:
                raise HTTPException(status_code=400, detail="invalid image file1.")

            image1 = Image.open(BytesIO(image_bytes1))
            input_type1 = f"file1"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        elif url1:
            if not url1.strip():
                raise HTTPException(status_code=400, detail="invalid image url1.")
            image1 = load_image_from_url(url1)
            input_type1 = f"url1"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        elif base64_data1:
            if not base64_data1.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data1.")

            image1 = load_image_from_base64(base64_data1)
            input_type1 = f"base641"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        image2 = None
        unique_id2 = None
        if file2:
            image_bytes2 = await file2.read()
            if not image_bytes2:
                raise HTTPException(status_code=400, detail="invalid image file2.")

            image2 = Image.open(BytesIO(image_bytes2))
            input_type2 = f"file2"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)

        elif url2:
            if not url2.strip():
                raise HTTPException(status_code=400, detail="invalid image url2.")

            image2 = load_image_from_url(url2)
            input_type2 = f"url2"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)
        elif base64_data2:
            if not base64_data2.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data2.")
            image2 = load_image_from_base64(base64_data2)
            input_type2 = f"base642"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)

        image3 = None
        unique_id3 = None
        if file3:
            image_bytes3 = await file3.read()
            if not image_bytes3:
                raise HTTPException(status_code=400, detail="invalid image file3.")

            image3 = Image.open(BytesIO(image_bytes3))
            input_type3 = f"file3"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        elif url3:
            if not url3.strip():
                raise HTTPException(status_code=400, detail="invalid image url3.")

            image3 = load_image_from_url(url3)
            input_type3 = f"url3"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        elif base64_data3:
            if not base64_data3.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data3.")

            image3 = load_image_from_base64(base64_data3)
            input_type3 = f"base643"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        door_window_data = None
        max_door_window_count = 0
        if image3:

            door_window_task3 = asyncio.to_thread(count_door_windows, image3)
            door_window_task2 = asyncio.to_thread(count_door_windows, image2)
            door_window_task1 = asyncio.to_thread(count_door_windows, image1)

            door_window_data3, door_window_data2, door_window_data1 = await asyncio.gather(door_window_task3,door_window_task2,door_window_task1)
            door_window_count3 = door_window_data3['windows_count'] + door_window_data3['doors_count']
            door_window_count2 = door_window_data2['windows_count'] + door_window_data2['doors_count']
            door_window_count1 = door_window_data1['windows_count'] + door_window_data1['doors_count']

            if door_window_count3 > max_door_window_count:
                max_door_window_count = door_window_count3
                door_window_data = door_window_data3

            if door_window_count2 > max_door_window_count:
                max_door_window_count = door_window_count2
                door_window_data = door_window_data2

            if door_window_count1 > max_door_window_count:
                max_door_window_count = door_window_count1
                door_window_data = door_window_data1

        if door_window_data is None:
            door_window_data = {
                "doors_count": 0,
                "windows_count": 0,
                "doors_confidence": "0.0%",
                "windows_confidence": "0.0%"
            }

        const_status = {}

        if image1 and image2 and image3:
            construction_task1 = asyncio.to_thread(construction_status_detections_only_two, image1)
            construction_task2 = asyncio.to_thread(construction_status_detections_only_two, image2)
            construction_task3 = asyncio.to_thread(construction_status_detections_only_two, image3)
            construction_data1 = await asyncio.gather(construction_task1)
            construction_data2 = await asyncio.gather(construction_task2)
            construction_data3 = await asyncio.gather(construction_task3)

            wall_data=sum([construction_data1[0].get("wall_complete",0),
                           construction_data2[0].get("wall_complete", 0),
                           construction_data3[0].get("wall_complete", 0)
                           ])

            lenter_complete=sum([construction_data1[0].get("lenter_complete",0),
                                 construction_data2[0].get("lenter_complete", 0),
                                 construction_data3[0].get("lenter_complete", 0)
                                 ])


            partition_task1 = asyncio.to_thread(walling_partition_classes, image1)
            partition_task2 = asyncio.to_thread(walling_partition_classes, image2)
            partition_task3 = asyncio.to_thread(walling_partition_classes, image3)
            partition_data1 = await asyncio.gather(partition_task1)
            partition_data2 = await asyncio.gather(partition_task2)
            partition_data3 = await asyncio.gather(partition_task3)


            partition = max([partition_data1[0].get("partition",0),
                                 partition_data2[0].get("partition", 0),
                                 partition_data3[0].get("partition", 0)
                                 ])

            const_status["no_of_rooms"] = 4 if partition > 4 else partition
            if wall_data>0 and lenter_complete>0 and max_door_window_count>0:

                const_status["progress"] = "wall complete"
                const_status["overall_status"] = "incomplete"
            elif lenter_complete>0 and max_door_window_count>0:

                const_status["progress"] = "wall complete"
                const_status["overall_status"] = "incomplete"
            elif wall_data>0 and max_door_window_count>0:

                const_status["progress"] = "wall complete"
                const_status["overall_status"] = "incomplete"
            elif wall_data>0:

                const_status["progress"] = "wall complete"
                const_status["overall_status"] = "incomplete"
            else:

                const_status["progress"] = "wall incomplete"
                const_status["overall_status"] = "incomplete"



        response = {
            "beneficiary_id": beneficiary_id,
            "surveyor_roof_type": surveyor_roof_type,
            "surveyor_wall_type": surveyor_wall_type,
            "application_id": application_id,
            "construction_status": const_status,
            "door_windows": door_window_data,
        }
        wall_progress = response["construction_status"]["progress"]
        if wall_progress == "wall complete":
            background_tasks.add_task(save_image, image1, HOUSE_DETAILS_STAGE3_FOLDER, unique_id1)
            background_tasks.add_task(save_image, image2, HOUSE_DETAILS_STAGE3_FOLDER, unique_id2)
            background_tasks.add_task(save_image, image3, HOUSE_DETAILS_STAGE3_FOLDER, unique_id3)
            background_tasks.add_task(save_json_response, response, HOUSE_DETAILS_STAGE3_FOLDER, unique_id1)

            return JSONResponse(content=response)

        else:

            background_tasks.add_task(save_image, image1, HOUSE_DETAILS_STAGE3_EXCEPTION_FOLDER, unique_id1)
            background_tasks.add_task(save_image, image2, HOUSE_DETAILS_STAGE3_EXCEPTION_FOLDER, unique_id2)
            background_tasks.add_task(save_image, image3, HOUSE_DETAILS_STAGE3_EXCEPTION_FOLDER, unique_id3)
            background_tasks.add_task(save_json_response, response, HOUSE_DETAILS_STAGE3_EXCEPTION_FOLDER, unique_id1)

            return JSONResponse(content=response)

    except HTTPException as http_exc:
        raise http_exc
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid image format in file1.")
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail="Something went wrong.")

# slab complete
@app.post("/house_details_stage_slab/")
async def predict_hdstage_slab(
        background_tasks: BackgroundTasks,
        beneficiary_id: str = Form(...),
        file1: Optional[UploadFile] = File(None),
        file2: Optional[UploadFile] = File(None),
        file3: Optional[UploadFile] = File(None),
        url1: Optional[str] = Form(None),
        url2: Optional[str] = Form(None),
        url3: Optional[str] = Form(None),
        base64_data1: Optional[str] = Form(None),
        base64_data2: Optional[str] = Form(None),
        base64_data3: Optional[str] = Form(None),
        surveyor_roof_type: Optional[str] = Form(None),
        surveyor_wall_type: Optional[str] = Form(None),
        application_id: Optional[str] = Form(None),
):
    try:

        if not (file1 or url1 or base64_data1) or not (file2 or url2 or base64_data2) or not (
                file3 or url3 or base64_data3):
            raise HTTPException(status_code=400, detail="At least three valid image inputs are required.")

        if not application_id or not application_id.strip():
            raise HTTPException(status_code=400, detail="Missing application id.")

        if not surveyor_roof_type or not surveyor_roof_type.strip():
            raise HTTPException(status_code=400, detail="Missing surveyor roof type.")

        if not surveyor_wall_type or not surveyor_wall_type.strip():
            raise HTTPException(status_code=400, detail="Missing surveyor wall type.")

        image1 = None
        unique_id1 = None
        if file1:
            image_bytes1 = await file1.read()
            if not image_bytes1:
                raise HTTPException(status_code=400, detail="invalid image file1.")

            image1 = Image.open(BytesIO(image_bytes1))
            input_type1 = f"file1"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        elif url1:
            if not url1.strip():
                raise HTTPException(status_code=400, detail="invalid image url1.")
            image1 = load_image_from_url(url1)
            input_type1 = f"url1"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        elif base64_data1:
            if not base64_data1.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data1.")

            image1 = load_image_from_base64(base64_data1)
            input_type1 = f"base641"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        image2 = None
        unique_id2 = None
        if file2:
            image_bytes2 = await file2.read()
            if not image_bytes2:
                raise HTTPException(status_code=400, detail="invalid image file2.")

            image2 = Image.open(BytesIO(image_bytes2))
            input_type2 = f"file2"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)

        elif url2:
            if not url2.strip():
                raise HTTPException(status_code=400, detail="invalid image url2.")

            image2 = load_image_from_url(url2)
            input_type2 = f"url2"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)
        elif base64_data2:
            if not base64_data2.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data2.")
            image2 = load_image_from_base64(base64_data2)
            input_type2 = f"base642"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)

        image3 = None
        unique_id3 = None
        if file3:
            image_bytes3 = await file3.read()
            if not image_bytes3:
                raise HTTPException(status_code=400, detail="invalid image file3.")

            image3 = Image.open(BytesIO(image_bytes3))
            input_type3 = f"file3"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        elif url3:
            if not url3.strip():
                raise HTTPException(status_code=400, detail="invalid image url3.")

            image3 = load_image_from_url(url3)
            input_type3 = f"url3"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        elif base64_data3:
            if not base64_data3.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data3.")

            image3 = load_image_from_base64(base64_data3)
            input_type3 = f"base643"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        door_window_data = None
        max_door_window_count = 0
        if image3:

            door_window_task3 = asyncio.to_thread(count_door_windows, image3)
            door_window_task2 = asyncio.to_thread(count_door_windows, image2)
            door_window_task1 = asyncio.to_thread(count_door_windows, image1)

            door_window_data3, door_window_data2, door_window_data1 = await asyncio.gather(door_window_task3,door_window_task2,door_window_task1)
            door_window_count3 = door_window_data3['windows_count'] + door_window_data3['doors_count']
            door_window_count2 = door_window_data2['windows_count'] + door_window_data2['doors_count']
            door_window_count1 = door_window_data1['windows_count'] + door_window_data1['doors_count']

            if door_window_count3 > max_door_window_count:
                max_door_window_count = door_window_count3
                door_window_data = door_window_data3

            if door_window_count2 > max_door_window_count:
                max_door_window_count = door_window_count2
                door_window_data = door_window_data2

            if door_window_count1 > max_door_window_count:
                max_door_window_count = door_window_count1
                door_window_data = door_window_data1

        if door_window_data is None:
            door_window_data = {
                "doors_count": 0,
                "windows_count": 0,
                "doors_confidence": "0.0%",
                "windows_confidence": "0.0%"
            }

        const_status = {}

        if image1 and image2 and image3:
            construction_task1 = asyncio.to_thread(construction_status_detections_only_slab, image1)
            construction_task2 = asyncio.to_thread(construction_status_detections_only_slab, image2)
            construction_task3 = asyncio.to_thread(construction_status_detections_only_slab, image3)
            construction_data1 = await asyncio.gather(construction_task1)
            construction_data2 = await asyncio.gather(construction_task2)
            construction_data3 = await asyncio.gather(construction_task3)

            roof_data=sum([construction_data1[0].get("roof_complete",0),
                           construction_data2[0].get("roof_complete", 0),
                           construction_data3[0].get("roof_complete", 0)
                           ])

            lenter_data=sum([construction_data1[0].get("lenter_complete",0),
                                 construction_data2[0].get("lenter_complete", 0),
                                 construction_data3[0].get("lenter_complete", 0)
                                 ])

            wall_data=sum([construction_data1[0].get("wall_complete",0),
                           construction_data2[0].get("wall_complete", 0),
                           construction_data3[0].get("wall_complete", 0)
                           ])


            if roof_data>0:
                const_status["progress"] = "slab_completed"
                const_status["overall_status"] = "incomplete"
            elif wall_data > 0 or lenter_data > 0:
                const_status["progress"] = "slab incomplete"
                const_status["overall_status"] = "incomplete"

            else:
                const_status["progress"] = "nothing found"
                const_status["overall_status"] = "incomplete"

        response = {
            "beneficiary_id": beneficiary_id,
            "surveyor_roof_type": surveyor_roof_type,
            "surveyor_wall_type": surveyor_wall_type,
            "application_id": application_id,
            "construction_status": const_status,
            "door_windows": door_window_data,
        }
        slab_complete = response["construction_status"]["progress"]
        if slab_complete =="slab_completed":
            background_tasks.add_task(save_image, image1, HOUSE_DETAILS_STAGE_SLAB_FOLDER, unique_id1)
            background_tasks.add_task(save_image, image2, HOUSE_DETAILS_STAGE_SLAB_FOLDER, unique_id2)
            background_tasks.add_task(save_image, image3, HOUSE_DETAILS_STAGE_SLAB_FOLDER, unique_id3)
            background_tasks.add_task(save_json_response, response, HOUSE_DETAILS_STAGE_SLAB_FOLDER, unique_id1)

            return JSONResponse(content=response)

        else:
            background_tasks.add_task(save_image, image1, HOUSE_DETAILS_STAGE_SLAB_EXCEPTION_FOLDER, unique_id1)
            background_tasks.add_task(save_image, image2, HOUSE_DETAILS_STAGE_SLAB_EXCEPTION_FOLDER, unique_id2)
            background_tasks.add_task(save_image, image3, HOUSE_DETAILS_STAGE_SLAB_EXCEPTION_FOLDER, unique_id3)
            background_tasks.add_task(save_json_response, response, HOUSE_DETAILS_STAGE_SLAB_EXCEPTION_FOLDER, unique_id1)

            return JSONResponse(content=response)


    except HTTPException as http_exc:
        # Re-raise expected HTTP errors
        raise http_exc
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid image format in file.")
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail="Something went wrong.")
# Basements Complete
@app.post("/house_details_stagebl/")
async def predict_hdetails_s2bl(
        background_tasks: BackgroundTasks,
        beneficiary_id: str = Form(...),
        file1: Optional[UploadFile] = File(None),
        file2: Optional[UploadFile] = File(None),
        file3: Optional[UploadFile] = File(None),
        url1: Optional[str] = Form(None),
        url2: Optional[str] = Form(None),
        url3: Optional[str] = Form(None),
        base64_data1: Optional[str] = Form(None),
        base64_data2: Optional[str] = Form(None),
        base64_data3: Optional[str] = Form(None),
        surveyor_roof_type: Optional[str] = Form(None),
        surveyor_wall_type: Optional[str] = Form(None),
        application_id: Optional[str] = Form(None),
):
    try:

        if not (file1 or url1 or base64_data1) or not (file2 or url2 or base64_data2) or not (
                file3 or url3 or base64_data3):
            raise HTTPException(status_code=400, detail="At least three valid image inputs are required.")

        if not application_id or not application_id.strip():
            raise HTTPException(status_code=400, detail="Missing application id.")

        if not surveyor_roof_type or not surveyor_roof_type.strip():
            raise HTTPException(status_code=400, detail="Missing surveyor roof type.")

        if not surveyor_wall_type or not surveyor_wall_type.strip():
            raise HTTPException(status_code=400, detail="Missing surveyor wall type.")

        image1 = None
        unique_id1 = None
        if file1:
            image_bytes1 = await file1.read()
            if not image_bytes1:
                raise HTTPException(status_code=400, detail="invalid image file1.")

            image1 = Image.open(BytesIO(image_bytes1))
            input_type1 = f"file1"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        elif url1:
            if not url1.strip():
                raise HTTPException(status_code=400, detail="invalid image url1.")
            image1 = load_image_from_url(url1)
            input_type1 = f"url1"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        elif base64_data1:
            if not base64_data1.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data1.")

            image1 = load_image_from_base64(base64_data1)
            input_type1 = f"base641"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        image2 = None
        unique_id2 = None
        if file2:
            image_bytes2 = await file2.read()
            if not image_bytes2:
                raise HTTPException(status_code=400, detail="invalid image file2.")

            image2 = Image.open(BytesIO(image_bytes2))
            input_type2 = f"file2"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)

        elif url2:
            if not url2.strip():
                raise HTTPException(status_code=400, detail="invalid image url2.")

            image2 = load_image_from_url(url2)
            input_type2 = f"url2"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)
        elif base64_data2:
            if not base64_data2.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data2.")
            image2 = load_image_from_base64(base64_data2)
            input_type2 = f"base642"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)

        image3 = None
        unique_id3 = None
        if file3:
            image_bytes3 = await file3.read()
            if not image_bytes3:
                raise HTTPException(status_code=400, detail="invalid image file3.")

            image3 = Image.open(BytesIO(image_bytes3))
            input_type3 = f"file3"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        elif url3:
            if not url3.strip():
                raise HTTPException(status_code=400, detail="invalid image url3.")

            image3 = load_image_from_url(url3)
            input_type3 = f"url3"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        elif base64_data3:
            if not base64_data3.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data3.")

            image3 = load_image_from_base64(base64_data3)
            input_type3 = f"base643"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        door_window_data = None
        max_door_window_count = 0
        if image3:

            door_window_task3 = asyncio.to_thread(count_door_windows, image3)
            door_window_task2 = asyncio.to_thread(count_door_windows, image2)
            door_window_task1 = asyncio.to_thread(count_door_windows, image1)

            door_window_data3, door_window_data2, door_window_data1 = await asyncio.gather(door_window_task3,door_window_task2,door_window_task1)
            door_window_count3 = door_window_data3['windows_count'] + door_window_data3['doors_count']
            door_window_count2 = door_window_data2['windows_count'] + door_window_data2['doors_count']
            door_window_count1 = door_window_data1['windows_count'] + door_window_data1['doors_count']

            if door_window_count3 > max_door_window_count:
                max_door_window_count = door_window_count3
                door_window_data = door_window_data3

            if door_window_count2 > max_door_window_count:
                max_door_window_count = door_window_count2
                door_window_data = door_window_data2

            if door_window_count1 > max_door_window_count:
                max_door_window_count = door_window_count1
                door_window_data = door_window_data1

        if door_window_data is None:
            door_window_data = {
                "doors_count": 0,
                "windows_count": 0,
                "doors_confidence": "0.0%",
                "windows_confidence": "0.0%"
            }

        basement_status = {}

        if image1 and image2 and image3:

            basement_task1 = asyncio.to_thread(basement_detections_classes, image1)
            basement_task2 = asyncio.to_thread(basement_detections_classes, image2)
            basement_task3 = asyncio.to_thread(basement_detections_classes, image3)

            basement_data1 = await basement_task1
            basement_data2 = await basement_task2
            basement_data3 = await basement_task3

            partition_data = max([basement_data1.get("partition", 0),
                                  basement_data2.get("partition", 0),
                                  basement_data3.get("partition", 0)
                                  ])

            natural_foundation_data = max([basement_data1.get("natural foundation", 0),
                                           basement_data2.get("natural foundation", 0),
                                           basement_data3.get("natural foundation", 0)
                                  ])

            cement_bed_data = max([basement_data1.get("cement bed", 0),
                                   basement_data2.get("cement bed", 0),
                                   basement_data3.get("cement bed", 0)
                                ])

            pillars_data = max([basement_data1.get("pillars", 0),
                                basement_data2.get("pillars", 0),
                                basement_data3.get("pillars", 0)
                              ])

            basement_status["no_of_rooms"] = 4 if partition_data > 4 else partition_data
            basement_status["cement_bed"] = "yes" if cement_bed_data > 0 else "no"
            basement_status["natural_foundation"] = "yes" if natural_foundation_data > 0 else "no"
            basement_status["columns"] = "yes" if pillars_data > 0 else "no"

            if partition_data >=2 or cement_bed_data>0 or natural_foundation_data>0 or pillars_data>0:
                basement_status["progress"] = "basement complete"
                basement_status["overall_status"] = "incomplete"
            else:
                basement_status["progress"] = "basement incomplete"
                basement_status["overall_status"] = "incomplete"



        response = {

            "beneficiary_id": beneficiary_id,
            "surveyor_roof_type": surveyor_roof_type,
            "surveyor_wall_type": surveyor_wall_type,
            "application_id": application_id,
            "construction_status": basement_status,
            "door_windows": door_window_data,
        }

        Basements_data = response["construction_status"]["progress"]

        if Basements_data == "basement complete":
            background_tasks.add_task(save_image, image1, HOUSE_DETAILS_STAGE_BL_FOLDER, unique_id1)
            background_tasks.add_task(save_image, image2, HOUSE_DETAILS_STAGE_BL_FOLDER, unique_id2)
            background_tasks.add_task(save_image, image3, HOUSE_DETAILS_STAGE_BL_FOLDER, unique_id3)
            background_tasks.add_task(save_json_response, response, HOUSE_DETAILS_STAGE_BL_FOLDER, unique_id1)

            return JSONResponse(content=response)

        else:

            background_tasks.add_task(save_image, image1, HOUSE_DETAILS_STAGE_BL_EXCEPTION_FOLDER, unique_id1)
            background_tasks.add_task(save_image, image2, HOUSE_DETAILS_STAGE_BL_EXCEPTION_FOLDER, unique_id2)
            background_tasks.add_task(save_image, image3, HOUSE_DETAILS_STAGE_BL_EXCEPTION_FOLDER, unique_id3)
            background_tasks.add_task(save_json_response, response, HOUSE_DETAILS_STAGE_BL_EXCEPTION_FOLDER, unique_id1)

            return JSONResponse(content=response)

    except HTTPException as http_exc:
        raise http_exc
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid image format in file1.")
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail="Something went wrong.")




# -------------------------------
# Read image in RAM (no saving)
# -------------------------------
async def read_image(file: UploadFile):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return img

# -------------------------------
# SSIM Compare Function
# -------------------------------
def is_similar(img1, img2, threshold=0.75):
    if img1 is None or img2 is None:
        return False

    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    score = ssim(gray1, gray2)
    return score >= threshold


def pil_to_cv2(image: Image.Image):
    image = image.convert("RGB")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
# Images Comapir
@app.post("/images_compare/")
async def compare_images_site_to_near(
        background_tasks: BackgroundTasks,
        beneficiary_id: str = Form(...),
        application_id: Optional[str] = Form(None),
        #---------------site images-----------------------------
        file1_site: Optional[UploadFile] = File(None),
        file2_site: Optional[UploadFile] = File(None),
        file3_site: Optional[UploadFile] = File(None),
        file4_site: Optional[UploadFile] = File(None),
        url1_site: Optional[str] = Form(None),
        url2_site: Optional[str] = Form(None),
        url3_site: Optional[str] = Form(None),
        url4_site: Optional[str] = Form(None),
        base64_data1_site: Optional[str] = Form(None),
        base64_data2_site: Optional[str] = Form(None),
        base64_data3_site: Optional[str] = Form(None),
        base64_data4_site: Optional[str] = Form(None),
        # ---------------near by  images-----------------------------
        file1_nearby: Optional[UploadFile] = File(None),
        file2_nearby: Optional[UploadFile] = File(None),
        file3_nearby: Optional[UploadFile] = File(None),
        file4_nearby: Optional[UploadFile] = File(None),
        url1_nearby: Optional[str] = Form(None),
        url2_nearby: Optional[str] = Form(None),
        url3_nearby: Optional[str] = Form(None),
        url4_nearby: Optional[str] = Form(None),
        base64_data1_nearby: Optional[str] = Form(None),
        base64_data2_nearby: Optional[str] = Form(None),
        base64_data3_nearby: Optional[str] = Form(None),
        base64_data4_nearby: Optional[str] = Form(None),


):
    try:

        if not (file1_site or url1_site or base64_data1_site) or not (file2_site or url2_site or base64_data2_site) or not (file3_site or url3_site or base64_data3_site) or not (file4_site or url4_site or base64_data4_site):
            raise HTTPException(status_code=400, detail="At least four valid image for site images inputs are required.")
        if not (file1_nearby or url1_nearby or base64_data1_nearby) or not (file2_nearby or url2_nearby or base64_data2_nearby) or not (file3_nearby or url3_nearby or base64_data3_nearby) or not (file4_nearby or url4_nearby or base64_data4_nearby):
            raise HTTPException(status_code=400, detail="At least four valid image for nearby images inputs are required.")
        if not application_id or not application_id.strip():
            raise HTTPException(status_code=400, detail="Missing application id.")



        image1_site = None
        unique_id1_site = None
        if file1_site:
            image_bytes1_site = await file1_site.read()
            if not image_bytes1_site:
                raise HTTPException(status_code=400, detail="invalid image file1_site.")
            image1_site = Image.open(BytesIO(image_bytes1_site))
            input_type1_site = f"file1_site"
            unique_id1_site = generate_unique_id(input_type1_site, beneficiary_id)

        elif url1_site:
            if not url1_site.strip():
                raise HTTPException(status_code=400, detail="invalid image url1_site.")
            image1_site = load_image_from_url(url1_site)
            input_type1_site = f"url1_site"
            unique_id1_site = generate_unique_id(input_type1_site, beneficiary_id)

        elif base64_data1_site:
            if not base64_data1_site.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data1_site.")
            image1_site = load_image_from_base64(base64_data1_site)
            input_type1_site = f"base641_site"
            unique_id1_site = generate_unique_id(input_type1_site, beneficiary_id)

        image2_site = None
        unique_id2_site = None
        if file2_site:
            image_bytes2_site = await file2_site.read()
            if not image_bytes2_site:
                raise HTTPException(status_code=400, detail="invalid image file2_site.")
            image2_site = Image.open(BytesIO(image_bytes2_site))
            input_type2_site = f"file2_site"
            unique_id2_site = generate_unique_id(input_type2_site, beneficiary_id)

        elif url2_site:
            if not url2_site.strip():
                raise HTTPException(status_code=400, detail="invalid image url2_site.")
            image2_site = load_image_from_url(url2_site)
            input_type2_site = f"url2_site"
            unique_id2_site = generate_unique_id(input_type2_site, beneficiary_id)

        elif base64_data2_site:
            if not base64_data2_site.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data2_site.")
            image2_site = load_image_from_base64(base64_data2_site)
            input_type2_site = f"base642_site"
            unique_id2_site = generate_unique_id(input_type2_site, beneficiary_id)

        image3_site = None
        unique_id3_site = None
        if file3_site:
            image_bytes3_site = await file3_site.read()
            if not image_bytes3_site:
                raise HTTPException(status_code=400, detail="invalid image file3_site.")
            image3_site = Image.open(BytesIO(image_bytes3_site))
            input_type3_site = f"file3_site"
            unique_id3_site = generate_unique_id(input_type3_site, beneficiary_id)

        elif url3_site:
            if not url3_site.strip():
                raise HTTPException(status_code=400, detail="invalid image url3_site.")
            image3_site = load_image_from_url(url3_site)
            input_type3_site = f"url3_site"
            unique_id3_site = generate_unique_id(input_type3_site, beneficiary_id)

        elif base64_data3_site:
            if not base64_data3_site.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data3_site3.")
            image3_site = load_image_from_base64(base64_data3_site)
            input_type3_site = f"base643_site"
            unique_id3_site = generate_unique_id(input_type3_site, beneficiary_id)

        image4_site = None
        unique_id4_site = None
        if file4_site:
            image_bytes4_site = await file4_site.read()
            if not image_bytes4_site:
                raise HTTPException(status_code=400, detail="invalid image file4_site.")
            image4_site = Image.open(BytesIO(image_bytes4_site))
            input_type4_site = f"file4_site"
            unique_id4_site = generate_unique_id(input_type4_site, beneficiary_id)

        elif url4_site:
            if not url4_site.strip():
                raise HTTPException(status_code=400, detail="invalid image url3_site4.")
            image4_site = load_image_from_url(url4_site)
            input_type4_site = f"url4_site"
            unique_id4_site = generate_unique_id(input_type4_site, beneficiary_id)

        elif base64_data4_site:
            if not base64_data4_site.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data3_site.")
            image4_site = load_image_from_base64(base64_data4_site)
            input_type4_site = f"base644_site"
            unique_id4_site = generate_unique_id(input_type4_site, beneficiary_id)





        #-------- Near By Images ----------------------------------------
        image1_nearby = None
        unique_id1_nearby = None
        if file1_nearby:
            image_bytes1_nearby = await file1_nearby.read()
            if not image_bytes1_nearby:
                raise HTTPException(status_code=400, detail="invalid image file1_nearby.")
            image1_nearby = Image.open(BytesIO(image_bytes1_nearby))
            input_type1_nearby = f"file1_nearby"
            unique_id1_nearby = generate_unique_id(input_type1_nearby, beneficiary_id)

        elif url1_nearby:
            if not url1_nearby.strip():
                raise HTTPException(status_code=400, detail="invalid image url1_nearby.")
            image1_nearby = load_image_from_url(url1_nearby)
            input_type1_nearby = f"url1_nearby"
            unique_id1_nearby = generate_unique_id(input_type1_nearby, beneficiary_id)

        elif base64_data1_nearby:
            if not base64_data1_nearby.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data1_nearby.")
            image1_nearby = load_image_from_base64(base64_data1_nearby)
            input_type1_nearby = f"base641_nearby"
            unique_id1_nearby = generate_unique_id(input_type1_nearby, beneficiary_id)

        image2_nearby = None
        unique_id2_nearby = None
        if file2_nearby:
            image_bytes2_nearby = await file2_nearby.read()
            if not image_bytes2_nearby:
                raise HTTPException(status_code=400, detail="invalid image file2_nearby.")
            image2_nearby = Image.open(BytesIO(image_bytes2_nearby))
            input_type2_nearby = f"file2_nearby"
            unique_id2_nearby = generate_unique_id(input_type2_nearby, beneficiary_id)

        elif url2_nearby:
            if not url2_nearby.strip():
                raise HTTPException(status_code=400, detail="invalid image url2_nearby.")
            image2_nearby = load_image_from_url(url2_nearby)
            input_type2_nearby = f"url2_nearby"
            unique_id2_nearby = generate_unique_id(input_type2_nearby, beneficiary_id)

        elif base64_data2_nearby:
            if not base64_data2_nearby.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data2_nearby.")
            image2_nearby = load_image_from_base64(base64_data2_nearby)
            input_type2_nearby = f"base642_nearby"
            unique_id2_nearby = generate_unique_id(input_type2_nearby, beneficiary_id)

        image3_nearby = None
        unique_id3_nearby = None
        if file3_nearby:
            image_bytes3_nearby = await file3_nearby.read()
            if not image_bytes3_nearby:
                raise HTTPException(status_code=400, detail="invalid image file3_nearby.")
            image3_nearby= Image.open(BytesIO(image_bytes3_nearby))
            input_type3_nearby = f"file3_nearby"
            unique_id3_nearby = generate_unique_id(input_type3_nearby, beneficiary_id)

        elif url3_nearby:
            if not url3_nearby.strip():
                raise HTTPException(status_code=400, detail="invalid image url3_nearby.")
            image3_nearby = load_image_from_url(url3_nearby)
            input_type3_nearby = f"url3_nearby"
            unique_id3_nearby = generate_unique_id(input_type3_nearby, beneficiary_id)

        elif base64_data3_nearby:
            if not base64_data3_nearby.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data3_nearby.")
            image3_nearby = load_image_from_base64(base64_data3_nearby)
            input_type3_nearby = f"base643_nearby"
            unique_id3_nearby = generate_unique_id(input_type3_nearby, beneficiary_id)

        image4_nearby = None
        unique_id4_nearby = None
        if file4_nearby:
            image_bytes4_nearby = await file4_nearby.read()
            if not image_bytes4_nearby:
                raise HTTPException(status_code=400, detail="invalid image file4_nearby.")
            image4_nearby = Image.open(BytesIO(image_bytes4_nearby))
            input_type3_nearby = f"file4_nearby"
            unique_id4_nearby = generate_unique_id(input_type3_nearby, beneficiary_id)

        elif url4_nearby:
            if not url4_nearby.strip():
                raise HTTPException(status_code=400, detail="invalid image url4_nearby.")
            image4_nearby = load_image_from_url(url4_nearby)
            input_type4_nearby = f"url4_nearby"
            unique_id4_nearby = generate_unique_id(input_type4_nearby, beneficiary_id)

        elif base64_data4_nearby:
            if not base64_data4_nearby.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data3_nearby.")
            image4_nearby = load_image_from_base64(base64_data4_nearby)
            input_type4_nearby = f"base644_nearby"
            unique_id4_nearby = generate_unique_id(input_type4_nearby, beneficiary_id)

        site_files = [
            (image1_site, unique_id1_site),
            (image2_site, unique_id2_site),
            (image3_site, unique_id3_site),
            (image4_site, unique_id4_site)
        ]

        nearby_files = [
            (image1_nearby, unique_id1_nearby),
            (image2_nearby, unique_id2_nearby),
            (image3_nearby, unique_id3_nearby),
            (image4_nearby, unique_id4_nearby)
        ]

        # Convert PIL images to OpenCV format
        site_imgs = [(pil_to_cv2(img), name_uid) for img, name_uid in site_files]
        nearby_imgs = [(pil_to_cv2(img), name_uid) for img, name_uid in nearby_files]



        results = []


        for idx, (site_img, site_uid) in enumerate(site_imgs, 1):

            match_name = "Match Not Found"
            status = "No"

            for nearby_img, nearby_uid in nearby_imgs:
                if is_similar(site_img, nearby_img):
                    match_name = nearby_uid+".png"
                    status = "Yes"
                    break

            results.append({
                f"site_image{idx}": site_uid +".png",
                "matched_nearby_image": match_name,
                "matched": status
            })

        response = {
            "beneficiary_id": beneficiary_id,
            "application_id": application_id,
            "comparison_results": results
        }
        # ==========================================Site Images=====================================================
        background_tasks.add_task(save_image, image1_site, MATCHED_IMAGES_FOLDER, unique_id1_site)
        background_tasks.add_task(save_image, image2_site, MATCHED_IMAGES_FOLDER, unique_id2_site)
        background_tasks.add_task(save_image, image3_site, MATCHED_IMAGES_FOLDER, unique_id3_site)
        background_tasks.add_task(save_image, image4_site, MATCHED_IMAGES_FOLDER, unique_id4_site)
        #==========================================Near BY Images=====================================================
        background_tasks.add_task(save_image, image1_nearby, MATCHED_IMAGES_FOLDER, unique_id1_nearby)
        background_tasks.add_task(save_image, image2_nearby, MATCHED_IMAGES_FOLDER, unique_id2_nearby)
        background_tasks.add_task(save_image, image3_nearby, MATCHED_IMAGES_FOLDER, unique_id3_nearby)
        background_tasks.add_task(save_image, image4_nearby, MATCHED_IMAGES_FOLDER, unique_id4_nearby)
        #=======================================Json File============================================================
        background_tasks.add_task(save_json_response, response, MATCHED_IMAGES_FOLDER,unique_id1_site)

        return JSONResponse(content=response)

    except HTTPException as http_exc:
        raise http_exc
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid image format in file1.")
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail="Something went wrong")

# Wall Roof and Basements
@app.post("/house_detail_stagebl_plus/")
async def predict_basement_stagebl_plus(
        background_tasks: BackgroundTasks,
        beneficiary_id: str = Form(...),
        file1: Optional[UploadFile] = File(None),
        file2: Optional[UploadFile] = File(None),
        file3: Optional[UploadFile] = File(None),
        url1: Optional[str] = Form(None),
        url2: Optional[str] = Form(None),
        url3: Optional[str] = Form(None),
        base64_data1: Optional[str] = Form(None),
        base64_data2: Optional[str] = Form(None),
        base64_data3: Optional[str] = Form(None),
        surveyor_roof_type: Optional[str] = Form(None),
        surveyor_wall_type: Optional[str] = Form(None),
        application_id: Optional[str] = Form(None),
):
    try:

        if not (file1 or url1 or base64_data1) or not (file2 or url2 or base64_data2) or not (
                file3 or url3 or base64_data3):
            raise HTTPException(status_code=400, detail="At least three valid image inputs are required.")

        if not application_id or not application_id.strip():
            raise HTTPException(status_code=400, detail="Missing application id.")

        if not surveyor_roof_type or not surveyor_roof_type.strip():
            raise HTTPException(status_code=400, detail="Missing surveyor roof type.")

        if not surveyor_wall_type or not surveyor_wall_type.strip():
            raise HTTPException(status_code=400, detail="Missing surveyor wall type.")

        image1 = None
        unique_id1 = None
        if file1:
            image_bytes1 = await file1.read()
            if not image_bytes1:
                raise HTTPException(status_code=400, detail="invalid image file1.")

            image1 = Image.open(BytesIO(image_bytes1))
            input_type1 = f"file1"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        elif url1:
            if not url1.strip():
                raise HTTPException(status_code=400, detail="invalid image url1.")
            image1 = load_image_from_url(url1)
            input_type1 = f"url1"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        elif base64_data1:
            if not base64_data1.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data1.")

            image1 = load_image_from_base64(base64_data1)
            input_type1 = f"base641"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        image2 = None
        unique_id2 = None
        if file2:
            image_bytes2 = await file2.read()
            if not image_bytes2:
                raise HTTPException(status_code=400, detail="invalid image file2.")

            image2 = Image.open(BytesIO(image_bytes2))
            input_type2 = f"file2"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)

        elif url2:
            if not url2.strip():
                raise HTTPException(status_code=400, detail="invalid image url2.")

            image2 = load_image_from_url(url2)
            input_type2 = f"url2"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)
        elif base64_data2:
            if not base64_data2.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data2.")
            image2 = load_image_from_base64(base64_data2)
            input_type2 = f"base642"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)

        image3 = None
        unique_id3 = None
        if file3:
            image_bytes3 = await file3.read()
            if not image_bytes3:
                raise HTTPException(status_code=400, detail="invalid image file3.")

            image3 = Image.open(BytesIO(image_bytes3))
            input_type3 = f"file3"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        elif url3:
            if not url3.strip():
                raise HTTPException(status_code=400, detail="invalid image url3.")

            image3 = load_image_from_url(url3)
            input_type3 = f"url3"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        elif base64_data3:
            if not base64_data3.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data3.")

            image3 = load_image_from_base64(base64_data3)
            input_type3 = f"base643"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        door_window_data = None
        max_door_window_count = 0
        if image3:

            door_window_task3 = asyncio.to_thread(count_door_windows, image3)
            door_window_task2 = asyncio.to_thread(count_door_windows, image2)
            door_window_task1 = asyncio.to_thread(count_door_windows, image1)

            door_window_data3, door_window_data2, door_window_data1 = await asyncio.gather(door_window_task3,door_window_task2,door_window_task1)
            door_window_count3 = door_window_data3['windows_count'] + door_window_data3['doors_count']
            door_window_count2 = door_window_data2['windows_count'] + door_window_data2['doors_count']
            door_window_count1 = door_window_data1['windows_count'] + door_window_data1['doors_count']

            if door_window_count3 > max_door_window_count:
                max_door_window_count = door_window_count3
                door_window_data = door_window_data3

            if door_window_count2 > max_door_window_count:
                max_door_window_count = door_window_count2
                door_window_data = door_window_data2

            if door_window_count1 > max_door_window_count:
                max_door_window_count = door_window_count1
                door_window_data = door_window_data1

        if door_window_data is None:
            door_window_data = {
                "doors_count": 0,
                "windows_count": 0,
                "doors_confidence": "0.0%",
                "windows_confidence": "0.0%"
            }

        wall_const_status = {}
        if image1 and image2 and image3:
            construction_task1 = asyncio.to_thread(construction_status_detections_only_two, image1)
            construction_task2 = asyncio.to_thread(construction_status_detections_only_two, image2)
            construction_task3 = asyncio.to_thread(construction_status_detections_only_two, image3)
            construction_data1 = await asyncio.gather(construction_task1)
            construction_data2 = await asyncio.gather(construction_task2)
            construction_data3 = await asyncio.gather(construction_task3)

            roof_data=sum([construction_data1[0].get("roof_complete",0),
                           construction_data2[0].get("roof_complete", 0),
                           construction_data3[0].get("roof_complete", 0)
                           ])

            wall_data=sum([construction_data1[0].get("wall_complete",0),
                           construction_data2[0].get("wall_complete", 0),
                           construction_data3[0].get("wall_complete", 0)
                           ])

            lenter_complete=sum([construction_data1[0].get("lenter_complete",0),
                                 construction_data2[0].get("lenter_complete", 0),
                                 construction_data3[0].get("lenter_complete", 0)
                                 ])

            partition_task1 = asyncio.to_thread(walling_partition_classes, image1)
            partition_task2 = asyncio.to_thread(walling_partition_classes, image2)
            partition_task3 = asyncio.to_thread(walling_partition_classes, image3)
            partition_data1 = await asyncio.gather(partition_task1)
            partition_data2 = await asyncio.gather(partition_task2)
            partition_data3 = await asyncio.gather(partition_task3)

            partition = max([partition_data1[0].get("partition",0),
                                 partition_data2[0].get("partition", 0),
                                 partition_data3[0].get("partition", 0)
                                 ])

            wall_const_status["no_of_rooms"] = 4 if partition > 4 else partition
            if roof_data>0 and wall_data>0 and max_door_window_count>0:

                wall_const_status["progress"] = "slab completed"
                wall_const_status["overall_status"] = "incomplete"
            elif wall_data>0 and lenter_complete>0 and max_door_window_count>0:

                wall_const_status["progress"] = "wall complete"
                wall_const_status["overall_status"] = "incomplete"
            elif lenter_complete>0 and max_door_window_count>0:

                wall_const_status["progress"] = "wall complete"
                wall_const_status["overall_status"] = "incomplete"
            elif wall_data>0 and max_door_window_count>0:

                wall_const_status["progress"] = "wall complete"
                wall_const_status["overall_status"] = "incomplete"
            else:

                wall_const_status["progress"] = "wall incomplete"
                wall_const_status["overall_status"] = "incomplete"



        wall_progress = wall_const_status.get("progress")


        wall_roof_const_status = {}

        if  wall_progress == "wall complete" or wall_progress == "slab completed":
            wall_roof_const_status["progress"] = "Invalid basement stage"
            wall_roof_const_status["overall_status"] = "incomplete"
        else:
            wall_roof_const_status["progress"] = "Nothing found"
            wall_roof_const_status["overall_status"] = "incomplete"

        slab_wall_response = {
            "beneficiary_id": beneficiary_id,
            "surveyor_roof_type": surveyor_roof_type,
            "surveyor_wall_type": surveyor_wall_type,
            "application_id": application_id,
            "construction_status": wall_roof_const_status,
            "door_windows": door_window_data,
        }

        Wall_or_Slab = slab_wall_response.get("construction_status", {}).get("progress")

        # -------------------------------
        # BASEMENT CHECK
        # -------------------------------
        if Wall_or_Slab != "Invalid basement stage":

            basement_status = {}

            if image1 and image2 and image3:

                basement_task1 = asyncio.to_thread(basement_detections_classes, image1)
                basement_task2 = asyncio.to_thread(basement_detections_classes, image2)
                basement_task3 = asyncio.to_thread(basement_detections_classes, image3)

                basement_data1, basement_data2, basement_data3 = await asyncio.gather(
                    basement_task1, basement_task2, basement_task3
                )

                partition_data = max([
                    basement_data1.get("partition", 0),
                    basement_data2.get("partition", 0),
                    basement_data3.get("partition", 0)
                ])

                natural_foundation_data = max([
                    basement_data1.get("natural foundation", 0),
                    basement_data2.get("natural foundation", 0),
                    basement_data3.get("natural foundation", 0)
                ])

                cement_bed_data = max([
                    basement_data1.get("cement bed", 0),
                    basement_data2.get("cement bed", 0),
                    basement_data3.get("cement bed", 0)
                ])

                pillars_data = max([
                    basement_data1.get("pillars", 0),
                    basement_data2.get("pillars", 0),
                    basement_data3.get("pillars", 0)
                ])

                basement_status["no_of_rooms"] = 4 if partition_data > 4 else partition_data
                basement_status["cement_bed"] = "yes" if cement_bed_data > 0 else "no"
                basement_status["natural_foundation"] = "yes" if natural_foundation_data > 0 else "no"
                basement_status["columns"] = "yes" if pillars_data > 0 else "no"

                if partition_data >= 2 or cement_bed_data > 0 or natural_foundation_data > 0 or pillars_data > 0:
                    basement_status["progress"] = "basement complete"
                else:
                    basement_status["progress"] = "basement incomplete"

                basement_status["overall_status"] = "incomplete"

            basement_response = {
                "beneficiary_id": beneficiary_id,
                "surveyor_roof_type": surveyor_roof_type,
                "surveyor_wall_type": surveyor_wall_type,
                "application_id": application_id,
                "construction_status": basement_status,
                "door_windows": door_window_data,
            }

            Basements_data = basement_response.get("construction_status", {}).get("progress")

            if Basements_data == "basement complete":

                background_tasks.add_task(save_image, image1, HOUSE_DETAILS_STAGEBL_PLUS_FOLDER, unique_id1)
                background_tasks.add_task(save_image, image2, HOUSE_DETAILS_STAGEBL_PLUS_FOLDER, unique_id2)
                background_tasks.add_task(save_image, image3, HOUSE_DETAILS_STAGEBL_PLUS_FOLDER, unique_id3)
                background_tasks.add_task(save_json_response, basement_response, HOUSE_DETAILS_STAGEBL_PLUS_FOLDER,unique_id1)

                return JSONResponse(content=basement_response)

            else:

                background_tasks.add_task(save_image, image1, HOUSE_DETAILS_STAGEBL_PLUS_FOLDER_EXC, unique_id1)
                background_tasks.add_task(save_image, image2, HOUSE_DETAILS_STAGEBL_PLUS_FOLDER_EXC, unique_id2)
                background_tasks.add_task(save_image, image3, HOUSE_DETAILS_STAGEBL_PLUS_FOLDER_EXC, unique_id3)
                background_tasks.add_task(save_json_response, basement_response, HOUSE_DETAILS_STAGEBL_PLUS_FOLDER_EXC,unique_id1)

                return JSONResponse(content=basement_response)


        # -------------------------------
        # Invalid basement stage Images save
        # -------------------------------
        else:
            background_tasks.add_task(save_image, image1, HOUSE_DETAILS_STAGEBL_PLUS_FOLDER_EXC, unique_id1)
            background_tasks.add_task(save_image, image2, HOUSE_DETAILS_STAGEBL_PLUS_FOLDER_EXC, unique_id2)
            background_tasks.add_task(save_image, image3, HOUSE_DETAILS_STAGEBL_PLUS_FOLDER_EXC, unique_id3)
            background_tasks.add_task(save_json_response, slab_wall_response, HOUSE_DETAILS_STAGEBL_PLUS_FOLDER_EXC,unique_id1)

            return JSONResponse(content=slab_wall_response)


    except HTTPException as http_exc:
        raise http_exc
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid image format in file1.")
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail="Something went wrong.")



# House Completion Stage
@app.post("/completion_stage/")
async def predict_house_completion_stage(
        background_tasks: BackgroundTasks,
        beneficiary_id: str = Form(...),
        file1: Optional[UploadFile] = File(None),
        file2: Optional[UploadFile] = File(None),
        file3: Optional[UploadFile] = File(None),
        url1: Optional[str] = Form(None),
        url2: Optional[str] = Form(None),
        url3: Optional[str] = Form(None),
        base64_data1: Optional[str] = Form(None),
        base64_data2: Optional[str] = Form(None),
        base64_data3: Optional[str] = Form(None),
        surveyor_roof_type: Optional[str] = Form(None),
        surveyor_wall_type: Optional[str] = Form(None),
        application_id: Optional[str] = Form(None),
):
    try:

        if not (file1 or url1 or base64_data1) or not (file2 or url2 or base64_data2) or not (
                file3 or url3 or base64_data3):
            raise HTTPException(status_code=400, detail="At least three valid image inputs are required.")

        if not application_id or not application_id.strip():
            raise HTTPException(status_code=400, detail="Missing application id.")

        if not surveyor_roof_type or not surveyor_roof_type.strip():
            raise HTTPException(status_code=400, detail="Missing surveyor roof type.")

        if not surveyor_wall_type or not surveyor_wall_type.strip():
            raise HTTPException(status_code=400, detail="Missing surveyor wall type.")

        image1 = None
        unique_id1 = None
        if file1:
            image_bytes1 = await file1.read()
            if not image_bytes1:
                raise HTTPException(status_code=400, detail="invalid image file1.")

            image1 = Image.open(BytesIO(image_bytes1))
            input_type1 = f"file1"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        elif url1:
            if not url1.strip():
                raise HTTPException(status_code=400, detail="invalid image url1.")
            image1 = load_image_from_url(url1)
            input_type1 = f"url1"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        elif base64_data1:
            if not base64_data1.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data1.")

            image1 = load_image_from_base64(base64_data1)
            input_type1 = f"base641"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        image2 = None
        unique_id2 = None
        if file2:
            image_bytes2 = await file2.read()
            if not image_bytes2:
                raise HTTPException(status_code=400, detail="invalid image file2.")

            image2 = Image.open(BytesIO(image_bytes2))
            input_type2 = f"file2"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)

        elif url2:
            if not url2.strip():
                raise HTTPException(status_code=400, detail="invalid image url2.")

            image2 = load_image_from_url(url2)
            input_type2 = f"url2"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)
        elif base64_data2:
            if not base64_data2.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data2.")
            image2 = load_image_from_base64(base64_data2)
            input_type2 = f"base642"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)

        image3 = None
        unique_id3 = None
        if file3:
            image_bytes3 = await file3.read()
            if not image_bytes3:
                raise HTTPException(status_code=400, detail="invalid image file3.")

            image3 = Image.open(BytesIO(image_bytes3))
            input_type3 = f"file3"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        elif url3:
            if not url3.strip():
                raise HTTPException(status_code=400, detail="invalid image url3.")

            image3 = load_image_from_url(url3)
            input_type3 = f"url3"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        elif base64_data3:
            if not base64_data3.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data3.")

            image3 = load_image_from_base64(base64_data3)
            input_type3 = f"base643"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)
        roof_const_status = {}

        if image1 and image2 and image3:
            construction_task1 = asyncio.to_thread(house_complete_status, image1)
            construction_task2 = asyncio.to_thread(house_complete_status, image2)
            construction_task3 = asyncio.to_thread(house_complete_status, image3)

            construction_data1 = await asyncio.gather(construction_task1)
            construction_data2 = await asyncio.gather(construction_task2)
            construction_data3 = await asyncio.gather(construction_task3)

            # =========================================================
            # ALL 3 IMAGE PREDICTION RESULTS
            # =========================================================
            all_construction_data = [
                construction_data1[0],
                construction_data2[0],
                construction_data3[0]
            ]
            # =========================================================
            # USE COUNT FOR EXISTING LOGIC
            # =========================================================

            door_data = sum([
                construction_data1[0].get("Door", {}).get("count", 0),
                construction_data2[0].get("Door", {}).get("count", 0),
                construction_data3[0].get("Door", {}).get("count", 0)
            ])

            whitewash_complete_data = sum([
                construction_data1[0].get("whitewash_complete", {}).get("count", 0),
                construction_data2[0].get("whitewash_complete", {}).get("count", 0),
                construction_data3[0].get("whitewash_complete", {}).get("count", 0)
            ])

            whitewash_incomplete_data = sum([
                construction_data1[0].get("whitewash_incomplete", {}).get("count", 0),
                construction_data2[0].get("whitewash_incomplete", {}).get("count", 0),
                construction_data3[0].get("whitewash_incomplete", {}).get("count", 0)
            ])

            house_complete_data = sum([
                construction_data1[0].get("House_complete", {}).get("count", 0),
                construction_data2[0].get("House_complete", {}).get("count", 0),
                construction_data3[0].get("House_complete", {}).get("count", 0)
            ])

            house_incomplete_data = sum([
                construction_data1[0].get("House_incomplete", {}).get("count", 0),
                construction_data2[0].get("House_incomplete", {}).get("count", 0),
                construction_data3[0].get("House_incomplete", {}).get("count", 0)
            ])
            cladding_tiles_data = sum([
                construction_data1[0].get("cladding_of_tiles", {}).get("count", 0),
                construction_data2[0].get("cladding_of_tiles", {}).get("count", 0),
                construction_data3[0].get("cladding_of_tiles", {}).get("count", 0)
            ])
            false_ceiling_data = sum([
                construction_data1[0].get("false_ceiling", {}).get("count", 0),
                construction_data2[0].get("false_ceiling", {}).get("count", 0),
                construction_data3[0].get("false_ceiling", {}).get("count", 0)
            ])

            # =========================================================
            # FLOORING TYPE
            # =========================================================
            flooring_classes = ["cement_floor","granite","marble","tiles","shahabad_stone"]
            flooring_type = "None"
            highest_flooring_confidence = 0.0
            for data in all_construction_data:
                flooring_data = {
                    flooring_class: data.get(flooring_class, {})
                    for flooring_class in flooring_classes
                }
                for flooring_class, class_data in flooring_data.items():
                    confidence_list = class_data.get("confidence", [])
                    if confidence_list:
                        max_confidence = max(confidence_list)
                        if max_confidence > highest_flooring_confidence:
                            highest_flooring_confidence = max_confidence
                            flooring_type = flooring_class

            roof_const_status["flooring_type"] = flooring_type
            roof_const_status["cladding_of_tiles"] = "Yes" if cladding_tiles_data>0 else "No"
            roof_const_status["false_ceiling"] = "Yes" if false_ceiling_data>0 else "No"

            if (house_complete_data > 0 or whitewash_complete_data > 0) and (door_data > 0):
                roof_const_status["white_wash_colour_wash_completed"] = "Yes"
                roof_const_status["main_door_shutter_fixed"] = "Yes"
                roof_const_status["overall_status"] = "complete"

            elif whitewash_incomplete_data > 0 and house_incomplete_data > 0:
                roof_const_status["white_wash_colour_wash_completed"] = "No"
                roof_const_status["main_door_shutter_fixed"] = "No"
                roof_const_status["overall_status"] = "incomplete"

            else:
                roof_const_status["white_wash_colour_wash_completed"] = "No"
                roof_const_status["main_door_shutter_fixed"] = "No"
                roof_const_status["overall_status"] = "incomplete"

        complete_house_response = {
            "beneficiary_id": beneficiary_id,
            "surveyor_roof_type": surveyor_roof_type,
            "surveyor_wall_type": surveyor_wall_type,
            "application_id": application_id,
            "construction_status": roof_const_status,

        }
        house_complete_data = complete_house_response.get("construction_status", {}).get("overall_status")

        if house_complete_data == "complete":
            background_tasks.add_task(save_image, image1, HOUSE_COMPLETE_FOLDER, unique_id1)
            background_tasks.add_task(save_image, image2, HOUSE_COMPLETE_FOLDER, unique_id2)
            background_tasks.add_task(save_image, image3, HOUSE_COMPLETE_FOLDER, unique_id3)
            background_tasks.add_task(save_json_response, complete_house_response, HOUSE_COMPLETE_FOLDER,unique_id1)

            return JSONResponse(content=complete_house_response)

        else:

            background_tasks.add_task(save_image, image1, HOUSE_COMPLETE_EXC_FOLDER, unique_id1)
            background_tasks.add_task(save_image, image2, HOUSE_COMPLETE_EXC_FOLDER, unique_id2)
            background_tasks.add_task(save_image, image3, HOUSE_COMPLETE_EXC_FOLDER, unique_id3)
            background_tasks.add_task(save_json_response, complete_house_response, HOUSE_COMPLETE_EXC_FOLDER, unique_id1)

            return JSONResponse(content=complete_house_response)


    except HTTPException as http_exc:
        raise http_exc
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid image format in file1.")
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail="Something went wrong.")


# House hold items And Roof Type And Flooring Type And Wall Type 18-07-2026

@app.post("/houseapiv3/")
async def predict_hapiv3(
        background_tasks: BackgroundTasks,
        beneficiary_id: str = Form(...),
        file1: Optional[UploadFile] = File(None),
        file2: Optional[UploadFile] = File(None),
        file3: Optional[UploadFile] = File(None),
        url1: Optional[str] = Form(None),
        url2: Optional[str] = Form(None),
        url3: Optional[str] = Form(None),
        base64_data1: Optional[str] = Form(None),
        base64_data2: Optional[str] = Form(None),
        base64_data3: Optional[str] = Form(None),
        surveyor_roof_type: Optional[str] = Form(None),
        surveyor_wall_type: Optional[str] = Form(None),
        application_id: Optional[str] = Form(None),
):
    try:

        if not (file1 or url1 or base64_data1) or not (file2 or url2 or base64_data2) or not (
                file3 or url3 or base64_data3):
            raise HTTPException(status_code=400, detail="At least three valid image inputs are required.")

        if not application_id or not application_id.strip():
            raise HTTPException(status_code=400, detail="Missing application id.")

        if not surveyor_roof_type or not surveyor_roof_type.strip():
            raise HTTPException(status_code=400, detail="Missing surveyor roof type.")

        if not surveyor_wall_type or not surveyor_wall_type.strip():
            raise HTTPException(status_code=400, detail="Missing surveyor wall type.")

        image1 = None
        unique_id1 = None
        if file1:
            image_bytes1 = await file1.read()
            if not image_bytes1:
                raise HTTPException(status_code=400, detail="invalid image file1.")

            image1 = Image.open(BytesIO(image_bytes1))
            input_type1 = f"file1"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        elif url1:
            if not url1.strip():
                raise HTTPException(status_code=400, detail="invalid image url1.")
            image1 = load_image_from_url(url1)
            input_type1 = f"url1"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        elif base64_data1:
            if not base64_data1.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data1.")

            image1 = load_image_from_base64(base64_data1)
            input_type1 = f"base641"
            unique_id1 = generate_unique_id(input_type1, beneficiary_id)

        image2 = None
        unique_id2 = None
        if file2:
            image_bytes2 = await file2.read()
            if not image_bytes2:
                raise HTTPException(status_code=400, detail="invalid image file2.")

            image2 = Image.open(BytesIO(image_bytes2))
            input_type2 = f"file2"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)

        elif url2:
            if not url2.strip():
                raise HTTPException(status_code=400, detail="invalid image url2.")

            image2 = load_image_from_url(url2)
            input_type2 = f"url2"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)
        elif base64_data2:
            if not base64_data2.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data2.")
            image2 = load_image_from_base64(base64_data2)
            input_type2 = f"base642"
            unique_id2 = generate_unique_id(input_type2, beneficiary_id)

        image3 = None
        unique_id3 = None
        if file3:
            image_bytes3 = await file3.read()
            if not image_bytes3:
                raise HTTPException(status_code=400, detail="invalid image file3.")

            image3 = Image.open(BytesIO(image_bytes3))
            input_type3 = f"file3"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        elif url3:
            if not url3.strip():
                raise HTTPException(status_code=400, detail="invalid image url3.")

            image3 = load_image_from_url(url3)
            input_type3 = f"url3"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)

        elif base64_data3:
            if not base64_data3.strip():
                raise HTTPException(status_code=400, detail="invalid image base64 data3.")

            image3 = load_image_from_base64(base64_data3)
            input_type3 = f"base643"
            unique_id3 = generate_unique_id(input_type3, beneficiary_id)


        # Roof Type
        image1_max_roof_confidence=30
        roof_type_data=None

        if image1:

            image1_roof_type=yolo_rooftype_result(image1)

            image1_roof_confidence = float(image1_roof_type.get('confidence')[:-1])

            if image1_roof_confidence>image1_max_roof_confidence:

                max_roof_type_data = image1_roof_type
                roof_type_data = max_roof_type_data

            else:

                max_roof_confidence = 0.0
                max_roof_type_data = None

                if image2 and image3:

                    rooftype_task2 = asyncio.to_thread(yolo_rooftype_result, image2)
                    rooftype_task3 = asyncio.to_thread(yolo_rooftype_result, image3)

                    rooftype_data2,rooftype_data3 = await asyncio.gather(rooftype_task2,rooftype_task3)

                    roof_confidence_score2 = (float(rooftype_data2.get('confidence')[:-1]))
                    roof_confidence_score3 = (float(rooftype_data3.get('confidence')[:-1]))


                    if roof_confidence_score2 > max_roof_confidence:
                        max_roof_confidence = roof_confidence_score2
                        max_roof_type_data = rooftype_data2

                    if roof_confidence_score3 > max_roof_confidence:
                        max_roof_confidence = roof_confidence_score3
                        max_roof_type_data = rooftype_data3
                    roof_type_data=max_roof_type_data

        if (roof_type_data is not None) and (roof_type_data.get("predicted_label")=="rcc_roof"):

            rooftype_except_task2 = asyncio.to_thread(yolo_rooftype_exception_result, image2)
            rooftype_except_task3 = asyncio.to_thread(yolo_rooftype_exception_result, image3)

            rooftype_except_data2, rooftype_except_data3 = await asyncio.gather(rooftype_except_task2, rooftype_except_task3)

            roof_confidence_score2 = (float(rooftype_except_data2.get('confidence')[:-1]))
            roof_confidence_score3 = (float(rooftype_except_data3.get('confidence')[:-1]))
            if roof_confidence_score2<roof_confidence_score3:
                roof_type_data["predicted_label"]=rooftype_except_data3.get("predicted_label")
                roof_type_data["confidence"]=rooftype_except_data3.get("confidence")
            elif roof_confidence_score2>roof_confidence_score3:
                roof_type_data["predicted_label"] = rooftype_except_data2.get("predicted_label")
                roof_type_data["confidence"] = rooftype_except_data2.get("confidence")

        elif (roof_type_data == None):

            rooftype_except_task2 = asyncio.to_thread(yolo_rooftype_exception_result, image2)
            rooftype_except_task3 = asyncio.to_thread(yolo_rooftype_exception_result, image3)

            rooftype_except_data2, rooftype_except_data3 = await asyncio.gather(rooftype_except_task2, rooftype_except_task3)

            roof_confidence_score2 = (float(rooftype_except_data2.get('confidence')[:-1]))
            roof_confidence_score3 = (float(rooftype_except_data3.get('confidence')[:-1]))

            if roof_confidence_score2 < roof_confidence_score3:
                roof_type_data = {
                    "predicted_label": rooftype_except_data3.get("predicted_label", ""),
                    "confidence": rooftype_except_data3.get("confidence", "0%")
                }
            elif rooftype_except_data2:
                roof_type_data = {
                    "predicted_label": rooftype_except_data2.get("predicted_label", ""),
                    "confidence": rooftype_except_data2.get("confidence", "0%")
                }

        # House Hold Items
        house_hold_data = None
        max_household_count = 0
        if image3:

            house_items_task3 = asyncio.to_thread(count_house_items_detections, image3)
            house_items_task2 = asyncio.to_thread(count_house_items_detections, image2)
            house_items_task1 = asyncio.to_thread(count_house_items_detections, image1)

            house_items_data3,house_items_data2,house_items_data1 = await asyncio.gather(house_items_task3,house_items_task2,house_items_task1)

            items_count3 = sum(house_items_data3.values())
            items_count2 = sum(house_items_data2.values())
            items_count1 = sum(house_items_data1.values())

            if items_count3 > max_household_count:
                max_household_count=items_count3
                house_hold_data=house_items_data3

            if items_count2 > max_household_count:
                max_household_count = items_count2
                house_hold_data = house_items_data2

            if items_count1 > max_household_count:
                max_household_count = items_count1
                house_hold_data = house_items_data1

        # Wall type
        image1_max_wall_confidence = 30
        wall_type_data = None
        if image1:

            image1_wall_type = yolo_walltype_result(image1)

            image1_wall_confidence = float(image1_wall_type.get("confidence")[:-1])

            if image1_wall_confidence > image1_max_wall_confidence:

                max_wall_type_data = image1_wall_type
                wall_type_data = max_wall_type_data

            else:

                max_wall_confidence = 0.0
                max_wall_type_data = None

                if image2:

                    walltype_task2 = asyncio.to_thread(yolo_walltype_result, image2)
                    walltype_task3 = asyncio.to_thread(yolo_walltype_result, image3)

                    walltype_data2, walltype_data3 = await asyncio.gather(walltype_task2,walltype_task3)

                    wall_confidence_score2 = float(walltype_data2.get("confidence")[:-1])

                    wall_confidence_score3 = float(walltype_data3.get("confidence")[:-1])

                    if wall_confidence_score2 > max_wall_confidence:
                        max_wall_confidence = wall_confidence_score2
                        max_wall_type_data = walltype_data2

                    if wall_confidence_score3 > max_wall_confidence:
                        max_wall_confidence = wall_confidence_score3
                        max_wall_type_data = walltype_data3

                    wall_type_data = max_wall_type_data
        if wall_type_data is None:
            result_wall_type_data = {"predicted_label":"nothing found","confidence":"0.0%"}
        else:
            result_wall_type_data = {k:v for k,v in wall_type_data.items() if k!="predicted_class_index"}



        if max_household_count == 0:
            house_hold_data=house_items_data1
        house_classification_data = {
            "dwelling_unit": "yes" if max_household_count > 0 else "no",
            "house_type": "Double" if max_household_count > 0 else "none",
        }
        if (house_hold_data.get('bed', 0) > 0) and (house_hold_data.get('cylinder', 0) > 0 or house_hold_data.get('stove', 0) > 0):
            house_classification_data["house_type"] = "Single"
        elif ((house_hold_data.get('bed', 0) > 0) and house_hold_data.get('tv', 0) > 0) or ((house_hold_data.get('bed', 0) > 0) and house_hold_data.get('refrigerator', 0) > 0) or ((house_hold_data.get('bed', 0) > 0) and house_hold_data.get('table', 0) > 0) or ((house_hold_data.get('bed', 0) > 0) and house_hold_data.get('cooler', 0) > 0) and (house_hold_data.get('cylinder', 0) == 0 and house_hold_data.get('stove', 0) == 0):
            house_classification_data["house_type"] = "Double"
        elif (house_hold_data.get('bed', 0) > 0) or house_hold_data.get('tv', 0) > 0 or house_hold_data.get('refrigerator', 0) > 0 or house_hold_data.get('table', 0) > 0 or house_hold_data.get('cooler', 0) > 0 and house_hold_data.get('cylinder', 0) == 0 and house_hold_data.get('stove', 0) == 0:
            house_classification_data["house_type"] = "Three"

        #  Construct response
        response = {
            "beneficiary_id": beneficiary_id,
            "application_id": application_id,
            "surveyor_roof_type": surveyor_roof_type,
            "surveyor_wall_type": surveyor_wall_type,
            "wall_type":result_wall_type_data,
            "roof_type":roof_type_data,
            "house_hold_items":house_hold_data,
            "house_classification":house_classification_data

        }
        background_tasks.add_task(save_image,image1,HOUSE_API_FOLDER_v3,unique_id1)
        background_tasks.add_task(save_image,image2,HOUSE_API_FOLDER_v3,unique_id2)
        background_tasks.add_task(save_image,image3,HOUSE_API_FOLDER_v3,unique_id3)
        background_tasks.add_task(save_json_response,response, HOUSE_API_FOLDER_v3,unique_id1)

        return JSONResponse(content=response)

    except HTTPException as http_exc:
        # Re-raise expected HTTP errors
        raise http_exc

    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail="Something went wrong.")





