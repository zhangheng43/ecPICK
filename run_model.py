import os
import pandas as pd
import tensorflow as tf
from openslide import OpenSlide
from utils import *
import argparse
import sys
import glob
from PIL import Image, ImageDraw, ImageFont
import PIL
import deepzoom_tiler

Image.MAX_IMAGE_PIXELS = None
PIL.Image.MAX_IMAGE_PIXELS = None

MODEL_PATH='model/combined_model.h5'

def predict_svs(input_path, output_path, downsample_factor=1.0):
    """
    Predict functionality for SVS files with Chinese user-friendly messages.
    Args:
        input_path (str): Path to input file.
        output_path (str): Path to save results.
        downsample_factor (float): Factor by which to downsample the output image.
    """
    delta_x = 256
    delta_y = 256

    print(f"Analyzing file: {input_path}")
    if not os.path.exists(output_path): 
        os.makedirs(output_path,exist_ok=True)
    openslide_output_path = os.path.basename(input_path).split('.')[0]


    print("Cropping image...")
    _, file_ext = os.path.splitext(input_path)
    if file_ext.lower() in ['.tiff', '.jpg']:
        print(f"Processing file {input_path}，using slide_to_block_tiff...")
        deepzoom_tiler.slide_to_block_tiff(input_path, output_path)
    else:
        print(f"Processing file {input_path}，using slide_to_block...")
        slide_to_block(
            input_path,
            os.path.join(output_path, openslide_output_path),
            tile_size=256,
            overlap=0,
            bkg=100,
            max_output=1000000
        )
    print(f"Crop finished! Crop result saved to: {os.path.join(output_path, openslide_output_path)}")

    print("Lodaing deep learning model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Load finished!")

    print("Loading cropped files...")
    image_file = glob.glob(os.path.join(output_path, openslide_output_path, '**','*.jpeg'))
    print(f"Loaded {len(image_file)} cropped image files. Prediction Started.")

    result = apply_model_batch(model, image_file, 32)
    print("Prediction finised!")

    if file_ext.lower() == '.jpg':
        print("Reading raw JPG file...")
        image = Image.open(input_path)
        if image.mode != "RGBA":
            image = image.convert("RGBA")
    elif file_ext.lower() == '.tiff': 
        print("Reading raw TIFF files...")
        slide = OpenSlide(input_path)
        image = slide.read_region((0, 0), 0, slide.level_dimensions[0])
    elif file_ext.lower() == '.svs':
        print("Reading raw SVS files...")
        slide = OpenSlide(input_path)
        image = slide.read_region((0, 0), 0, slide.level_dimensions[0])

    print("Processing predicted heatmap...")
    draw_image = Image.new('RGBA', image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(draw_image, mode='RGBA')
    result_df = []
    for index, value in enumerate(result):
        result_df.append({
            'path': image_file[index],
            'predict': value[0]
        })
        col, row = name_to_col_row(os.path.basename(image_file[index]))
        if value[0] > -1:
            draw_rectangles(draw, col * delta_x, row * delta_y, delta_x, delta_y, value[0], 0.5)
        else:
            draw_rectangles(draw, col * delta_x, row * delta_y, delta_x, delta_y, 0.01, 0.3)
    print("Predicted heatmap generated!")

    print("Saving predicition result to Excel file...")
    result_df = pd.DataFrame(result_df).to_excel(f'{output_path}/predict_result.xlsx')
    print(f"Excel file saved: {output_path}/predict_result.xlsx")

    print("Generating predicted image...")
    result_image = Image.alpha_composite(image, draw_image)
    print("Predicted image generated!")

    print(f"Downsampling (scaling factor: {downsample_factor})")
    downsample_image(result_image, f'{output_path}/output.png', downsample_factor)
    print(f"Predicted image saved to: {output_path}/output.png")
    
def shap(input_path, output_path, max_eval):
    """
    SHAP analysis functionality.
    Args:
        input_path (str): Path to input file.
        output_path (str): Path to save results.
    """
    if not os.path.exists(output_path): 
        os.makedirs(output_path,exist_ok=True)
    print("Lodaing deep learning model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Load finished!")
    print("Running SHAP analysis")
    shap_analysis(model, input_path, output_path, max_eval)
    print("Analysis finished!")

def main():
    parser = argparse.ArgumentParser(description="Run Prediction and SHAP analysis")
    
    # Add subcommands
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Subcommand: predict_svs
    predict_parser = subparsers.add_parser("predict_svs", help="Crop image files and predicit ecDNA")
    predict_parser.add_argument("--input", required=True, help="Input file direction")
    predict_parser.add_argument("--output", required=True, help="Output folder direction")
    predict_parser.add_argument("--downsample", required=False, type=int, help="Downsampling scaling factor", default=1)
    
    # Subcommand: shap
    shap_parser = subparsers.add_parser("shap", help="Run SHAP analysis")
    shap_parser.add_argument("--input", required=True, help="Input file direction")
    shap_parser.add_argument("--output", required=True, help="Output folder direction")
    shap_parser.add_argument("--max_eval", required=False, type=int, help="Maximum number of calculations", default=500)
    # Parse the arguments
    args = parser.parse_args()
    
    # Call the appropriate function based on the command
    if args.command == "predict_svs":
        predict_svs(args.input, args.output, args.downsample)
    elif args.command == "shap":
        shap(args.input, args.output, args.max_eval)
    else:
        print("Invalid command. Use --help for usage details.")
        sys.exit(1)


if __name__ == "__main__":
    main()