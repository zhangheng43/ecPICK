from deepzoom6 import DeepZoomStaticTiler
import logging
import openslide
import tensorflow as tf
import shap
IMAGE_SIZE = (256,256)

def slide_to_block(svs_path, img_folder, tile_size=128, overlap=64,bkg=100, max_output=1000):
    slide = openslide.OpenSlide(svs_path)
    mag = get_max_magnification(slide)
    print('最大MAG: {}'.format(mag))
    DeepZoomStaticTiler(
            slidepath=svs_path,
            basename=img_folder, 
            format='jpeg',
            tile_size=tile_size,
            overlap=overlap,
            limit_bounds=True,
            quality=90,
            workers=10,
            with_viewer=False,
            Bkg=bkg,  # 最大允许背景面积
            basenameJPG='figure',
            xmlfile='',
            mask_type=0,
            ROIpc=50,
            oLabel='',
            ImgExtension='svs',
            SaveMasks=False,
            Mag=mag,
            normalize='',
            Fieldxml='Value',
            pixelsize=-1,
            pixelsizerange=0,
            Adj_WindowSize=tile_size,
            resize_ratio=1,
            Best_level=-1,
            Adj_overlap=overlap,
            Std=5,
            max_output=max_output
        ).run()


import os
import random
import shutil
import tempfile
import openslide
import numpy as np
import pandas as pd

from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.preprocessing import image




# Step 2: 将切块储存在随机文件夹中
def save_tiles_to_random_folder(tiles):
    temp_dir = tempfile.mkdtemp()
    tile_paths = []
    
    for tile, name in tiles:
        tile_path = os.path.join(temp_dir, f"{name}.png")
        image.save_img(tile_path, tile)  # 保存为图片
        tile_paths.append(tile_path)
    
    return tile_paths, temp_dir

# Step 3: 使用 CNN 提取特征
def apply_model(model, tile_paths):
    
    features = []
    
    for tile_path in tile_paths:
        img = image.load_img(tile_path, target_size=IMAGE_SIZE)  # 调整大小
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        feature = model.predict(img_array)
        
        features.append(tile_path, feature.flatten())
    return features

def apply_model_batch(model, tile_paths, batch_size=32):
    
    features = []
    num_tiles = len(tile_paths)
    
    # 按批次处理图像
    for batch_start in range(0, num_tiles, batch_size):
        batch_end = min(batch_start + batch_size, num_tiles)  # 确保最后一个批次不超限
        batch_paths = tile_paths[batch_start:batch_end]  # 取出当前批次的图像路径
        
        # 加载整个批次的图像，并处理为模型输入格式
        batch_images = []
        for tile_path in batch_paths:
            img = image.load_img(tile_path, target_size=IMAGE_SIZE)  # 调整大小
            img_array = image.img_to_array(img)
            img_array = preprocess_input(img_array)
            batch_images.append(img_array)
        
        # 转换为 NumPy 数组，并预测整个批次
        batch_images = np.array(batch_images)
        batch_features = model.predict(batch_images)
        
        # 将每张图像的特征与其文件名一起保存
        for i, tile_path in enumerate(batch_paths):
            features.append(batch_features[i].flatten())
            # logging.debug('Extracted feature for %s', tile_path)
    
    return features

import fnmatch

def find_image_files(directory):
    # 定义常见的图片格式
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.gif', '*.bmp', '*.tiff']
    image_files = []
    
    # os.walk 递归遍历目录和子目录
    for root, _, files in os.walk(directory):
        for extension in image_extensions:
            # 使用 fnmatch 进行模式匹配
            for file in fnmatch.filter(files, extension):
                image_files.append(os.path.join(root, file))
    logging.info('Found %d image files in %s', len(image_files), directory)
    return image_files


    
def get_max_magnification(slide):
    """
    获取SVS文件中的最大放大倍数
    """
    # 获取不同级别的缩小倍数
    level_downsamples = slide.level_downsamples
    # 获取原始扫描的目标放大倍数
    try:
        objective_power = float(slide.properties[openslide.PROPERTY_NAME_OBJECTIVE_POWER])
    except KeyError:
        print("Error: 无法找到目标放大倍数信息")
        return None

    # 计算每个级别的放大倍数
    available_magnifications = [objective_power / downsample for downsample in level_downsamples]
    
    # 返回最大放大倍数
    max_magnification = max(available_magnifications)
    return max_magnification

# Step 5: 清理随机文件夹中的切块
def clean_temp_folder(temp_dir):
    shutil.rmtree(temp_dir)


import matplotlib.pyplot as plt
def name_to_col_row(name):
    # 将文件名split为列表
    parts = name.split('.')
    
    # 从文件名中提取数字部分
    number_part = parts[0]
    
    # 将数字部分split为列表
    number_parts = number_part.split('_')
    
    # 将两个数字转换为整数并返回
    return int(number_parts[0]), int(number_parts[1])

def draw_rectangles(draw_handler, x, y, delta_x, delta_y,value,alpha=0.5):
    color = plt.get_cmap('bwr')(value)[:3]
    color = tuple([int(c * 255) for c in color]) + (int(alpha * 255),)
    draw_handler.rectangle((x,y, x+delta_x, y+delta_y),fill=color)

from PIL import Image

def downsample_image(img, output_path, scale_factor):
    """
    Downsamples an image by a given scale factor.
    Args:
        input_path (str): Path to the input image.
        output_path (str): Path to save the downsampled image.
        scale_factor (float): Factor by which to downsample the image.
    """
    # Open the input image

    new_width = int(img.width / scale_factor)
    new_height = int(img.height / scale_factor)
    
    # Resize the image
    downsampled_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    # Save the downsampled image
    downsampled_img.save(output_path)
    print(f"Downsampled image saved to {output_path}")
    
def shap_analysis(model, image_path, output_path, max_eval=5000):


    raw_image = Image.open(image_path)
    print(raw_image.size)
    img = image.load_img(image_path, target_size=(256,256))
    img_array = image.img_to_array(img)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array,axis=0)
    predict_data = model.predict(img_array)
    # partition
    def f(x):
        tmp = x.copy()
        return model(tmp)

    masker = shap.maskers.Image("blur(128,128)", img_array[0].shape)
    explainer = shap.Explainer(f, masker, output_names=['tumor'])
    shap_values = explainer(img_array, max_evals=max_eval,batch_size=100, outputs=shap.Explanation.argsort.flip[:1])
    shap.image_plot(shap_values, show=False)
    plt.savefig(f'{output_path}/shap_{os.path.basename(image_path).split(".")[0]}_{predict_data[0][0]:.4f}.png',dpi=600)