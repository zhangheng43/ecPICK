import os
# 导入OpenSlide模块  主要是为了加载openslide.dll
# os.add_dll_directory(os.path.join(os.path.dirname(os.path.abspath(__file__)),'openslide/bin/'))

import pandas as pd
import tensorflow as tf
from openslide import OpenSlide
from utils import *
import argparse
import sys
import glob
from PIL import Image, ImageDraw, ImageFont
import PIL

# 由于SVS文件像素过大，需要调整最大像素值
PIL.Image.MAX_IMAGE_PIXELS = 933120000
# 模型位置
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

    # 步骤 1: 打印输入文件夹信息
    print(f"正在分析文件: {input_path}")

    # 步骤 2: 准备输出文件夹路径
    if not os.path.exists(output_path): 
        os.makedirs(output_path,exist_ok=True)
    openslide_output_path = os.path.basename(input_path).split('.')[0]

    # 步骤 3: 开始切割 SVS 图片
    print("正在切割 SVS 图片，请稍候...")
    slide_to_block(
        input_path,
        os.path.join(output_path, openslide_output_path),
        tile_size=256,
        overlap=0,
        bkg=100,
        max_output=1000000
    )
    print(f"切割完成！切割结果已保存到: {os.path.join(output_path, openslide_output_path)}")

    # 步骤 4: 加载模型
    print("正在加载深度学习模型...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("模型加载成功！")

    # 步骤 5: 加载切割后的图像文件
    print("正在加载切割后的图像文件...")
    image_file = glob.glob(os.path.join(output_path, openslide_output_path, '**','*.jpeg'))
    print(f"已加载 {len(image_file)} 张图像文件，开始进行模型预测...")

    # 步骤 6: 执行模型预测
    result = apply_model_batch(model, image_file, 32)
    print("模型预测完成！")
    result_df = []

    # 步骤 9: 处理预测结果
    print("正在处理预测结果并绘制预测框...")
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
    print("预测结果处理完成！")

    # 步骤 10: 保存预测结果为 Excel 文件
    print("正在保存预测结果为 Excel 文件...")
    result_df = pd.DataFrame(result_df).to_excel(f'{output_path}/predict_result.xlsx')
    print(f"预测结果已保存为 Excel 文件: {output_path}/predict_result.xlsx")

    
def shap(input_path, output_path, max_eval):
    """
    SHAP analysis functionality.
    Args:
        input_path (str): Path to input file.
        output_path (str): Path to save results.
    """
    if not os.path.exists(output_path): 
        os.makedirs(output_path,exist_ok=True)
    print("正在加载深度学习模型...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("模型加载成功！")
    print("SHAP分析中")
    shap_analysis(model, input_path, output_path, max_eval)
    print("分析完成")

def main():
    parser = argparse.ArgumentParser(description="运行模型和SHAP分析")
    
    # Add subcommands
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Subcommand: predict_svs
    predict_parser = subparsers.add_parser("predict_svs", help="对SVS文件切割并预测是否包含ecDNA")
    predict_parser.add_argument("--input", required=True, help="输入svs文件路径")
    predict_parser.add_argument("--output", required=True, help="输出文件夹")
    predict_parser.add_argument("--downsample", required=False, type=int, help="最终结果压缩率", default=1)
    
    # Subcommand: shap
    shap_parser = subparsers.add_parser("shap", help="针对单张图片做shap分析")
    shap_parser.add_argument("--input", required=True, help="图片路径")
    shap_parser.add_argument("--output", required=True, help="输出文件夹")
    shap_parser.add_argument("--max_eval", required=False, type=int, help="最大计算次数", default=500)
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