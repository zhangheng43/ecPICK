import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras import backend as K
from tensorflow.keras.preprocessing import image
from deepzoom6 import DeepZoomStaticTiler

def slide_to_block(svs_path, img_folder, tile_size=256):

    DeepZoomStaticTiler(
            slidepath=svs_path,
            basename=img_folder, 
            format='jpeg',
            tile_size=256,
            overlap=0,
            limit_bounds=True,
            quality=90,
            workers=10,
            with_viewer=False,
            Bkg=100,  # Max allowed backgroud
            basenameJPG='figure',
            xmlfile='',
            mask_type=1,
            ROIpc=50,
            oLabel='',
            ImgExtension='svs',
            SaveMasks=False,
            Mag=20,
            normalize='',
            Fieldxml='Value',
            pixelsize=-1,
            pixelsizerange=0,
            Adj_WindowSize=256,
            resize_ratio=1,
            Best_level=-1,
            Adj_overlap=1,
            Std=0,
            max_output=500000
        ).run()
    

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    # Create a model that outputs the output of the specified convolutional layer and the model's prediction.
    grad_model = Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    # Calculate the gradient
    with tf.GradientTape() as tape:
        inputs = tf.cast(img_array, tf.float32)
        conv_outputs, predictions = grad_model(inputs)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    # Calculate the gradient of the output relative to the feature map
    grads = tape.gradient(class_channel, conv_outputs)

    # The average gradient of each feature map
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Multiply the weights by the output of the convolution layer
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)

    # Normalization
    heatmap = heatmap / np.max(np.abs(heatmap))
    return heatmap

def preprocess_image(img_path, target_size=(256, 256)):
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = tf.keras.applications.inception_v3.preprocess_input(img_array)
    return img_array


def compute_gradcam(model, img_array, layer_name, class_idx):
    grad_model = tf.keras.models.Model([model.inputs], [model.get_layer(layer_name).output, model.output])
    
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    guided_grads = grads[0]
    conv_outputs = conv_outputs[0]

    weights = tf.reduce_mean(guided_grads, axis=(0, 1))
    cam = np.zeros(conv_outputs.shape[:2], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * conv_outputs[:, :, i]

    cam = np.maximum(cam, 0)
    cam = cam / cam.max()  # Normalize between 0 and 1
    return cam

def compute_guided_backprop(model, img_array, last_conv,class_idx):
    gb_model = tf.keras.models.Model([model.inputs], [model.get_layer(last_conv).output])
    
    with tf.GradientTape() as tape:
        inputs = tf.cast(img_array, tf.float32)
        tape.watch(inputs)
        outputs = gb_model(inputs)[0]
        loss = outputs[:, :, class_idx]

    grads = tape.gradient(loss, inputs)[0]
    return grads.numpy()

def guided_gradcam(model, img_path, layer_name='mixed10', class_idx=None):
    img_array = preprocess_image(img_path)
    
    if class_idx is None:
        predictions = model.predict(img_array)
        class_idx = np.argmax(predictions)

    gradcam = compute_gradcam(model, img_array, layer_name, class_idx)
    guided_backprop = compute_guided_backprop(model, img_array, layer_name,class_idx)

    gradcam = tf.image.resize(tf.expand_dims(gradcam, axis=-1), (img_array.shape[1], img_array.shape[2]))
    guided_gradcam = guided_backprop * gradcam
    guided_gradcam = tf.reduce_mean(guided_gradcam, axis=-1).numpy()
    # 归一化
    
    guided_gradcam = guided_gradcam / guided_gradcam.max()
    return guided_gradcam

def display_guided_gradcam(guided_gradcam, img_path, cmap):
    # guided_gradcam = np.max(guided_gradcam, axis=-1)
    # guided_gradcam = np.clip(guided_gradcam, 0, 255).astype(np.uint8)
    
    img = image.load_img(img_path)
    plt.figure(figsize=(10, 10))
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title("Original Image")
    plt.subplot(1, 2, 2)
    plt.imshow(guided_gradcam, cmap=cmap)
    plt.title("Guided Grad-CAM")
    plt.show()

from matplotlib import cm

# 5. Heatmap
def display_gradcam(heatmap, alpha=1.0, cmap='RdYlBu_r',colorbar=False):
    
    # # Convert heatmap to uint8 (0-255)
    # heatmap = np.uint8(255 * heatmap)
    
    # # Use the Wistia colormap
    # jet = cm.get_cmap(cmap)

    # # Use RGB values of the colormap
    # jet_colors = jet(np.arange(256))[:, :3]  # Extract only RGB values, discard alpha channel
    # jet_heatmap = jet_colors[heatmap]

    # # Create an image with RGB colorized heatmap
    # jet_heatmap = tf.keras.utils.array_to_img(jet_heatmap)
    # jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    # jet_heatmap = tf.keras.utils.img_to_array(jet_heatmap)

    # Superimpose the heatmap on original image
    # superimposed_img = jet_heatmap * alpha
    # superimposed_img = tf.keras.utils.array_to_img(superimposed_img)
    fig,ax  = plt.subplots()
    # Plot the superimposed image
    ax.imshow(
        heatmap*alpha,
        cmap=cmap,
        vmin=-1,
        vmax=1,
        interpolation='bicubic',
        )
    ax.axis('off')

    # Create the colorbar with the range -1 to 1
    norm = plt.Normalize(vmin=-alpha, vmax=alpha)  # Normalize between -1 and 1
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    # Add colorbar
    if colorbar:
        fig.colorbar(sm,ax=ax)

    return fig,ax



def name_to_col_row(name):
    parts = name.split('.')
    number_part = parts[0]
    number_parts = number_part.split('_')
    return int(number_parts[0]), int(number_parts[1])