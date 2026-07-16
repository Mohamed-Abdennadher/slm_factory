import torch
from PIL import Image
from transformers import pipeline

# This loads the model onto your GPU (device 0)
# It uses about 600MB of VRAM
classifier = pipeline("zero-shot-image-classification", 
                      model="openai/clip-vit-base-patch32", 
                      device=0,
                      use_fast=True)

def is_it_a_chart(image_path):
    # Load the actual image file
    img = Image.open(image_path)
    
    # We ask the model to pick the best visual match
    results = classifier(img, candidate_labels=["a chart or graph", "a regular document page"])
    
    # Get the top result
    top_result = results[0]
    label = "CHART" if top_result['label'] == "a chart or graph" else "OTHER"
    
    print(f"Result: {label} (Confidence: {top_result['score']:.2%})")
    return label

# Test it
is_it_a_chart(r"C:\Users\Mohamed\Desktop\Stage value\finantial_bi_analyst\data\artifacts\01_ocr\images\image_000000_af1d971cf85725cff6b7b16f0d707f6f6cef1177c478abe2cc9d0038c11ea1a4.png")