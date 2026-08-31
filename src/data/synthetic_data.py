"""
High-Fidelity Synthetic Multimodal Dataset Generator.

Generates realistic images and structured annotations:
1. Geometric Objects & Shapes (Circle, Square, Triangle, Star, Hexagon)
2. Natural & Daily Objects (House, Tree, Car, Sun, Mountain, Clock, Cup)
3. Financial Charts & Visual Documents (Bar charts, Pie charts, Line plots, Flowcharts)
4. Multi-modal annotations: Labels, Rich Captions, and Question-Answer pairs.
"""

import math
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def create_gradient_background(draw: ImageDraw.ImageDraw, width: int, height: int, color1: Tuple, color2: Tuple):
    """Draw a vertical gradient background."""
    for y in range(height):
        ratio = y / height
        r = int(color1[0] * (1 - ratio) + color2[0] * ratio)
        g = int(color1[1] * (1 - ratio) + color2[1] * ratio)
        b = int(color1[2] * (1 - ratio) + color2[2] * ratio)
        draw.line([(0, y), (width, y)], fill=(r, g, b))


def generate_geometric_sample(seed: Optional[int] = None) -> Dict:
    """Generate a geometric shape image with annotations."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    img = Image.new("RGB", (224, 224), color=(240, 243, 246))
    draw = ImageDraw.Draw(img)

    shapes = ["circle", "square", "triangle", "star", "hexagon"]
    colors = [
        ("red", (220, 50, 50)),
        ("blue", (40, 100, 220)),
        ("green", (40, 180, 80)),
        ("yellow", (230, 200, 30)),
        ("purple", (160, 60, 200)),
        ("orange", (240, 130, 30)),
        ("cyan", (30, 200, 220)),
    ]

    bg_colors = [
        ("light gray", (240, 243, 246), (220, 225, 230)),
        ("soft blue", (220, 235, 250), (190, 215, 240)),
        ("pale yellow", (255, 250, 225), (245, 235, 195)),
        ("dark slate", (40, 44, 52), (25, 28, 34)),
    ]

    bg_name, bg_c1, bg_c2 = random.choice(bg_colors)
    create_gradient_background(draw, 224, 224, bg_c1, bg_c2)

    shape = random.choice(shapes)
    color_name, color_rgb = random.choice(colors)

    cx, cy = random.randint(80, 144), random.randint(80, 144)
    size = random.randint(35, 60)

    if shape == "circle":
        draw.ellipse([cx - size, cy - size, cx + size, cy + size], fill=color_rgb, outline=(30, 30, 30), width=2)
    elif shape == "square":
        draw.rectangle([cx - size, cy - size, cx + size, cy + size], fill=color_rgb, outline=(30, 30, 30), width=2)
    elif shape == "triangle":
        points = [(cx, cy - size), (cx - size, cy + size), (cx + size, cy + size)]
        draw.polygon(points, fill=color_rgb, outline=(30, 30, 30))
    elif shape == "star":
        points = []
        for i in range(10):
            r = size if i % 2 == 0 else size // 2
            angle = i * math.pi / 5 - math.pi / 2
            points.append((cx + int(r * math.cos(angle)), cy + int(r * math.sin(angle))))
        draw.polygon(points, fill=color_rgb, outline=(30, 30, 30))
    elif shape == "hexagon":
        points = []
        for i in range(6):
            angle = i * math.pi / 3
            points.append((cx + int(size * math.cos(angle)), cy + int(size * math.sin(angle))))
        draw.polygon(points, fill=color_rgb, outline=(30, 30, 30))

    caption = f"A prominent {color_name} {shape} displayed against a {bg_name} background."
    qa_pairs = [
        {"question": "What geometric shape is in the image?", "answer": f"It is a {shape}."},
        {"question": "What color is the shape?", "answer": f"The shape is {color_name}."},
        {"question": "What is the background style?", "answer": f"The background is {bg_name}."},
    ]

    return {
        "image": img,
        "label": shape,
        "category": "geometry",
        "caption": caption,
        "qa_pairs": qa_pairs,
    }


def generate_object_sample(seed: Optional[int] = None) -> Dict:
    """Generate a daily object/scene sample (tree, house, sun, car, cup, mountain)."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    img = Image.new("RGB", (224, 224), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    objects = ["tree", "house", "sun", "mountain", "car", "cup"]
    obj = random.choice(objects)

    if obj == "tree":
        # Sky and ground
        draw.rectangle([0, 0, 224, 150], fill=(180, 220, 250))
        draw.rectangle([0, 150, 224, 224], fill=(100, 180, 80))
        # Trunk
        draw.rectangle([100, 120, 124, 180], fill=(120, 70, 30))
        # Foliage
        draw.ellipse([60, 40, 164, 130], fill=(40, 160, 60), outline=(20, 100, 30), width=2)
        caption = "A green tree with a brown trunk standing on a grassy field under a clear blue sky."
        qa_pairs = [
            {"question": "What object is shown in the scene?", "answer": "A green tree."},
            {"question": "What is the ground covered with?", "answer": "Green grass."},
        ]

    elif obj == "house":
        draw.rectangle([0, 0, 224, 140], fill=(200, 225, 245))
        draw.rectangle([0, 140, 224, 224], fill=(130, 190, 100))
        # House body
        draw.rectangle([60, 100, 164, 180], fill=(230, 210, 180), outline=(80, 60, 40), width=2)
        # Roof
        draw.polygon([(50, 100), (112, 40), (174, 100)], fill=(180, 50, 40), outline=(100, 20, 20))
        # Door and window
        draw.rectangle([100, 135, 124, 180], fill=(90, 50, 30))
        draw.rectangle([75, 115, 95, 135], fill=(180, 230, 255), outline=(40, 40, 40))
        caption = "A cozy house with a red triangle roof and a brown door on a sunny day."
        qa_pairs = [
            {"question": "What color is the roof of the house?", "answer": "The roof is red."},
            {"question": "What is the building in the picture?", "answer": "It is a house."},
        ]

    elif obj == "sun":
        create_gradient_background(draw, 224, 224, (255, 180, 100), (240, 80, 60))
        cx, cy = 112, 112
        # Sun disk
        draw.ellipse([cx - 45, cy - 45, cx + 45, cy + 45], fill=(255, 230, 50), outline=(255, 200, 0), width=3)
        # Rays
        for i in range(12):
            angle = i * math.pi / 6
            x1 = cx + int(55 * math.cos(angle))
            y1 = cy + int(55 * math.sin(angle))
            x2 = cx + int(75 * math.cos(angle))
            y2 = cy + int(75 * math.sin(angle))
            draw.line([(x1, y1), (x2, y2)], fill=(255, 240, 100), width=3)
        caption = "A radiant golden sun shining with luminous rays against a sunset sky."
        qa_pairs = [
            {"question": "What celestial body is pictured?", "answer": "The sun."},
            {"question": "What color is the sun?", "answer": "Golden yellow."},
        ]

    elif obj == "mountain":
        draw.rectangle([0, 0, 224, 224], fill=(190, 220, 245))
        # Mountains
        draw.polygon([(10, 200), (90, 70), (170, 200)], fill=(120, 130, 140))
        draw.polygon([(80, 200), (160, 50), (220, 200)], fill=(90, 100, 110))
        # Snow caps
        draw.polygon([(90, 70), (75, 100), (105, 100)], fill=(250, 250, 255))
        draw.polygon([(160, 50), (145, 85), (175, 85)], fill=(250, 250, 255))
        caption = "Majestic snow-capped mountain peaks standing tall against a bright sky."
        qa_pairs = [
            {"question": "What is on top of the mountains?", "answer": "White snow caps."},
            {"question": "What natural landscape is depicted?", "answer": "A mountain range."},
        ]

    elif obj == "car":
        draw.rectangle([0, 0, 224, 160], fill=(210, 230, 250))
        draw.rectangle([0, 160, 224, 224], fill=(70, 70, 75)) # Road
        # Car body
        draw.rectangle([40, 130, 184, 170], fill=(220, 40, 40), outline=(50, 20, 20))
        draw.polygon([(65, 130), (85, 95), (140, 95), (160, 130)], fill=(220, 40, 40), outline=(50, 20, 20))
        # Windows
        draw.polygon([(70, 126), (88, 100), (137, 100), (155, 126)], fill=(180, 225, 250))
        # Wheels
        draw.ellipse([60, 155, 90, 185], fill=(30, 30, 30), outline=(200, 200, 200), width=2)
        draw.ellipse([135, 155, 165, 185], fill=(30, 30, 30), outline=(200, 200, 200), width=2)
        caption = "A red passenger car driving along an asphalt roadway."
        qa_pairs = [
            {"question": "What vehicle is visible?", "answer": "A red car."},
            {"question": "How many wheels are on the side of the car?", "answer": "Two wheels are visible."},
        ]

    else:  # cup
        create_gradient_background(draw, 224, 224, (240, 240, 245), (200, 205, 215))
        # Cup body
        draw.polygon([(75, 80), (149, 80), (139, 170), (85, 170)], fill=(40, 120, 220), outline=(20, 50, 100), width=2)
        # Handle
        draw.arc([130, 95, 175, 155], start=-90, end=90, fill=(40, 120, 220), width=6)
        caption = "A ceramic blue coffee cup sitting upright on a table."
        qa_pairs = [
            {"question": "What object is shown on the table?", "answer": "A blue coffee cup."},
            {"question": "What is attached to the side of the cup?", "answer": "A handle."},
        ]

    return {
        "image": img,
        "label": obj,
        "category": "object",
        "caption": caption,
        "qa_pairs": qa_pairs,
    }


def generate_chart_document_sample(seed: Optional[int] = None) -> Dict:
    """Generate a document chart / statistical graph sample."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    img = Image.new("RGB", (224, 224), color=(250, 252, 255))
    draw = ImageDraw.Draw(img)

    chart_types = ["bar chart", "pie chart", "line plot", "table"]
    ctype = random.choice(chart_types)

    if ctype == "bar chart":
        draw.rectangle([20, 20, 204, 204], fill=(255, 255, 255), outline=(200, 210, 220), width=1)
        # Axis lines
        draw.line([(40, 175), (190, 175)], fill=(80, 80, 80), width=2)
        draw.line([(40, 45), (40, 175)], fill=(80, 80, 80), width=2)

        bars = [
            (55, 75, (60, 130, 240), 90),
            (90, 110, (40, 190, 120), 130),
            (125, 145, (240, 140, 40), 60),
            (160, 180, (180, 60, 220), 110),
        ]
        for x1, x2, color, height in bars:
            draw.rectangle([x1, 175 - height, x2, 175], fill=color, outline=(40, 40, 40), width=1)

        caption = "A business bar chart comparing performance metrics across four distinct categories."
        qa_pairs = [
            {"question": "What kind of visualization is this?", "answer": "A bar chart."},
            {"question": "How many bars are displayed?", "answer": "Four bars are shown."},
            {"question": "Which bar is the tallest?", "answer": "The second green bar is the tallest."},
        ]

    elif ctype == "pie chart":
        draw.rectangle([20, 20, 204, 204], fill=(255, 255, 255), outline=(200, 210, 220), width=1)
        cx, cy, r = 112, 112, 60
        slices = [
            (0, 120, (60, 130, 240)),
            (120, 220, (40, 190, 120)),
            (220, 300, (240, 180, 40)),
            (300, 360, (230, 60, 70)),
        ]
        for start, end, color in slices:
            draw.pieslice([cx - r, cy - r, cx + r, cy + r], start=start, end=end, fill=color, outline=(255, 255, 255), width=2)

        caption = "A multi-colored pie chart showing proportional distribution across market segments."
        qa_pairs = [
            {"question": "What type of chart is represented?", "answer": "A circular pie chart."},
            {"question": "What does the pie chart show?", "answer": "Proportional distribution of data."},
        ]

    elif ctype == "line plot":
        draw.rectangle([20, 20, 204, 204], fill=(255, 255, 255), outline=(200, 210, 220), width=1)
        draw.line([(40, 175), (190, 175)], fill=(80, 80, 80), width=2)
        draw.line([(40, 45), (40, 175)], fill=(80, 80, 80), width=2)

        pts = [(45, 150), (80, 120), (115, 140), (150, 70), (185, 60)]
        for i in range(len(pts) - 1):
            draw.line([pts[i], pts[i + 1]], fill=(30, 110, 230), width=3)
        for px, py in pts:
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(240, 60, 60))

        caption = "A financial line plot tracking an upward growth trend over time."
        qa_pairs = [
            {"question": "What is the overall trend shown in the line plot?", "answer": "An upward trend over time."},
            {"question": "What type of graph is this?", "answer": "A line plot."},
        ]

    else:  # Table
        draw.rectangle([30, 40, 194, 184], fill=(255, 255, 255), outline=(100, 100, 100), width=2)
        # Header
        draw.rectangle([30, 40, 194, 75], fill=(220, 230, 245))
        # Grid lines
        for y in [75, 110, 145]:
            draw.line([(30, y), (194, y)], fill=(180, 180, 180), width=1)
        for x in [85, 140]:
            draw.line([(x, 40), (x, 184)], fill=(180, 180, 180), width=1)

        caption = "A structured data table organizing metrics into columns and rows."
        qa_pairs = [
            {"question": "What document format is depicted?", "answer": "A structured data table."},
            {"question": "How many columns does the table have?", "answer": "Three columns."},
        ]

    return {
        "image": img,
        "label": ctype,
        "category": "chart_document",
        "caption": caption,
        "qa_pairs": qa_pairs,
    }


def generate_synthetic_dataset(
    num_samples: int = 120,
    save_dir: Optional[str] = "data/synthetic_multimodal",
) -> List[Dict]:
    """
    Generate a full synthetic multimodal dataset with images, captions, and VQA pairs.
    Optionally saves images to disk.
    """
    if save_dir:
        os.makedirs(os.path.join(save_dir, "images"), exist_ok=True)

    dataset = []
    generators = [
        generate_geometric_sample,
        generate_object_sample,
        generate_chart_document_sample,
    ]

    for i in range(num_samples):
        gen_fn = generators[i % len(generators)]
        sample = gen_fn(seed=i * 42 + 7)
        sample["id"] = i

        if save_dir:
            img_filename = f"sample_{i:04d}_{sample['label'].replace(' ', '_')}.png"
            img_path = os.path.join(save_dir, "images", img_filename)
            sample["image"].save(img_path)
            sample["image_path"] = img_path

        dataset.append(sample)

    return dataset
