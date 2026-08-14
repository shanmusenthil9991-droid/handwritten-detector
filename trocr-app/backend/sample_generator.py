import os
from PIL import Image, ImageDraw, ImageFont

def generate_sample_images(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    
    samples = [
        ("sample_line_1.png", "The quick brown fox jumps over the lazy dog."),
        ("sample_line_2.png", "Machine Learning enables models to recognize handwriting."),
        ("sample_note_page.png", "Meeting Notes - Project Roadmap\n1. Train TrOCR vision transformer model.\n2. Fine-tune on IAM dataset.\n3. Deploy interactive web application.")
    ]
    
    for filename, text in samples:
        filepath = os.path.join(output_dir, filename)
        if os.path.exists(filepath):
            continue
            
        lines = text.split('\n')
        line_height = 45
        img_h = max(70, len(lines) * line_height + 40)
        img_w = 750
        
        # Create subtle paper textured image background
        img = Image.new("RGB", (img_w, img_h), color=(252, 250, 245))
        draw = ImageDraw.Draw(img)
        
        # Try loading standard font or default
        try:
            font = ImageFont.truetype("arial.ttf", 22)
        except IOError:
            font = ImageFont.load_default()
            
        y = 20
        for line in lines:
            # Draw line with subtle dark blue handwritten ink style
            draw.text((30, y), line, fill=(20, 35, 75), font=font)
            y += line_height
            
        img.save(filepath)
        print(f"Generated sample image: {filepath}")

if __name__ == "__main__":
    generate_sample_images("./sample_images")
