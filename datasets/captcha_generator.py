"""
datasets/captcha_generator.py
Procedural image renderer utilizing Pillow to dynamically generate text 
configurations (lengths 3–10) with varying fonts, sizes, and tracking.
"""

import random
from typing import Tuple, Optional, List
from PIL import Image, ImageDraw, ImageFont
import numpy as np

from datasets.vocabulary import Vocabulary

class CaptchaGenerator:
    """
    Dynamically generates synthetic CAPTCHA images with varying character lengths,
    spacing (tracking), and baseline jittering.
    """
    def __init__(
        self, 
        mode: str = "alphanumeric", 
        min_len: int = 3, 
        max_len: int = 10,
        canvas_size: Tuple[int, int] = (320, 48),
        font_paths: Optional[List[str]] = None
    ):
        """
        Args:
            mode (str): Vocabulary mode ('numeric' or 'alphanumeric').
            min_len (int): Minimum CAPTCHA length.
            max_len (int): Maximum CAPTCHA length.
            canvas_size (Tuple[int, int]): (width, height) of the base canvas.
            font_paths (List[str], optional): Paths to TTF/OTF fonts. Uses default if None.
        """
        self.vocab = Vocabulary(mode)
        self.min_len = min_len
        self.max_len = max_len
        self.width, self.height = canvas_size
        self.font_paths = font_paths

    def _get_font(self) -> ImageFont.FreeTypeFont:
        """Loads a random font at a random size."""
        size = random.randint(28, 40)
        if self.font_paths:
            font_path = random.choice(self.font_paths)
            try:
                return ImageFont.truetype(font_path, size)
            except IOError:
                pass
        return ImageFont.load_default()

    def generate(self) -> Tuple[Image.Image, str, int]:
        """
        Generates a single procedural CAPTCHA image.
        
        Returns:
            Tuple[Image.Image, str, int]: The rendered image, string label, and string length.
        """
        length = random.randint(self.min_len, self.max_len)
        text = "".join(random.choices(self.vocab.alphabet, k=length))
        
        img = Image.new("RGB", (self.width, self.height), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        font = self._get_font()

        # Dynamic spacing constraints based on capacity and text length
        avg_char_width = self.width / length
        current_x = random.randint(5, max(10, int(avg_char_width // 2)))

        for char in text:
            # Bounding box of current char
            bbox = font.getbbox(char)
            char_w = bbox[2] - bbox[0]
            char_h = bbox[3] - bbox[1]

            # Baseline jitter (vertical offset)
            max_y = max(1, self.height - char_h - 4)
            current_y = random.randint(4, max_y)

            draw.text((current_x, current_y), char, font=font, fill=(0, 0, 0))

            # Tracking (overlap / spacing logic) -> s ~ U(-0.3, 0.3) * char_w
            spacing = random.uniform(-0.3, 0.3) * char_w
            current_x += int(char_w + spacing)

        return img, text, length