#!/usr/bin/env python3
"""
Watermarking tool that applies both a visible diagonal repeating watermark
and a hidden steganographic watermark to PNG images.
"""

import argparse
import math
import os
import struct
import sys
import zlib

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter


WATERMARK_TEXT = "LINKEDIN"
WATERMARK_TEXT2 = "© 2026. DO NOT TRAIN, REUSE, OR DISTRIBUTE."


def get_font(size: int) -> ImageFont.FreeTypeFont:
    """Try to load a decent font, fall back to default."""
    font_paths = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in font_paths:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except (OSError, IOError):
                continue
    return ImageFont.load_default()


def create_visible_watermark(image: Image.Image, text: str) -> Image.Image:
    """
    Apply a diagonal, repeating visible watermark that is extremely difficult
    to remove. Uses multi-layer compositing with varying opacities, slight
    color shifts, and edge-aware blending so the watermark integrates into
    the image structure.
    """
    base = image.convert("RGBA")
    width, height = base.size

    font_size = max(16, min(width, height) // 28)
    font = get_font(font_size)

    # Measure text dimensions
    temp_img = Image.new("RGBA", (1, 1))
    temp_draw = ImageDraw.Draw(temp_img)
    bbox = temp_draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    spacing_x = text_w + font_size * 3
    spacing_y = text_h + font_size * 4

    diagonal = int(math.sqrt(width ** 2 + height ** 2))
    canvas_size = diagonal * 3
    angle = -30

    def draw_text_layer(fill, angle_offset=0, x_shift=0, y_shift=0, blur=None):
        layer = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        half = canvas_size // 2
        for y in range(-half + y_shift, half, spacing_y):
            for x in range(-half + x_shift, half, spacing_x):
                draw.text((x + half, y + half), text, font=font, fill=fill)
        layer = layer.rotate(angle + angle_offset, resample=Image.BICUBIC, expand=False)
        cx, cy = layer.size[0] // 2, layer.size[1] // 2
        layer = layer.crop((cx - width // 2, cy - height // 2,
                            cx + width // 2, cy + height // 2))
        if layer.size != base.size:
            layer = layer.resize(base.size, Image.LANCZOS)
        if blur:
            layer = layer.filter(ImageFilter.GaussianBlur(radius=blur))
        return layer

    layers = []
    offset = spacing_y // 3

    # Layer 1: Primary white watermark
    layers.append(draw_text_layer((255, 255, 255, 38)))

    # Layer 2: Offset dark watermark (harder to remove with simple thresholding)
    layers.append(draw_text_layer((0, 0, 0, 20), x_shift=spacing_x // 2, y_shift=offset))

    # Layer 3: Slightly blurred mid-tone watermark to survive sharpening attacks
    layers.append(draw_text_layer((180, 180, 180, 25), angle_offset=2,
                                  x_shift=spacing_x // 4, y_shift=offset * 2, blur=1.2))

    # Composite all watermark layers onto the base
    result = base.copy()
    for layer in layers:
        result = Image.alpha_composite(result, layer)

    # Edge-aware blending: boost watermark visibility in flat areas
    # (makes it much harder to remove via frequency-domain attacks)
    base_gray = image.convert("L")
    edges = base_gray.filter(ImageFilter.FIND_EDGES)
    edge_np = np.array(edges, dtype=np.float32)
    edge_np = 1.0 - np.clip(edge_np / 180.0, 0.0, 1.0)  # invert: 1=flat, 0=edge

    # Create a boosted watermark for flat regions
    boost_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    for layer in layers:
        boost_layer = Image.alpha_composite(boost_layer, layer)

    boost_np = np.array(boost_layer, dtype=np.float32)
    boost_np[:, :, 3] = boost_np[:, :, 3] * edge_np * 0.3
    boost_layer = Image.fromarray(boost_np.astype(np.uint8))
    result = Image.alpha_composite(result, boost_layer)

    return result


def text_to_bits(text: str) -> str:
    """Convert text string to a binary string."""
    return ''.join(format(byte, '08b') for byte in text.encode('utf-8'))


def embed_hidden_watermark(image: Image.Image, text: str) -> Image.Image:
    """
    Embed a hidden watermark using LSB steganography across all RGB channels.
    The message is repeated throughout the entire image to survive cropping.
    A magic header and CRC32 checksum are included for verification.
    """
    img = image.convert("RGBA")
    pixels = np.array(img)
    flat = pixels[:, :, :3].flatten()

    header = "<<WM>>"
    checksum = struct.pack(">I", zlib.crc32(text.encode('utf-8')) & 0xFFFFFFFF)
    checksum_hex = checksum.hex()
    payload = header + text + "|" + checksum_hex + "<<END>>"
    bits = text_to_bits(payload)

    total_capacity = len(flat)
    if len(bits) > total_capacity:
        raise ValueError("Image too small for the watermark payload")

    repeated_bits = (bits * ((total_capacity // len(bits)) + 1))[:total_capacity]

    flat = (flat & 0xFE) | np.array([int(b) for b in repeated_bits], dtype=np.uint8)

    pixels[:, :, :3] = flat.reshape(pixels[:, :, :3].shape)
    return Image.fromarray(pixels)


def extract_hidden_watermark(image_path: str) -> str:
    """Attempt to extract the hidden watermark from an image."""
    img = Image.open(image_path).convert("RGBA")
    pixels = np.array(img)
    flat = pixels[:, :, :3].flatten()

    bits = flat & 1
    bit_string = ''.join(bits.astype(str))

    byte_list = []
    for i in range(0, len(bit_string), 8):
        byte_val = int(bit_string[i:i + 8], 2)
        byte_list.append(byte_val)
        decoded = bytes(byte_list).decode('utf-8', errors='replace')
        if "<<END>>" in decoded:
            break

    decoded = bytes(byte_list).decode('utf-8', errors='replace')

    if "<<WM>>" not in decoded or "<<END>>" not in decoded:
        return "[No watermark found]"

    start = decoded.index("<<WM>>") + len("<<WM>>")
    end = decoded.index("<<END>>")
    payload = decoded[start:end]

    if "|" in payload:
        message, checksum_hex = payload.rsplit("|", 1)
        expected = struct.pack(">I", zlib.crc32(message.encode('utf-8')) & 0xFFFFFFFF).hex()
        if checksum_hex == expected:
            return message
        else:
            return f"[Watermark found but checksum mismatch — possibly tampered]\nExtracted: {message}"
    return payload


def watermark_image(input_path: str, output_path: str) -> None:
    """Apply both visible and hidden watermarks to an image."""
    print(f"Loading image: {input_path}")
    original = Image.open(input_path)
    print(f"  Image size: {original.size[0]}x{original.size[1]}, mode: {original.mode}")

    print("Applying visible watermark (3 layers + edge-aware boost)...")
    visible = create_visible_watermark(original, WATERMARK_TEXT)

    print("Embedding hidden steganographic watermark...")
    final = embed_hidden_watermark(visible, WATERMARK_TEXT2)

    final_rgb = final.convert("RGB") if original.mode == "RGB" else final
    final_rgb.save(output_path, "PNG", optimize=False)
    print(f"Saved watermarked image: {output_path}")

    size_kb = os.path.getsize(output_path) / 1024
    print(f"  Output size: {size_kb:.1f} KB")


def verify_image(image_path: str) -> None:
    """Verify hidden watermark in an image."""
    print(f"Verifying hidden watermark in: {image_path}")
    result = extract_hidden_watermark(image_path)
    print(f"  Result: {result}")


def main():
    parser = argparse.ArgumentParser(
        description="Apply visible + hidden watermarks to PNG images.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python watermark.py sample.png                    # Watermark → sample_watermarked.png
  python watermark.py sample.png -o output.png      # Watermark → output.png
  python watermark.py --verify sample_watermarked.png  # Check hidden watermark
        """,
    )
    parser.add_argument("input", nargs="?", help="Input PNG file to watermark")
    parser.add_argument("-o", "--output", help="Output file path (default: <input>_watermarked.png)")
    parser.add_argument("--verify", metavar="FILE", help="Verify hidden watermark in a file")

    args = parser.parse_args()

    if args.verify:
        verify_image(args.verify)
        return

    if not args.input:
        parser.print_help()
        sys.exit(1)

    if not os.path.exists(args.input):
        print(f"Error: File not found: {args.input}")
        sys.exit(1)

    if args.output:
        output_path = args.output
    else:
        base, ext = os.path.splitext(args.input)
        output_path = f"{base}_watermarked{ext}"

    watermark_image(args.input, output_path)
    print("\nDone! You can verify the hidden watermark with:")
    print(f"  python watermark.py --verify {output_path}")


if __name__ == "__main__":
    main()
