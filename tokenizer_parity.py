"""Compare cv.dnn.Tokenizer with Hugging Face tokenizers on the same files.

Usage: python tokenizer_parity.py <folder with config.json and tokenizer.json>
"""
import os
import sys

import cv2
from tokenizers import Tokenizer

SAMPLES = [
    "Hello, OpenCV!",
    "  leading and   repeated spaces  ",
    "line one\nline two\r\n\tindented",
    "can't won't I'm they'll HE'S",
    "1234567890 3.14159 1,000,000",
    "नमस्ते दुनिया",
    "こんにちは世界 你好",
    "emoji 🚀👨‍👩‍👧 café naïve",
    "def f(x):\n    return x**2  # square",
    "a" * 500,
]


def main():
    folder = os.path.join(sys.argv[1], "")  # OpenCV needs the trailing separator
    ref = Tokenizer.from_file(folder + "tokenizer.json")
    ocv = cv2.dnn.Tokenizer.load(folder + "config.json")

    failed = 0
    for text in SAMPLES:
        expected = ref.encode(text, add_special_tokens=False).ids
        actual = [int(i) for i in ocv.encode(text)]
        if actual != expected:
            failed += 1
            print(f"MISMATCH {text[:40]!r}\n  HF:     {expected[:20]}\n  OpenCV: {actual[:20]}")
    print(f"OpenCV {cv2.__version__}: {len(SAMPLES) - failed}/{len(SAMPLES)} samples match")


if __name__ == "__main__":
    main()
