from io import BytesIO
from pprint import pprint

from PIL import Image

from services.text_detector import analyze_text
from services.image_detector import analyze_image

print("=" * 60)
print("TEXT DETECTION TEST")
print("=" * 60)

text = (
    "Yesterday, I visited my college and met my friends. "
    "We discussed our upcoming project presentation "
    "and completed the remaining work together."
)

pprint(analyze_text(text))

print("\n" + "=" * 60)
print("IMAGE DETECTION TEST")
print("=" * 60)

buffer = BytesIO()

Image.new(
    "RGB",
    (224, 224),
    (128, 128, 128)
).save(buffer, format="PNG")

pprint(analyze_image(buffer.getvalue()))

print("\nPrediction services are working!")