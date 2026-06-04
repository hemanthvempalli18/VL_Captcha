from datasets.captcha_generator import CaptchaGenerator

gen = CaptchaGenerator(mode="alphanumeric")

image, text, length = gen.generate()

print("Generated Text:", text)
print("Stated Length Variable:", length)
print("Actual Text Length:", len(text))
print("Image Array Shape (WxH):", image.size)

assert image.size == (320, 48), \
    "Image array dimensions violate the input shape contract!"

assert length == len(text), \
    "Reported length does not match generated text length!"

print("Level 3 Verification Passed!")