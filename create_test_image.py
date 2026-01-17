from PIL import Image
import numpy as np

# Create a simple test image
width, height = 224, 224
image_array = np.random.rand(height, width, 3) * 255
image = Image.fromarray(image_array.astype('uint8'), 'RGB')

# Save the test image
image.save('test_xray.jpg')
print("Test image created: test_xray.jpg")