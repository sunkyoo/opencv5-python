import tensorflow as tf
import tf2onnx

# Load MNIST dataset & data normalization
mnist = tf.keras.datasets.mnist
(train_images, train_labels), (test_images, test_labels) = mnist.load_data()

train_images, test_images = train_images / 255.0, test_images / 255.0
train_images = train_images[..., tf.newaxis]  # (60000, 28, 28) -> (60000, 28, 28, 1)
test_images = test_images[..., tf.newaxis]    # (10000, 28, 28) -> (10000, 28, 28, 1)

# Define LeNet-5 model
model = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(6, (5, 5), strides=1, activation="relu", padding="same"),
    tf.keras.layers.MaxPooling2D((2, 2), strides=2),
    tf.keras.layers.Conv2D(16, (5, 5), strides=1, activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2), strides=2),
    tf.keras.layers.Conv2D(120, (5, 5), strides=1, activation="relu"),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(84, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax")
])

# Compile the model
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# Train the model
model.fit(train_images, train_labels,
          epochs=5,
          validation_data=(test_images, test_labels))

# Save the trained model to ONNX format
model.output_names=["output"]
spec = (tf.TensorSpec((1, 28, 28, 1), tf.float32, name="input"),)
output_path = "mnist_tf.onnx"
tf2onnx.convert.from_keras(model, input_signature=spec,
                           inputs_as_nchw=["input:0"],  # NHWC -> NCHW
                           output_path=output_path)
print(f"ONNX model has been saved to '{output_path}'.")
