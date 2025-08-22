import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
import os

# Dataset path
data_dir = os.path.join(os.getcwd(), 'dataset')
img_size = 128
batch_size = 16

# Data preprocessing
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

train = datagen.flow_from_directory(data_dir, target_size=(img_size, img_size),
                                    batch_size=batch_size, class_mode='categorical', subset='training')
val = datagen.flow_from_directory(data_dir, target_size=(img_size, img_size),
                                  batch_size=batch_size, class_mode='categorical', subset='validation')

# Load MobileNetV2 base model
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(img_size, img_size, 3))
base_model.trainable = False  # Freeze base layers

# Add custom classification head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(train.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train, validation_data=val, epochs=10)

# Save model
os.makedirs('model', exist_ok=True)
model.save('model/plant_disease_model.h5')
