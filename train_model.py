from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense

# Dataset preprocessing
train_data = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# Training data
train_generator = train_data.flow_from_directory(
    r"C:\Users\DELL\OneDrive\Desktop\mini project m tech\PlantVillageDataset\PlantVillage",
    target_size=(128,128),
    batch_size=16,
    class_mode='categorical',
    subset='training'
)

# Validation data
validation_generator = train_data.flow_from_directory(
    r"C:\Users\DELL\OneDrive\Desktop\mini project m tech\PlantVillageDataset\PlantVillage",
    target_size=(128,128),
    batch_size=16,
    class_mode='categorical',
    subset='validation'
)

print("Classes Found:")
print(train_generator.class_indices)

# CNN Model
model = Sequential([

    Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(128,128,3)
    ),

    MaxPooling2D(2,2),

    Conv2D(
        64,
        (3,3),
        activation='relu'
    ),

    MaxPooling2D(2,2),

    Conv2D(
        128,
        (3,3),
        activation='relu'
    ),

    MaxPooling2D(2,2),

    Flatten(),

    Dense(
        128,
        activation='relu'
    ),

    Dense(
        train_generator.num_classes,
        activation='softmax'
    )
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=15
)

model.save("plant_model.h5")

print("Model saved successfully")