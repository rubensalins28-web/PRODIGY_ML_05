import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

DATASET_PATH = "dataset"
IMG_SIZE = 64

data = []
labels = []

print("Loading Images...")

food_folders = sorted(os.listdir(DATASET_PATH))

for label_index, food_name in enumerate(food_folders):

    folder_path = os.path.join(DATASET_PATH, food_name)

    if not os.path.isdir(folder_path):
        continue

    for image_name in os.listdir(folder_path):

        image_path = os.path.join(folder_path, image_name)

        try:
            image = cv2.imread(image_path)

            if image is None:
                continue

            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

            data.append(image.flatten())
            labels.append(label_index)

        except:
            pass

X = np.array(data)
y = np.array(labels)

print("Total Images Loaded:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training KNN Model...")

model = KNeighborsClassifier(n_neighbors=3)

model.fit(X_train, y_train)

print("Training Completed!")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

# Calorie values
calories = {
    "apple": 95,
    "banana": 105,
    "burger": 295,
    "pizza": 285,
    "sandwich": 250
}

# Test image prediction
test_image_path = "test.jpg"

if os.path.exists(test_image_path):

    image = cv2.imread(test_image_path)

    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    image = image.flatten().reshape(1, -1)

    prediction = model.predict(image)

    food_name = food_folders[prediction[0]]

    print("\nDetected Food:", food_name)

    if food_name in calories:
        print("Estimated Calories:", calories[food_name], "kcal")

else:
    print("\nNo test.jpg found.")