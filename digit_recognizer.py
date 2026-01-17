import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
(X_train,Y_train),(X_test,Y_test)=tf.keras.datasets.mnist.load_data()
print(X_train.shape)
print(Y_train.shape)
plt.imshow(X_train[0],cmap='gray')
plt.title(f"Label: {Y_train[0]}")
plt.show()
X_train=X_train/255.0
X_test=X_test/255.0
model=tf.keras.models.Sequential([
    tf.keras.layers.Flatten(input_shape=(28,28)),
    tf.keras.layers.Dense(128,activation='relu'),
    tf.keras.layers.Dense(10,activation='softmax')
])
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.fit(X_train,Y_train,epochs=5)
test_loss,test_accuracy=model.evaluate(X_test,Y_test)
print("test accuracy:",test_accuracy)
predictions=model.predict(X_test)
print("Predicted digit:",np.argmax(predictions[0]))
print("Actual digit:",Y_test[0])