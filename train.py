import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from config import BATCH_SIZE, EPOCHS, LEARNING_RATE, PATIENCE, MODEL_SAVE_DIR
from data_loader import load_and_preprocess
from model import build_model


def train(model, x_train, y_train, x_test, y_test):
    save_path = MODEL_SAVE_DIR + "best_model.h5"

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=PATIENCE, mode="min", verbose=1),
        ModelCheckpoint(save_path, monitor="val_accuracy", mode="max",
                        save_best_only=True, verbose=1),
        tf.keras.callbacks.LearningRateScheduler(
            lambda epoch: LEARNING_RATE * np.exp(-epoch / 10.0)
        ),
    ]

    history = model.fit(
        x_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(x_test, y_test),
        callbacks=callbacks,
    )

    return history


def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["accuracy"],     label="train")
    axes[0].plot(history.history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"],     label="train")
    axes[1].plot(history.history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(MODEL_SAVE_DIR + "training_curves.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    x_train, x_test, y_train, y_test = load_and_preprocess()
    model   = build_model()
    history = train(model, x_train, y_train, x_test, y_test)
    plot_history(history)