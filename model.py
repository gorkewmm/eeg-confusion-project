import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv1D, BatchNormalization, MaxPooling1D,
    Bidirectional, LSTM, Dropout, Dense, GlobalAveragePooling1D,
)
from config import INPUT_SHAPE


def build_model() -> tf.keras.Model:
    inputs = Input(shape=INPUT_SHAPE)

    x = Conv1D(64,  kernel_size=3, padding="same", activation="relu")(inputs)
    x = BatchNormalization()(x)
    x = Conv1D(128, kernel_size=3, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.3)(x)


    x = Bidirectional(LSTM(128, return_sequences=True))(x)
    x = Dropout(0.3)(x)

    x = GlobalAveragePooling1D()(x)

    x = Dense(64, activation="relu")(x)
    x = Dropout(0.2)(x)
    outputs = Dense(1, activation="sigmoid")(x)

    return tf.keras.Model(inputs, outputs)