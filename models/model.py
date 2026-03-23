from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization, Concatenate
from tensorflow.keras.regularizers import l2

def SERModel(input_dim, n_classes):
    """Create an advanced DNN model with multiple techniques"""
    inputs = Input(shape=(input_dim,))

    # First branch - Deep layers
    x1 = Dense(1024, activation='relu', kernel_regularizer=l2(0.001))(inputs)
    x1 = BatchNormalization()(x1)
    x1 = Dropout(0.5)(x1)
    x1 = Dense(512, activation='relu', kernel_regularizer=l2(0.001))(x1)
    x1 = BatchNormalization()(x1)
    x1 = Dropout(0.4)(x1)
    x1 = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x1)
    x1 = BatchNormalization()(x1)
    x1 = Dropout(0.3)(x1)

    # Second branch - Wider layers
    x2 = Dense(512, activation='relu', kernel_regularizer=l2(0.001))(inputs)
    x2 = BatchNormalization()(x2)
    x2 = Dropout(0.4)(x2)
    x2 = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x2)
    x2 = BatchNormalization()(x2)
    x2 = Dropout(0.3)(x2)

    # Combine branches
    combined = Concatenate()([x1, x2])

    # Final layers
    x = Dense(128, activation='relu', kernel_regularizer=l2(0.001))(combined)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    x = Dense(64, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.1)(x)

    # Output layer
    outputs = Dense(n_classes, activation='softmax')(x)

    model = Model(inputs=inputs, outputs=outputs)
    return model