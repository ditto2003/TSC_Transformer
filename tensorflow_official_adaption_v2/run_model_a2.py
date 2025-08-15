import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from matplotlib.legend import Legend
from sklearn.utils.extmath import randomized_svd
from sklearn.model_selection import cross_val_score
import scipy.io as sio
import os
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.colors as mcolors
from sklearn import svm
from sklearn.metrics import ConfusionMatrixDisplay
import statistics
from sklearn.decomposition import PCA

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import cross_val_score
import datetime

from encoder_a2 import Encoder
from inferencing_a2 import Translator

from positional_embedding_a2 import PositionalEmbedding
from transformer_a2 import Transformer
import sys

import pickle
from sklearn.model_selection import train_test_split
from generate_data_for_paper3_y2 import split_sim_data,split_meaurement_data,split_input_label

sim_data_path = '../data_7th/data_simulation_python_20240908_1n7_out_3s.pickle'

testing_data_path = '../data_7th/third_paper_7th_original_data.pickle'


data_path2 = '../data_7th/third_paper_7th_original_data.pickle'

data_path3 = '../data_7th/data_simulation_python_20240908_1n7_out_3s.pickle'


embed_dim = 1024
maxlen = np.intc(1024*4/embed_dim)

X_train, X_test, y_train, y_test, data_sim = split_sim_data(data_path3,embed_dim, alloption = True,  random_size =1000, test_size=0.2)

chop_num =33

X_test_measurement, Y_test_measurement, data_measurement = split_meaurement_data(data_path2, chop_num,embed_dim)






# sys.exit()



# X_train, X_test, y_train, y_test = train_test_split(
#     X, Y, test_size=0.2, random_state=1)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.25, random_state=1)

y_train_input, y_train_label = split_input_label(y_train)
# y_test_input, y_test_label = split_input_label(y_test)
y_val_input, y_val_label = split_input_label(y_val)



n_classes = len(np.unique(y_train))
num_layers = 2
d_model = embed_dim
dff = d_model*2
num_heads = 4
dropout_rate = 0.1

# pos_embedding = PositionalEmbedding(
#          d_model=d_model)


# x = pos_embedding(X_train)
# encoder = Encoder(num_layers=num_layers, d_model=d_model,
#                            num_heads=num_heads, dff=dff,
#                            dropout_rate=dropout_rate)

# context = encoder(X_train)



transformer = Transformer(
    num_layers=num_layers,
    n_classes =n_classes,
    d_model=d_model,
    num_heads=num_heads,
    dff=dff,
    dropout_rate=dropout_rate)

output_1 = transformer((X_train[:64], y_train_input[:64]))


transformer.summary()

# sys.exit()
class CustomSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
  def __init__(self, d_model, warmup_steps=4000):
    super().__init__()

    self.d_model = d_model
    self.d_model = tf.cast(self.d_model, tf.float32)

    self.warmup_steps = warmup_steps

  def __call__(self, step):
    step = tf.cast(step, dtype=tf.float32)
    arg1 = tf.math.rsqrt(step)
    arg2 = step * (self.warmup_steps ** -1.5)

    return tf.math.rsqrt(self.d_model) * tf.math.minimum(arg1, arg2)


learning_rate = CustomSchedule(d_model)

optimizer = tf.keras.optimizers.Adam(learning_rate, beta_1=0.9, beta_2=0.98,
                                     epsilon=1e-9)


checkpoint_path = "training_"+ datetime.datetime.now().strftime("%Y%m%d-%H%M%S")+"/cp-{epoch:04d}.ckpt"
checkpoint_dir = os.path.dirname(checkpoint_path)

log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
callbacks = [
    # keras.callbacks.ModelCheckpoint(
    #     "model/best_model.h5", save_best_only=True, monitor="val_loss"
    # ),

    keras.callbacks.ModelCheckpoint(filepath=checkpoint_path,
                                                 save_weights_only=True,
                                                 save_best_only= True,
                                                 verbose=1),
    # keras.callbacks.ReduceLROnPlateau(
    #     monitor="val_loss", factor=0.5, patience=20, min_lr=0.0001
    # ),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, verbose=1),
    keras.callbacks.TensorBoard(log_dir=log_dir),

]

transformer.compile(optimizer=optimizer,
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["sparse_categorical_accuracy"])

history = transformer.fit((X_train,y_train_input), y_train_label, batch_size=32,
                epochs=100,
                validation_data=((X_val,y_val_input), y_val_label),callbacks=callbacks)
                # callbacks=[cp_callback])


# test_loss, test_acc = transformer.evaluate((X_test, y_test_input),y_test_label)

# print("Test accuracy", test_acc)
# print("Test loss", test_loss)


# test_mea_loss, test_mea_acc = transformer.evaluate((X_test_measurement, Y_test_measurement_input),Y_test_measurement_label)

# print("Test mea accuracy", test_mea_acc)
# print("Test mea loss", test_mea_loss)


metric = "sparse_categorical_accuracy"
plt.figure()
plt.plot(history.history[metric])
plt.plot(history.history["val_" + metric])
plt.title("model " + metric)
plt.ylabel(metric, fontsize="large")
plt.xlabel("epoch", fontsize="large")
plt.legend(["train", "val"], loc="best")
plt.show()
plt.close()



#  =================inferencing ====================
latest = tf.train.latest_checkpoint(checkpoint_dir)




model = Transformer(
    num_layers=num_layers,
    n_classes =n_classes,
    d_model=d_model,
    num_heads=num_heads,
    dff=dff,
    dropout_rate=dropout_rate)

model.compile(optimizer=optimizer,
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["sparse_categorical_accuracy"])

model.load_weights(latest)

output_1 = model((X_train[:64], y_train_input[:64]))
model.summary()
Tester = Translator(model)



# output, attention_weights = Tester(X_test[0][tf.newaxis,:,:], n_classes)

pre_score_test = []

pre_score_measurement = []

def test_accuracy(X_test, y_test, n_classes):
    Ypred_loop = []
    for i in np.arange(X_test.shape[0]):
        output, attention_weights = Tester(X_test[i][tf.newaxis,:,:], n_classes)
        output_list  = output.numpy()[1]
        # counts = np.bincount(output_list)
        Ypred_loop.append(output_list )

    match = np.array(Ypred_loop).transpose() == y_test[:,1,:][:,0]

    accuracy = sum(match)/match.shape[0]
    return accuracy,Ypred_loop

# test_acc = test_accuracy(X_test, y_test, n_classes)
# print('test_acc',test_acc)

test_mea_acc, Ypred_mea_loop = test_accuracy(X_test_measurement, Y_test_measurement, n_classes)

print( 'test_mea_acc',test_mea_acc)