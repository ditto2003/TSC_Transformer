from aeon.datasets.tsc_datasets import (
    multivariate_unequal_length,
    univariate_variable_length,
)

import os
import numpy as np
import matplotlib.pyplot as plt

from aeon.transformations.collection import Padder

import aeon
from aeon.datasets import load_from_ts_file, load_classification

def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False
    
def get_max_length(X):
    max_length = X[0].shape[1]
    for x in X:
        if x.shape[1] > max_length:
            max_length = x.shape[1]

    return max_length


def get_aeon_data(path_selcet_cur=1, folder_name="FordA", var_padding = 0):
    """
    This function imports the datasets from aeon and prints the number of datasets in each category.
    """
    # Importing the datasets from aeon


    # 11 in univariate
    print(f'univariate_variable', univariate_variable_length)

    # 7 in multivariate
    print(f'multivariate_unequal', multivariate_unequal_length)

    print(f'aeon file path', os.path.dirname(aeon.__file__))

    
    

    if path_selcet_cur == 1:
        DATA_PATH = '../data/Univariate_ts'
        # DATA_PATH = '../data/Multivariate_ts'
    elif path_selcet_cur == 2:


        DATA_PATH = '../data/Multivariate_ts'
    else:
        DATA_PATH = os.path.join(os.path.dirname(
            aeon.__file__), "datasets/local_data")

    # folder_name = "InsectWingbeat"

    # folder_name = "KeplerLightCurves"

    

    # folder_name = "ElectricDeviceDetection"
    # DATA_PATH = os.path.join(os.path.dirname(aeon.__file__), "datasets/local_data")

    # train_x, train_y = load_from_ts_file(
    #     DATA_PATH + "/ArrowHead/ArrowHead_TRAIN.ts")
    # test_x, test_y = load_from_ts_file(DATA_PATH + "/ArrowHead/ArrowHead_TEST.ts")
    # test_x[0][0][:5]

    # var_padding = 0

    # _eq

    train_x, train_y, meta = load_from_ts_file(
        DATA_PATH + "/" + folder_name + '/' + folder_name + "_TRAIN.ts", return_meta_data=True)
    test_x, test_y = load_from_ts_file(
        DATA_PATH + "/" + folder_name + '/' + folder_name + "_TEST.ts")
    
    max_length = max([get_max_length(test_x), get_max_length(train_x)])
    
    


    if var_padding == 1:
        padder = Padder(pad_length=max_length+1, fill_value=0)
        train_x = padder.fit_transform(train_x)
        test_x = padder.fit_transform(test_x)

    print("Shape of train_x = ", train_x.shape)

    print("The label is a number:", is_number(train_y[0]))

    print("Some label examples ", train_y[100:110])

    print("Total classes ", np.unique(train_y))


    print("\nMeta data = ", meta)
    print('\n max_length = ', max_length)


    return train_x, train_y, test_x, test_y


def change_label( train_y,  test_y):
    """
    This function changes label to start from 1 and be continuous.
    """


    if is_number(train_y[0]):

        test_y = test_y.astype(float)
        train_y = train_y.astype(float)

    Temp_class = np.sort(np.unique(train_y), axis=0)

    print("Original classes ", np.unique(train_y))


    train_y_o = train_y.copy()

    test_y_o = test_y.copy()

    for i in range(len(np.unique(Temp_class))):

        class_label = np.unique(Temp_class)[i]
        print(class_label)
        train_y[train_y_o == class_label] = (i+1)
        test_y[test_y_o == class_label] = (i+1)

    print("After change, classes ", np.unique(train_y))

    test_y = test_y.astype(float)


    train_y = train_y.astype(float)

    print("Sorted label", np.sort(np.unique(train_y), axis=0))

    return train_y, test_y


def plot_original_data(train_x, train_y, one_sample=0, antoher_sample=100):
    plt.plot(train_x[one_sample][0])

    print('first label',train_y[one_sample])

    plt.plot(train_x[antoher_sample][0])
    print('second label',train_y[antoher_sample])


def reshape_data_my(X, Y, maxlen, embed_dim):

    X = X.reshape((X.shape[0], maxlen, embed_dim))
    # X_test_measurement = data_meaurement[:,:-1]
    n_classes = len(np.unique(Y))

    # Y_test_measurement = np.tile((data_meaurement[:,-1])[:,np.newaxis],(1,np.intc(1024*4/embed_dim)))[:,:,np.newaxis]

    # check label, if starting form 0, Y+1

    if 0 in Y:
        Y = Y+1

    Y = (
        Y)[:, np.newaxis][:, :, np.newaxis]
    batch_size = Y.shape[0]
    # seq_size  = np.intc(Y_test_measurement[1])
    front_padding = np.zeros((batch_size, 1, 1))

    back_padding = np.ones((batch_size, 1, 1))*(n_classes+1)

    Y = np.concatenate(
        (front_padding, Y), axis=-2)
    Y = np.concatenate(
        (Y, back_padding), axis=-2)

    return (X, Y)


def generate_data_alg(train_x, train_y, test_x, test_y, maxlen=1024, embed_dim=4, norm_front=False):
    """ This function generates the data for the algorithm."""

    if norm_front:
        print('normalizing data')
        train_mean = train_x.mean(axis=-1, keepdims=True)  # shape: (20000, 4, 1)
        train_std = train_x.std(axis=-1, keepdims=True)

        avg_train_mean = train_mean.mean(axis=0)  # shape: (4, 1)
        avg_train_std = train_std.mean(axis=0)  # shape: (4, 1)

        train_norm = (train_x - avg_train_mean) / (avg_train_std + 1e-8)

        test_norm = (test_x - avg_train_mean) / (avg_train_std + 1e-8)

        x_train, y_train = reshape_data_my(train_norm, train_y, maxlen, embed_dim)

        x_test, y_test = reshape_data_my(test_norm, test_y, maxlen, embed_dim)


    else:
        x_train, y_train = reshape_data_my(train_x, train_y, maxlen, embed_dim)

        x_test, y_test = reshape_data_my(test_x, test_y, maxlen, embed_dim)

    return x_train, y_train, x_test, y_test
