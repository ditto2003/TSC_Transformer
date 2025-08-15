import numpy as np

import pickle
from sklearn.model_selection import train_test_split



# embed_dim = 128
# maxlen = np.intc(1024*4/embed_dim)


def padding_data(data, embed_dim =128):
    maxlen =np.intc(1024*4/embed_dim)
    batch_size = np.intc(data.shape[0])
    data_temp = data.reshape(batch_size,4,-1)
    padding = np.zeros((batch_size,4,3))
    data_with_padding = np.concatenate((data_temp, padding), axis = -1)
    new_data = data_with_padding.reshape((batch_size, maxlen, embed_dim))
    return(new_data)


def split_meaurement_data(path, chop_num,embed_dim):
    with open(path, 'rb') as handle:
        data_o = pickle.load(handle)
    data_meaurement = data_o[:chop_num,:]
    X_test_measurement = padding_data(data_meaurement[:,:-1],embed_dim)
    # X_test_measurement = data_meaurement[:,:-1]
    n_classes = len(np.unique(data_meaurement[:,-1]))

    # Y_test_measurement = np.tile((data_meaurement[:,-1])[:,np.newaxis],(1,np.intc(1024*4/embed_dim)))[:,:,np.newaxis] 

    Y_test_measurement =(data_meaurement[:,-1])[:,np.newaxis][:,:,np.newaxis] 
    batch_size = Y_test_measurement.shape[0]
    # seq_size  = np.intc(Y_test_measurement[1])
    front_padding = np.zeros((batch_size,1,1))

    back_padding = np.ones((batch_size,1,1))*(n_classes+1)

    Y_test_measurement = np.concatenate((front_padding , Y_test_measurement), axis = -2)
    Y_test_measurement = np.concatenate(( Y_test_measurement,back_padding ), axis = -2)
    
    return(X_test_measurement, Y_test_measurement, data_o)


def split_input_label(Y):
   Y_input = Y[:, :-1,:]
   Y_label = Y[:, 1:,:]
   return Y_input, Y_label
# Y_test_measurement_input, Y_test_measurement_label = split_input_label(Y_test_measurement) 


def split_sim_data(path,embed_dim, alloption = False,  random_size =1000, test_size=0.33):
    with open(path, 'rb') as handle:
        data_o = pickle.load(handle)
    if alloption == True:
        data_sim = data_o[:np.intc(np.shape(data_o)[0]/3*2),:]
    else:
        row_process = np.random.randint(0, np.shape(data_o)[0]/3*2, size=random_size )
        data_sim = data_o[row_process, :]

    X = padding_data(data_sim[:,:-1],embed_dim)
    n_classes = len(np.unique(data_sim[:,-1]))

    # Y = np.tile((data_sim[:,-1])[:,np.newaxis],(1,np.intc(1024*4/embed_dim)))[:,:,np.newaxis] 

    Y = (data_sim[:,-1])[:,np.newaxis][:,:,np.newaxis] 
    batch_size = Y.shape[0]
    # seq_size  = np.intc(Y_test_measurement[1])
    front_padding = np.zeros((batch_size,1,1))

    back_padding = np.ones((batch_size,1,1))*(n_classes+1)

    Y = np.concatenate((front_padding , Y), axis = -2)
    Y = np.concatenate(( Y,back_padding ), axis = -2)
    




    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=test_size)

    return(X_train, X_test, y_train, y_test, data_o)



# X_train, X_test, y_train, y_test, data_sim = split_sim_data(data_path3,embed_dim, alloption = True,  random_size =1000, test_size=0.2)

# pre_score_test = []
# Ypred_loop = []
# pre_score_measurement = []



# X_train, X_val, y_train, y_val = train_test_split(
#     X_train, y_train, test_size=0.25, random_state=1)

# y_train_input, y_train_label = split_input_label(y_train)
# # y_test_input, y_test_label = split_input_label(y_test)
# y_val_input, y_val_label = split_input_label(y_val)