import numpy as np
import cv2
import os
'''
from keras.models import Sequential
from keras.models import model_from_json
import pickle
from keras.utils.np_utils import to_categorical
from keras.models import Sequential
from keras.layers import Conv2D, MaxPool2D, Flatten, Dense, InputLayer, BatchNormalization, Dropout
'''
'''
label = []
transaction_data = {}
dataset_path = 'Market-1501-v15.09.15/bounding_box_train'
id = 1
for root, dirs, directory in os.walk(dataset_path):
    for i in range(len(directory)):
        name = directory[i]
        if name != 'Thumbs.db':
            arr = name.split('_')
            img_name = arr[0]
            if img_name not in label:
                label.append(img_name)
                transaction_data[img_name] = set()
                
            transaction_data[img_name].add(name)
            
              
print(len(label))
print(len(transaction_data))
pid = 1
trans = transaction_data.items()

for fid, fname in trans:
    for name in fname:
        img = cv2.imread(dataset_path+'/'+name)
        cv2.imwrite('Dataset/'+str(fid)+'/'+name,img)
        print(fid+" "+str(name))
        
'''
'''
dataset_path = 'Market-1501-v15.09.15'
index = 0
maplabel = {}
X = []
Y = []
temp = 0
for root, dirs, directory in os.walk(dataset_path):
    for i in range(len(directory)):
        name = directory[i]
        temp = 1
        if name != 'Thumbs.db' and name != 'Market-1501-v15.09.15':
            img = cv2.imread(root+'/'+name)
            img = cv2.resize(img, (64,64))
            im2arr = np.array(img)
            im2arr = im2arr.reshape(64,64,3)
            X.append(im2arr)
            label_name = name.split("_")
            maplabel[index] = label_name[0]
            Y.append(index)
            print(str(label_name[0])+" "+str(index))
    if temp == 1:
        index = index + 1

result = maplabel.items()
data = list(result)
data = np.array(data)    

X = np.asarray(X)
Y = np.asarray(Y)
np.save("model/X.txt",X)
np.save("model/labels.txt",data)
np.save("model/Y.txt",Y)
'''
'''
labels = np.load("model/labels.txt.npy",allow_pickle=True)
X = np.load("model/X.txt.npy")
Y = np.load("model/Y.txt.npy")

X = X.astype('float32')
X = X/255
    
test = X[3]
test = cv2.resize(test,(150,150))
cv2.imshow("aa",test)
cv2.waitKey(0)
indices = np.arange(X.shape[0])
np.random.shuffle(indices)
X = X[indices]
Y = Y[indices]
Y = to_categorical(Y)
print(X)
print(Y)

if os.path.exists('model/model.json'):
    with open('model/model.json', "r") as json_file:
        loaded_model_json = json_file.read()
        classifier = model_from_json(loaded_model_json)
    classifier.load_weights("model/model_weights.h5")
    classifier._make_predict_function()   
    print(classifier.summary())
    f = open('model/history.pckl', 'rb')
    data = pickle.load(f)
    f.close()
    acc = data['accuracy']
    accuracy = acc[9] * 100
    print("Training Model Accuracy = "+str(accuracy))
else:
    classifier = Sequential()
    classifier.add(Conv2D(32, (3, 3), input_shape = (64, 64, 3), activation = 'relu'))
    classifier.add(Conv2D(25, (5, 5), activation='relu', strides=(1, 1), padding='same'))
    classifier.add(MaxPool2D(pool_size=(2, 2), padding='same'))
    classifier.add(Conv2D(50, (5, 5), activation='relu', strides=(2, 2), padding='same'))
    classifier.add(MaxPool2D(pool_size=(2, 2), padding='same'))
    classifier.add(BatchNormalization())
    classifier.add(Conv2D(70, (3, 3), activation='relu', strides=(2, 2), padding='same'))
    classifier.add(MaxPool2D(pool_size=(2, 2), padding='valid'))
    classifier.add(BatchNormalization())
    classifier.add(Flatten())
    classifier.add(Dense(units=100, activation='relu'))
    classifier.add(Dense(units=100, activation='relu'))
    classifier.add(Dropout(0.25))
    classifier.add(Dense(units=Y.shape[1], activation='softmax'))
    classifier.compile(loss='categorical_crossentropy', optimizer="adam", metrics=['accuracy'])
    hist = classifier.fit(X, Y, batch_size=16, epochs=18, shuffle=True, verbose=2)
    classifier.save_weights('model/model_weights.h5')            
    model_json = classifier.to_json()
    with open("model/model.json", "w") as json_file:
        json_file.write(model_json)
    f = open('model/history.pckl', 'wb')
    pickle.dump(hist.history, f)
    f.close()
    f = open('model/history.pckl', 'rb')
    data = pickle.load(f)
    f.close()
    acc = data['accuracy']
    accuracy = acc[9] * 100
    print("Training Model Accuracy = "+str(accuracy))
'''
arr = os.listdir('Market-1501-v15.09.15/0914')
img_list = []
for i in range(len(arr)):
    img = cv2.imread('Market-1501-v15.09.15/0914/'+arr[i])
    img_list.append(img)
Hori = np.concatenate(img_list, axis=1)    
cv2.imshow('HORIZONTAL', Hori)
cv2.waitKey(0)
cv2.destroyAllWindows()    
    













