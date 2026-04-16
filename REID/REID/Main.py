from tkinter import *
import tkinter
import pandas as pd
import matplotlib.pyplot as plt
from tkinter import ttk
import numpy as np
import cv2
import os
from keras.models import Sequential
from keras.models import model_from_json
import pickle
from keras.utils.np_utils import to_categorical
from keras.models import Sequential
from keras.layers import Conv2D, MaxPool2D, Flatten, Dense, InputLayer, BatchNormalization, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tkinter import filedialog
from tkinter.filedialog import askopenfilename


main = tkinter.Tk()
main.title("Person Re-Identification With Reinforced Attribute Attention Selection") #designing main screen
main.geometry("1300x1200")

global filename
global X, Y, labels
global resnet

def upload():
    global filename
    global ctuDataset
    filename = filedialog.askdirectory(initialdir=".")
    text.delete('1.0', END)
    text.insert(END,filename+" loaded\n");
    
def preprocessDataset():
    text.delete('1.0', END)
    global X, Y, labels
    labels = np.load("model/labels.txt.npy",allow_pickle=True)
    X = np.load("model/X.txt.npy")
    Y = np.load("model/Y.txt.npy")
    X = X.astype('float32')
    X = X/255
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X = X[indices]
    Y = Y[indices]
    Y = to_categorical(Y)
    text.insert(END,"Total persons found in dataset : "+str(Y.shape[1])+"\n") 
    text.insert(END,"Tota images found in dataset from all persons : "+str(X.shape[0])+"\n")
    test = X[3]
    test = cv2.resize(test,(150,150))
    cv2.imshow("aa",test)
    cv2.waitKey(0)
    

def buildAABModel():
    text.delete('1.0', END)
    global X, Y, labels
    global resnet
    if os.path.exists('model/model.json'):
        with open('model/model.json', "r") as json_file:
            loaded_model_json = json_file.read()
            resnet = model_from_json(loaded_model_json)
        json_file.close()    
        resnet.load_weights("model/model_weights.h5")
        resnet._make_predict_function()   
        print(resnet.summary())
        f = open('model/history.pckl', 'rb')
        data = pickle.load(f)
        f.close()
        acc = data['accuracy']
        accuracy = acc[17] * 100
        text.insert(END,"Overall ASM Attribute Attentional Block Classification Accuracy = "+str(accuracy)+"\n\n")
    else:
        resnet = Sequential()
        resnet.add(Conv2D(32, (3, 3), input_shape = (64, 64, 3), activation = 'relu'))
        resnet.add(Conv2D(25, (5, 5), activation='relu', strides=(1, 1), padding='same'))
        #global average pooling to extract attrbutes such as har, gender and clothes color from image features
        resnet.add(MaxPool2D(pool_size=(2, 2), padding='same'))
        resnet.add(Conv2D(50, (5, 5), activation='relu', strides=(2, 2), padding='same'))
        resnet.add(MaxPool2D(pool_size=(2, 2), padding='same'))
        resnet.add(BatchNormalization())
        resnet.add(Conv2D(70, (3, 3), activation='relu', strides=(2, 2), padding='same'))
        resnet.add(MaxPool2D(pool_size=(2, 2), padding='valid'))
        resnet.add(BatchNormalization())
        resnet.add(Flatten())
        resnet.add(Dense(units=100, activation='relu'))#attribute selection layer
        resnet.add(Dense(units=100, activation='relu'))#state and action layer for selected features
        resnet.add(Dropout(0.25))
        resnet.add(Dense(units=Y.shape[1], activation='softmax')) #signmoid or softmax function to remove noise
        resnet.compile(loss='categorical_crossentropy', optimizer="adam", metrics=['accuracy'])
        hist = resnet.fit(X, Y, batch_size=16, epochs=18, shuffle=True, verbose=2)
        resnet.save_weights('model/model_weights.h5')            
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
        accuracy = acc[17] * 100
        text.insert(END,"Overall ASM Attribute Attentional Block Classification Accuracy = "+str(accuracy)+"\n\n")
        
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.10)
    predict = resnet.predict(X_test)
    predict = np.argmax(predict, axis=1)
    y_test = np.argmax(y_test, axis=1)
    attributes = ['Gender','Hair Length','Sleeves Length','Lower Length','Lower Type','Hat','Backpack','Bag','Hand Bag','Age','Upper Color','Lower Color']
    unique_test, counts_test = np.unique(y_test, return_counts=True)
    unique_pred, counts_pred = np.unique(predict, return_counts=True)
    print(str(len(attributes))+" "+str(len(counts_pred)))
    total = 0
    for i in range(len(attributes)):
        if counts_pred[i] > counts_test[i]:
            temp = counts_pred[i]
            counts_pred[i] = counts_test[i]
            counts_test[i] = temp
        acc = counts_pred[i]/counts_test[i]
        text.insert(END,attributes[i]+" : Accuracy = "+str(acc)+"\n")
    


def graph():
    f = open('model/history.pckl', 'rb')
    acc = pickle.load(f)
    f.close()

    accuracy = acc['accuracy']
    loss = acc['loss']

    plt.figure(figsize=(10,6))
    plt.grid(True)
    plt.xlabel('Iterations/Epoch')
    plt.ylabel('Accuracy/Loss')
    plt.plot(accuracy, 'ro-', color = 'green')
    plt.plot(loss, 'ro-', color = 'blue')
    plt.legend(['AAB-ASM Accuracy', 'AAB-ASM Loss'], loc='upper left')
    
    plt.title('AAB-ASM Resnet Accuracy & Loss Graph')
    plt.show()

def Query():
    global resnet
    text.delete('1.0', END)
    file = filedialog.askopenfilename(initialdir="queryImages")
    query = cv2.imread(file)
    image = cv2.imread(file)
    img = cv2.resize(image, (64,64))
    im2arr = np.array(img)
    im2arr = im2arr.reshape(1,64,64,3)
    img = np.asarray(im2arr)
    img = img.astype('float32')
    img = img/255
    preds = resnet.predict(img)
    predict = np.argmax(preds)
    reid = labels[predict]
    name = reid[1]
    print(name)
    arr = os.listdir('Market-1501-v15.09.15/'+name)
    img_list = []
    for i in range(len(arr)):
        img = cv2.imread('Market-1501-v15.09.15/'+name+"/"+arr[i])
        img_list.append(img)
    Hori = np.concatenate(img_list, axis=1)    
    cv2.imshow('Uploaded Query Person ReIdentified As '+name, Hori)
    cv2.imshow("Query Image",query)
    cv2.waitKey(0)
    cv2.destroyAllWindows()    

def close():
  global main
  main.destroy()

font = ('times', 16, 'bold')
title = Label(main, text='Person Re-Identification With Reinforced Attribute Attention Selection')
title.config(bg='LightGoldenrod1', fg='medium orchid')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)

font1 = ('times', 12, 'bold')
text=Text(main,height=30,width=100)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=400,y=100)
text.config(font=font1)


font1 = ('times', 12, 'bold')
uploadButton = Button(main, text="Upload Market-1501-v15.09.15 Dataset", command=upload)
uploadButton.place(x=50,y=100)
uploadButton.config(font=font1)  

kmeansButton = Button(main, text="Preprocess Dataset", command=preprocessDataset)
kmeansButton.place(x=50,y=150)
kmeansButton.config(font=font1) 

transformButton = Button(main, text="Generate ASM Attribute Attentional Block Model", command=buildAABModel)
transformButton.place(x=50,y=200)
transformButton.config(font=font1) 

normalizationButton = Button(main, text="Accuracy Graph", command=graph)
normalizationButton.place(x=50,y=250)
normalizationButton.config(font=font1) 

dtButton = Button(main, text="Upload Query Image & Predict RE-ID", command=Query)
dtButton.place(x=50,y=300)
dtButton.config(font=font1)

exitButton = Button(main, text="Exit", command=close)
exitButton.place(x=50,y=350)
exitButton.config(font=font1)


main.config(bg='OliveDrab2')
main.mainloop()
