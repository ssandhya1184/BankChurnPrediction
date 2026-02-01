import pickle
from flask import Flask,app,request,jsonify,url_for,render_template,json
import numpy as np
import pandas as pd

app=Flask(__name__)

### Load the model
logmodel=pickle.load(open('logmodel.pkl','rb'))

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict_api',methods=['POST'])
def predict_api():
    data=request.json['data']
    print("**********************************")
    print(data)
    print("Type of Data---------->",type(data))
    df = pd.Series(data).to_frame()
    df_new = df.T
    print("Size of Data---------->",df_new.shape)
    output=logmodel.predict(df_new)
    if output == 1:
        return "Loan Approved!"
    else:
        return "Loan Rejected"


if __name__=="__main__":
    app.run(debug=True)