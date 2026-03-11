from flask import Flask , render_template , request
import pandas as pd
import pickle


app = Flask(__name__)


with open("final_model.pkl", "rb") as obj:
    model = pickle.load(obj)

with open("scaled.pkl" , "rb") as sobj:
    scaler = pickle.load(sobj)

@app.route('/' , methods = ['GET'])
def render():
    return render_template("index.html")




@app.route('/predict' , methods = ["POST"])
def get_prediction():
    house_pred = request.form
    Avg_Income = float(house_pred["Avg_Income"])
    Area_House = float(house_pred["Area_House"])
    No_of_rooms = float(house_pred["No_of_rooms"])
    No_of_Bedrooms = float(house_pred["No_of_Bedrooms"])
    Area_Population = float(house_pred["Area Population"])

    result = {
        "Avg_Income" : [Avg_Income],
        "Area_House" : [Area_House],
        "No_of_rooms" : [No_of_rooms],
        "No_of_Bedrooms" : [No_of_Bedrooms],
        "Area Population" :[Area_Population],
    }
    
    # house_df = pd.DataFrame(result)
    feature_order = ['Avg_Income','Area_House','No_of_rooms','No_of_Bedrooms','Area Population']

    house_df = pd.DataFrame(result)
    house_df = house_df[feature_order]
    house_df = scaler.transform(house_df)

 
    
    prediction = model.predict(house_df)
    prediction = round(float(prediction[0]), 2)

    

    return render_template("index.html" , prediction = prediction)



if __name__ == '__main__':
    app.run(debug=True)