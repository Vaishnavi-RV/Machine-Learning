import pickle

loaded_model = pickle.load(open("finalized_Linear_Model.sav",'rb'))
result = loaded_model.predict([[0]])
print(result)