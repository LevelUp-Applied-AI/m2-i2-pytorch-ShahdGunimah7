# PyTorch Housing Price Prediction

## 1. What the model predicts
The model predicts apartment prices in Jordan (`price_jod`).  
It uses the following 5 input features:
- area_sqm: apartment area in square meters  
- bedrooms: number of bedrooms  
- floor: floor number  
- age_years: building age in years  
- distance_to_center_km: distance to the city center in kilometers  

---

## 2. Training configuration
- Number of epochs: 100  
- Learning rate: 0.01  
- Optimizer: Adam  
- Loss function: Mean Squared Error (MSELoss)  

---

## 3. Training outcome
The loss decreased during training.  
At epoch 90, the loss value was approximately: **1,944,853,888.0000**

---

## 4. Behavioral observation
The loss decreased rapidly during the early epochs, then gradually slowed down as training progressed.  
This indicates that the model quickly learned general patterns in the data and then focused on fine-tuning its predictions.