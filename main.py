import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score


# 1. FUNZIONE PER TRASFORMARE LE CARTE

def cards_to_52_vector(X_raw):
    num_samples = X_raw.shape[0]
    X_52 = np.zeros((num_samples, 52))
    for i in range(num_samples):
        for j in range(5): 
            # Forziamo i valori a essere numeri interi (int) per sicurezza
            suit = int(X_raw[i, j*2])     
            rank = int(X_raw[i, j*2 + 1]) 
            card_index = (suit - 1) * 13 + (rank - 1)
            X_52[i, card_index] = 1
    return X_52


# 2. CARICAMENTO DEI DATI

print("Caricamento dei file in corso...")
nomi_colonne = ['S1', 'R1', 'S2', 'R2', 'S3', 'R3', 'S4', 'R4', 'S5', 'R5', 'Hand']

nome_file_training = 'poker-hand-training.csv'           
nome_file_testing = 'poker-hand-testing.csv'    

# Carichiamo i file SALTANDO LA PRIMA RIGA (skiprows=1)
df_train = pd.read_csv(nome_file_training, names=nomi_colonne, skiprows=1)
X_train_raw = df_train.iloc[:, :-1].values
y_train = df_train.iloc[:, -1].values

df_test = pd.read_csv(nome_file_testing, names=nomi_colonne, skiprows=1)
X_test_raw = df_test.iloc[:, :-1].values
y_test = df_test.iloc[:, -1].values

print("Trasformazione delle carte in vettori da 52 bit...")
X_train = cards_to_52_vector(X_train_raw)
X_test = cards_to_52_vector(X_test_raw)


# 3. ADDESTRAMENTO DEL RANDOM FOREST

print("\nInizio addestramento del Random Forest (potrebbe volerci un minuto)...")

rf_model = RandomForestClassifier(
    n_estimators=150,        
    max_depth=15,            
    class_weight='balanced', 
    random_state=42,
    n_jobs=-1                
)

rf_model.fit(X_train, y_train)
print("Addestramento completato!")


# 4. L'ESAME FINALE 

print("\nSottoponiamo l'IA all'esame finale sul file di test...")

y_pred = rf_model.predict(X_test)

accuratezza = accuracy_score(y_test, y_pred)
print(f"\nRISULTATO ESAME: L'IA ha indovinato il {accuratezza * 100:.2f}% delle mani totali.")

print("\nPagella dettagliata per ogni punteggio (0=Niente, 1=Coppia, 2=Doppia Coppia... 9=Scala Reale):")
print(classification_report(y_test, y_pred, zero_division=0))