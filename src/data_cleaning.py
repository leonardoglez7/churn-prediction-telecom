import pandas as pd
import os


class DataCleaner:
    #Clase para cargar y limpiar el dataset de Churn
    
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
    
    def load_data(self):
        #Carga el dataset desde CSV
        try:
            if not os.path.exists(self.file_path):
                raise FileNotFoundError(f"No se encontró: {self.file_path}")
            
            self.df = pd.read_csv(self.file_path)
            print(f" Dataset cargado: {self.df.shape}")
            return self.df
        except Exception as e:
            print(f" Error al cargar datos: {e}")
            raise
    
    def clean_data(self):
        #Limpia el dataset
        try:
            if self.df is None:
                raise ValueError("Primero debes cargar los datos con load_data()")
            
            # Eliminar customerID
            if 'customerID' in self.df.columns:
                self.df = self.df.drop(['customerID'], axis=1)
            
            # Convertir TotalCharges a numérico
            self.df['TotalCharges'] = pd.to_numeric(
                self.df['TotalCharges'], errors='coerce'
            )
            nulos = self.df['TotalCharges'].isnull().sum()
            self.df = self.df.dropna(subset=['TotalCharges'])
            print(f"Eliminadas {nulos} filas con TotalCharges nulos")
            
            # Estandarizar Churn
            self.df['Churn'] = self.df['Churn'].str.strip().str.lower()
            self.df['Churn'] = self.df['Churn'].map({'no': 0, 'yes': 1})
            
            nulos_churn = self.df['Churn'].isnull().sum()
            if nulos_churn > 0:
                print(f" {nulos_churn} valores inválidos en Churn")
                self.df = self.df.dropna(subset=['Churn'])
            
            print(f" Dataset limpio: {self.df.shape[0]} filas")
            print(f" Churn rate: {self.df['Churn'].mean():.2%}")
            
            return self.df
        except Exception as e:
            print(f" Error en limpieza: {e}")
            raise
    
    def save_clean_data(self, output_path):
        #Guarda el dataset limpio
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            self.df.to_csv(output_path, index=False)
            print(f" Guardado en: {output_path}")
        except Exception as e:
            print(f" Error al guardar: {e}")
            raise
    
    def get_feature_lists(self):
        #Separa columnas numéricas y categóricas
        try:
            feature_cols = [col for col in self.df.columns if col != "Churn"]
            
            num_cols = self.df[feature_cols].select_dtypes(
                include=['int64', 'float64']
            ).columns.tolist()
            cat_cols = self.df[feature_cols].select_dtypes(
                exclude=['int64', 'float64']
            ).columns.tolist()
            
            print(f"🔢 Numéricas ({len(num_cols)}): {num_cols}")
            print(f"🏷️ Categóricas ({len(cat_cols)}): {cat_cols}")
            
            return num_cols, cat_cols
        except Exception as e:
            print(f" Error al obtener features: {e}")
            raise