import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    recall_score, precision_score, f1_score, roc_auc_score
)
import matplotlib.pyplot as plt
import seaborn as sns


class ChurnModelPipeline:
    #Clase para construir, entrenar y evaluar modelos de Churn
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.pipeline = None
        self.best_model = None
        self.metrics = {}
    
    def create_preprocessor(self, num_cols, cat_cols):
        #Crea el ColumnTransformer
        try:
            preprocessor = ColumnTransformer([
                ('num', StandardScaler(), num_cols),
                ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
            ])
            print(" Preprocesador creado")
            return preprocessor
        except Exception as e:
            print(f" Error al crear preprocesador: {e}")
            raise
    
    def create_pipeline(self, preprocessor, model=None):
        #Crea el Pipeline completo
        try:
            if model is None:
                model = RandomForestClassifier(
                    random_state=self.random_state, 
                    class_weight='balanced'
                )
            
            self.pipeline = Pipeline([                ('preprocesador', preprocessor),
                ('modelo', model)
            ])
            print(" Pipeline creado")
            return self.pipeline
        except Exception as e:
            print(f"Error al crear pipeline: {e}")
            raise
    
    def train_with_cv(self, X_train, y_train, cv=5):
        """Entrena con validación cruzada."""
        try:
            if self.pipeline is None:
                raise ValueError("Primero crea el pipeline con create_pipeline()")
            
            scores = cross_val_score(self.pipeline, X_train, y_train,  cv=cv, scoring='recall' )
            
            print(f"Recall CV: {scores}")
            print(f"Recall promedio: {scores.mean():.3f} (+/- {scores.std() * 2:.3f})")
            
            return scores.mean()
        except Exception as e:
            print(f"Error en validación cruzada: {e}")
            raise
    
    def optimize_hyperparameters(self, X_train, y_train, param_grid, cv=5):
        #Busca mejores hiperparámetros con GridSearchCV
        try:
            if self.pipeline is None:
                raise ValueError("Primero crea el pipeline")
            
            print("Iniciando GridSearchCV...")
            
            grid = GridSearchCV(
                estimator=self.pipeline,
                param_grid=param_grid,
                cv=cv,
                scoring='recall',
                n_jobs=1,
                verbose=1
            )
            
            grid.fit(X_train, y_train)
            
            self.best_model = grid.best_estimator_
            
            print(f"Mejor Recall: {grid.best_score_:.3f}")            
            print(f"️ Mejores params: {grid.best_params_}")
            
            return self.best_model
        except Exception as e:
            print(f"Error en GridSearch: {e}")
            raise
    
    def evaluate_model(self, model, X_test, y_test, name="Modelo"):
        #Evalúa el modelo en test
        try:
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
            
            metrics = {
                'recall': recall_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred),
                'f1': f1_score(y_test, y_pred),
                'roc_auc': roc_auc_score(y_test, y_proba),
                'confusion_matrix': confusion_matrix(y_test, y_pred)
            }
            
            print(f"\n{'='*50}")
            print(f"EVALUACIÓN: {name}")
            print(f"{'='*50}")
            print(classification_report(y_test, y_pred))
            
            # Matriz de confusión
            plt.figure(figsize=(6, 4))
            sns.heatmap(
                metrics['confusion_matrix'], 
                annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn']
            )
            plt.title(f'Matriz de Confusión - {name}')
            plt.tight_layout()
            plt.show()
            
            self.metrics[name] = metrics
            return metrics
        except Exception as e:
            print(f" Error en evaluación: {e}")
            raise
    
    def get_feature_importance(self, model, num_cols, cat_cols, top_n=10):
        #Extrae importancia de características
        try:
            clf = model.named_steps['modelo']
            preprocessor = model.named_steps['preprocesador']
            cat_encoder = preprocessor.named_transformers_['cat']
            cat_features = cat_encoder.get_feature_names_out(cat_cols)
            all_features = num_cols + list(cat_features)
            
            importances = clf.feature_importances_
            
            feature_df = pd.DataFrame({
                'feature': all_features,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            print(f"\nTop {top_n} características:")
            print(feature_df.head(top_n))
            
            # Gráfico
            plt.figure(figsize=(10, 6))
            sns.barplot(
                x='importance', y='feature', 
                data=feature_df.head(top_n),
                palette='viridis'
            )
            plt.title(f'Top {top_n} Características')
            plt.xlabel('Importancia')
            plt.ylabel('Característica')
            plt.tight_layout()
            plt.show()
            
            return feature_df
        except Exception as e:
            print(f" Error al obtener importancia: {e}")
            raise
    
    def compare_models(self):
        #Compara todos los modelos evaluados
        try:
            if not self.metrics:
                raise ValueError("No hay modelos evaluados")
            
            df_compare = pd.DataFrame({
                name: {
                    'Recall': m['recall'],
                    'Precision': m['precision'],
                    'F1-Score': m['f1'],
                    'ROC-AUC': m['roc_auc']
                }
                for name, m in self.metrics.items()
            }).T
            
            print("\nCOMPARACIÓN DE MODELOS:")
            print(df_compare)            
            df_compare.plot(kind='bar', figsize=(10, 6))
            plt.title('Comparación de Modelos')
            plt.ylabel('Score')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()
            
            return df_compare
        except Exception as e:
            print(f"Error en comparación: {e}")
            raise
    
    def save_model(self, model, path):
        #Guarda el modelo en disco
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            joblib.dump(model, path)
            print(f"Modelo guardado en: {path}")
        except Exception as e:
            print(f" Error al guardar modelo: {e}")
            raise
    
    def load_model(self, path):
        #Carga un modelo desde disco
        try:
            model = joblib.load(path)
            print(f" Modelo cargado desde: {path}")
            return model
        except Exception as e:
            print(f" Error al cargar modelo: {e}")
            raise